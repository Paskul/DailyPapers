"""paperwatch's own daily limits, and everything that shows them, count from midnight in `[report] timezone`: the
papers announced overnight find the new day's slots and reach the morning's report. Only the paper providers' request
budgets count UTC days, because the providers reset them then."""

from __future__ import annotations

import sqlite3
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from zoneinfo import ZoneInfo

import pytest
from conftest import build_in_process_app, open_test_database
from test_title_only_notes import promoted_ids, screen

from paperwatch.config import CollectionSettings, TriageSettings
from paperwatch.core.abstract_triage import ABSTRACT_TRIAGE_PROMPT_VERSION
from paperwatch.core.clock import day_start_timestamp_at, format_utc_timestamp, start_of_day
from paperwatch.core.paper_records import CollectedPaperRecord
from paperwatch.interfaces.dashboard.daily_plan import describe_daily_budgets
from paperwatch.pipeline.candidate_budget import CandidateAdmissionBudget
from paperwatch.pipeline.collection_context import CollectionContext
from paperwatch.pipeline.comparisons.comparison_queue import count_comparison_jobs_created_today
from paperwatch.pipeline.discovery.reference_selection import count_reference_admissions_today
from paperwatch.pipeline.discovery.research_branches import count_branches_requested_today
from paperwatch.pipeline.fulltext.source_text import count_network_downloads_today
from paperwatch.pipeline.screening.review_promotion import count_screening_promotions_today
from paperwatch.pipeline.screening.triage_promotion import load_triage_inputs
from paperwatch.storage.catalog import record_collected_paper
from paperwatch.storage.title_only_notes import count_selection_notes_by_topic_since

CHICAGO = ZoneInfo("America/Chicago")  # UTC-6 in December
THE_EVENING_BEFORE = "2026-12-15T05:30:00Z"  # 23:30 on the 14th in Chicago, the 15th in UTC
AFTER_MIDNIGHT = "2026-12-15T06:30:00Z"  # 00:30 on the 15th in both
MORNING = datetime(2026, 12, 15, 13, 0, tzinfo=UTC)  # 07:00 in Chicago


@pytest.mark.parametrize(
    ("zone_name", "day", "begins_at", "hours"),
    [
        ("America/Chicago", date(2026, 12, 14), "2026-12-14T06:00:00Z", 24),
        ("America/Chicago", date(2026, 3, 8), "2026-03-08T06:00:00Z", 23),
        ("America/Chicago", date(2026, 11, 1), "2026-11-01T05:00:00Z", 25),
        ("Africa/Cairo", date(2026, 4, 24), "2026-04-23T22:00:00Z", 23),  # the clocks go from 00:00 to 01:00
        ("Asia/Kolkata", date(2026, 12, 14), "2026-12-13T18:30:00Z", 24),
        ("UTC", date(2026, 12, 14), "2026-12-14T00:00:00Z", 24),
    ],
)
def test_a_day_begins_at_local_midnight_and_may_last_23_or_25_hours(zone_name, day, begins_at, hours):
    zone = ZoneInfo(zone_name)
    begin, end = (start_of_day(each, zone).astimezone(UTC) for each in (day, day + timedelta(days=1)))
    assert format_utc_timestamp(begin) == begins_at
    assert end - begin == timedelta(hours=hours)
    for moment in (begin, begin + timedelta(hours=3), end - timedelta(seconds=1)):
        assert day_start_timestamp_at(moment, zone) == begins_at
    assert day_start_timestamp_at(end, zone) == format_utc_timestamp(end)


def insert_row(connection: sqlite3.Connection, table: str, **values: object) -> None:
    """A row with the given values; every other required column gets a filler, whatever the table's checks say."""
    row = dict(values)
    for column in connection.execute(f"PRAGMA table_info({table})").fetchall():
        if column["name"] not in row and (column["notnull"] or column["pk"]) and column["dflt_value"] is None:
            row[column["name"]] = f"{table}-{next(iter(values.values()))}" if column["type"] == "TEXT" else 0
    connection.execute(
        f"INSERT INTO {table} ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",  # noqa: S608
        tuple(row.values()),
    )


@pytest.fixture
def two_days_connection(tmp_path: Path):
    """One of everything a daily limit counts, once late in the evening and once after local midnight."""
    connection = open_test_database(tmp_path / "limits.sqlite3")
    connection.execute("PRAGMA foreign_keys = OFF")
    connection.execute("PRAGMA ignore_check_constraints = ON")
    for number, stamp in enumerate((THE_EVENING_BEFORE, AFTER_MIDNIGHT)):
        paper_id = f"p{number}"
        insert_row(connection, "papers", paper_id=paper_id, origin_route="arxiv-feed:cs.RO", discovered_at=stamp)
        insert_row(connection, "paper_promotions", paper_id=paper_id, promotion_reason="topic_share", promoted_at=stamp)
        insert_row(
            connection,
            "reference_selections",
            parent_review_id=f"r{number}",
            admission_status="admitted",
            admitted_at=stamp,
        )
        insert_row(connection, "research_branches", branch_key=f"b{number}", requested_at=stamp)
        insert_row(connection, "jobs", job_id=f"j{number}", kind="compare_reviews", created_at=stamp)
        insert_row(
            connection, "edition_source_texts", edition_id=f"e{number}", downloaded_from_network=1, acquired_at=stamp
        )
        insert_row(
            connection,
            "title_only_notes",
            paper_id=paper_id,
            topic_id="t",
            note_reason="no_text_to_read",
            noted_at=stamp,
        )
        insert_row(
            connection,
            "abstract_triage_ratings",
            paper_id=paper_id,
            topic_id="t",
            topic_relevance_sha256="r",
            prompt_version=ABSTRACT_TRIAGE_PROMPT_VERSION,
            last_offered_at=stamp,
        )
    yield connection
    connection.close()


def test_every_daily_limit_counts_from_local_midnight(two_days_connection):
    connection = two_days_connection
    context = cast(CollectionContext, SimpleNamespace(started_at=MORNING, report_timezone=CHICAGO))
    budget = CandidateAdmissionBudget.load_for_day(connection, CollectionSettings(), MORNING, CHICAGO)
    triage_inputs = load_triage_inputs(connection, {"t": "r"}, TriageSettings(), MORNING, CHICAGO)
    used_today = {
        "new candidates": budget.admitted_today,
        "promotions": count_screening_promotions_today(connection, MORNING, CHICAGO)["regular_count"],
        "reference readings": count_reference_admissions_today(connection, MORNING, CHICAGO),
        "gap searches": count_branches_requested_today(connection, MORNING, CHICAGO),
        "comparisons": count_comparison_jobs_created_today(connection, MORNING, CHICAGO),
        "downloads": count_network_downloads_today(connection, context),
        "notes": count_selection_notes_by_topic_since(connection, day_start_timestamp_at(MORNING, CHICAGO))["t"],
        "abstracts sent to the model": len(triage_inputs.offered_today_by_topic_id["t"]),
    }
    assert used_today == dict.fromkeys(used_today, 1)
    assert triage_inputs.today == date(2026, 12, 15)


def test_the_dashboard_shows_what_was_used_of_each_limit_over_the_day_the_limit_counts(two_days_connection, tmp_path):
    app = build_in_process_app(
        tmp_path / "home",
        config_replacements={'timezone = "America/New_York"': 'timezone = "America/Chicago"'},
    )
    insert_row(two_days_connection, "provider_request_budgets", provider_name="arxiv", budget_date="2026-12-15")
    budgets = describe_daily_budgets(two_days_connection, app.config, now=MORNING)
    own_limits = [budget for budget in budgets if not budget["label"].endswith(" requests")]
    assert len(own_limits) == 5 and all(budget["used"] == 1 for budget in own_limits)
    [provider_budget] = [budget for budget in budgets if budget["label"] == "arxiv requests"]
    assert "per UTC day" in provider_budget["note"]
    app.close()


def test_the_evening_collect_does_not_spend_the_slots_of_the_night(tmp_path):
    """18:30 in Chicago is 00:30 UTC of the next day. Counted in UTC days, that collect spent the next day's slots and
    the papers announced at midnight waited for the evening after."""
    app = build_in_process_app(
        tmp_path / "home",
        config_replacements={
            'timezone = "America/New_York"': 'timezone = "America/Chicago"',
            "daily_promotion_limit = 30": "daily_promotion_limit = 2",
            "near_cutoff_promotions = 3": "near_cutoff_promotions = 0",
        },
        topics_toml="""
[[topics]]
id = "team-safety"
question = "Can a runtime monitor reject a joint robot plan?"
""",
    )
    for number in range(8):
        record_collected_paper(
            app.connection,
            CollectedPaperRecord(
                provider="arxiv",
                provider_paper_id=f"2612.0100{number}",
                title=f"A runtime monitor for joint robot plan {number}",
                authors=("A. Author",),
                abstract=f"The monitor number {number} rejects a joint robot plan before it runs.",
                first_published_date="2019-05-01",
                latest_revision_date=None,
                source_version=None,
                discovery_route="arxiv-feed:cs.RO",
            ),
        )
    app.connection.commit()
    promoted_after = []
    for local_day, local_time in ((14, "12:30"), (14, "18:30"), (15, "00:30"), (15, "18:30")):
        hour, minute = map(int, local_time.split(":"))
        screen(app, moment=datetime(2026, 12, local_day, hour, minute, tzinfo=CHICAGO).astimezone(UTC))
        promoted_after.append(len(promoted_ids(app.connection)))
    assert promoted_after == [2, 2, 4, 4]
    app.close()


def test_no_other_code_starts_a_day_at_utc_midnight():
    source_dir = Path(__file__).parents[1] / "src" / "paperwatch"
    users = {
        path.relative_to(source_dir).as_posix()
        for path in source_dir.rglob("*.py")
        if ".replace(hour=0" in path.read_text(encoding="utf-8")
    }
    assert users == {"providers/provider_gateway.py"}
