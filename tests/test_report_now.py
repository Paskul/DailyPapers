"""`paperwatch report --now`: today's report with the current time as its cutoff, before or after the scheduled one.

What `run --once` relies on: a one-off run after the publish time still reports what it has just read, the next
scheduled report covers what was completed after that moment, and a second `--now` the same day changes nothing and
says where the newer readings are.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime

import pytest
from test_collection import test_clock  # noqa: F401  (pytest fixture)
from test_daily_report import (
    FIRST_REPORT_DATE,
    add_reviewed_papers,
    app,  # noqa: F401  (pytest fixture)
    publish,
    reported_paper_ids,
)

from paperwatch.config import ReportSettings
from paperwatch.core.errors import ConfigurationError
from paperwatch.interfaces.cli.commands.report_command import run_report_command
from paperwatch.pipeline.reporting.report_schedule import resolve_report_timing

NEW_YORK = ReportSettings(timezone="America/New_York")  # publish time 07:00 = 12:00 UTC in November


def publish_now(app, capsys) -> str:  # noqa: F811
    """Run `report --now` and return what it printed."""
    capsys.readouterr()
    assert run_report_command(app, argparse.Namespace(report_date=None, publish_early=False, publish_now=True)) == 0
    return capsys.readouterr().out


def test_now_before_the_scheduled_cutoff_publishes_today_with_the_current_time_as_cutoff():
    moment = datetime(2026, 11, 16, 11, 0, 30, 999, tzinfo=UTC)  # 06:00 New York
    timing = resolve_report_timing(NEW_YORK, moment, None, publish_early=False, publish_now=True)
    assert timing.report_date == "2026-11-16"
    assert timing.cutoff_at == datetime(2026, 11, 16, 11, 0, 30, tzinfo=UTC)
    assert timing.published_early and not timing.cutoff_after_schedule


def test_now_after_the_scheduled_cutoff_publishes_today_with_the_current_time_not_the_scheduled_one():
    moment = datetime(2026, 11, 16, 20, 48, tzinfo=UTC)  # 15:48 New York, the 07:00 cutoff long past
    timing = resolve_report_timing(NEW_YORK, moment, None, publish_early=False, publish_now=True)
    assert timing.report_date == "2026-11-16"
    assert timing.cutoff_at == moment and timing.scheduled_cutoff_at == datetime(2026, 11, 16, 12, 0, tzinfo=UTC)
    assert timing.published_early and timing.cutoff_after_schedule
    # --early keeps its meaning: after the cutoff, today's report with the scheduled cutoff
    early = resolve_report_timing(NEW_YORK, moment, None, publish_early=True)
    assert early.cutoff_at == early.scheduled_cutoff_at and not early.published_early


def test_now_publishes_only_todays_report():
    moment = datetime(2026, 11, 16, 20, 48, tzinfo=UTC)
    assert resolve_report_timing(NEW_YORK, moment, "2026-11-16", publish_early=False, publish_now=True).report_date
    with pytest.raises(ConfigurationError):
        resolve_report_timing(NEW_YORK, moment, "2026-11-15", publish_early=False, publish_now=True)


def test_now_and_early_together_are_refused(app):  # noqa: F811
    with pytest.raises(ConfigurationError):
        run_report_command(app, argparse.Namespace(report_date=None, publish_early=True, publish_now=True))


def test_a_late_now_report_holds_what_was_read_after_the_scheduled_cutoff_and_the_next_report_starts_after_it(
    app,  # noqa: F811
    test_clock,  # noqa: F811
    capsys,
):
    read_before_the_cutoff = add_reviewed_papers(app, 1, strong=True)  # 06:00 New York
    test_clock.advance(hours=4)  # 10:00 New York: three hours after the 07:00 cutoff
    read_after_the_cutoff = add_reviewed_papers(app, 1, strong=True, first_number=20)
    printed = publish_now(app, capsys)
    assert "published report for 2026-11-16 with 2 papers" in printed and "cutoff 2026-11-16 10:00" in printed
    assert sorted(reported_paper_ids(app, FIRST_REPORT_DATE)) == sorted(read_before_the_cutoff + read_after_the_cutoff)
    report_text = (app.config.daily_reports_dir / f"{FIRST_REPORT_DATE}.md").read_text()
    assert "- Cutoff: 2026-11-16 10:00 America/New_York (15:00 UTC) · **a one-off run**" in report_text
    assert "the daily schedule's cutoff is 2026-11-16 07:00 America/New_York (12:00 UTC)" in report_text
    assert "published early" not in report_text

    test_clock.advance(hours=1)  # 11:00 New York
    read_after_the_late_report = add_reviewed_papers(app, 1, strong=True, first_number=40)
    test_clock.advance(hours=20, minutes=1)  # 07:01 New York the next day: its scheduled cutoff has just passed
    next_report_text = publish(app)
    assert reported_paper_ids(app, "2026-11-17") == read_after_the_late_report
    assert "- Previous report: 2026-11-16, 21 h earlier" in next_report_text  # from the late cutoff, not 07:00
    assert "1 review completed" in next_report_text
    assert "one-off" not in next_report_text and "published early" not in next_report_text


def test_a_second_now_the_same_day_changes_nothing_and_says_where_the_newer_readings_wait(
    app,  # noqa: F811
    test_clock,  # noqa: F811
    capsys,
):
    test_clock.advance(hours=4)  # 10:00 New York
    add_reviewed_papers(app, 1, strong=True)
    publish_now(app, capsys)
    report_path = app.config.daily_reports_dir / f"{FIRST_REPORT_DATE}.md"
    published_bytes = report_path.read_bytes()

    test_clock.advance(hours=1)
    add_reviewed_papers(app, 2, strong=True, first_number=20)
    add_reviewed_papers(app, 1, strong=False, first_number=30)  # below the floor: in no report
    changes_before = app.connection.total_changes
    printed = publish_now(app, capsys)
    assert report_path.read_bytes() == published_bytes
    assert reported_paper_ids(app, FIRST_REPORT_DATE) and len(reported_paper_ids(app, FIRST_REPORT_DATE)) == 1
    assert "report for 2026-11-16 already published (cutoff 2026-11-16 10:00" in printed and "1 paper)" in printed
    assert (
        "2 finished readings held for the report of 2026-11-17 (cutoff 2026-11-17 07:00 America/New_York "
        "(12:00 UTC)) (1 more below the reading-priority floor appear in no report)" in printed
    )
    assert f"read them now as notes in {app.config.paper_notes_dir} or in the dashboard's Papers view" in printed
    assert app.connection.total_changes - changes_before <= 2  # the activity log's run row, nothing else
