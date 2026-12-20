"""The daily report's "Also read" list: every paper read in the report's window that the report does not rank,
with the selection's reason when it is not simply below the threshold, frozen with the snapshot.
The topic assessor of test_daily_report scores "Strong" papers 82 and "Weak" papers 44 (floor 65)."""

from __future__ import annotations

import json

from conftest import build_in_process_app
from test_collection import test_clock  # noqa: F401  (pytest fixture)
from test_daily_report import (
    FIRST_REPORT_DATE,
    HOURS_TO_PASS_THE_FIRST_CUTOFF,
    WriterOutageModelClient,
    add_reviewed_papers,
    publish,
    rate_strong_papers_high,
)
from test_evidence_reading import drain

from paperwatch.app.report_run import load_selected_reviews_as_frozen
from paperwatch.app.scheduler.once_run_summary import describe_report_contents
from paperwatch.core.paper_records import CollectedPaperRecord
from paperwatch.pipeline.reporting.daily_report_rendering import render_daily_report
from paperwatch.pipeline.reporting.report_also_read import (
    MAXIMUM_ALSO_READ_LINES,
    AlsoReadList,
    collect_also_read,
)
from paperwatch.pipeline.reporting.report_comparisons import load_comparison_summaries
from paperwatch.pipeline.reporting.report_selection import UnrankedReason, select_report_entries
from paperwatch.pipeline.reporting.report_snapshot import load_frozen_report_snapshot
from paperwatch.pipeline.reporting.report_synthesis import write_report_synthesis
from paperwatch.roles.fake_answers import FAKE_ANSWER_BUILDERS_BY_ROLE, build_fake_model_client
from paperwatch.storage.catalog import record_collected_paper
from paperwatch.storage.database import write_transaction
from paperwatch.storage.once_run_queries import load_report_publication_record
from paperwatch.storage.promotions import promote_paper_directly_and_queue_review


def open_app(tmp_path, config_replacements: dict[str, str] | None = None, model_client=None):
    return build_in_process_app(
        tmp_path / "home",
        model_client=model_client or build_fake_model_client({"topic_assessor": rate_strong_papers_high}),
        config_replacements=config_replacements,
    )


def also_read_section(report_text: str) -> str:
    assert "## Also read" in report_text
    return report_text.split("## Also read", 1)[1].split("\n## ", 1)[0]


def add_reviewed_paper_titled(app, title: str) -> str:
    paper_id = record_collected_paper(
        app.connection,
        CollectedPaperRecord(
            provider="fixture",
            provider_paper_id="synthetic-hostile",
            title=title,
            authors=("A. Author",),
            abstract="We check joint robot plans against human exits with a runtime monitor.",
            first_published_date="2026-11-15",
            latest_revision_date=None,
            source_version="v1",
            discovery_route="test:fixture",
        ),
    ).paper_id
    assert promote_paper_directly_and_queue_review(app.connection, paper_id, max_attempts=3)
    drain(app)
    return paper_id


def test_unranked_readings_are_listed_by_priority_with_the_rule_that_kept_them_out(
    tmp_path,
    test_clock,  # noqa: F811
):
    app = open_app(tmp_path, {"max_papers_per_report = 15": "max_papers_per_report = 1"})
    strong_paper_ids = add_reviewed_papers(app, 2, strong=True)
    weak_paper_ids = add_reviewed_papers(app, 3, strong=False, first_number=10)
    with write_transaction(app.connection):
        app.connection.execute(
            """INSERT INTO paper_withdrawals (paper_id, notice_kind, reported_by_route, detected_at)
               VALUES (?, 'retracted', 'test:fixture', '2026-11-16T11:30:00Z')""",
            (weak_paper_ids[0],),
        )
    test_clock.advance(hours=HOURS_TO_PASS_THE_FIRST_CUTOFF)
    report_text = publish(app, FIRST_REPORT_DATE)

    section = also_read_section(report_text)
    assert "relevant` tells the ranker" in section and "reading priority reaches 65" in section
    lines = [line for line in section.splitlines() if line.startswith("- ")]
    ranked_paper_id = app.connection.execute("SELECT paper_id FROM report_items").fetchone()[0]
    held_paper_id = next(paper_id for paper_id in strong_paper_ids if paper_id != ranked_paper_id)
    assert len(lines) == 4, "one held strong paper and three weak ones; the ranked paper is not listed again"
    assert lines[0].startswith("- 8") and f"`{held_paper_id}`" in lines[0]
    assert lines[0].endswith("— held for a later report (daily limit)")
    retracted_line = next(line for line in lines if f"`{weak_paper_ids[0]}`" in line)
    assert retracted_line.endswith("— retracted")
    below_lines = [line for line in lines[1:] if line != retracted_line]
    assert all(" — " not in line for line in below_lines), "below the threshold needs no words"
    paper_ids_in_order = [line.rsplit("`p_", 1)[1].split("`")[0] for line in lines[1:]]
    assert paper_ids_in_order == sorted(paper_ids_in_order), "equal priorities: by paper id"
    review_id = app.connection.execute("SELECT review_id FROM reviews WHERE paper_id = ?", (held_paper_id,)).fetchone()[
        0
    ]
    assert f"](<../papers/{held_paper_id}/{review_id}.md>)" in lines[0]
    assert "topic `team-safety`" in lines[0] and " · 2026 · " in lines[0]
    assert report_text.index("## Ranked papers") < report_text.index("## Also read")
    assert report_text.index("## Also read") < report_text.index("## Comparisons and corrections")
    assert "\n\n## Comparisons and corrections" in report_text

    record = load_report_publication_record(app.connection, FIRST_REPORT_DATE)
    assert record is not None and (record.paper_count, record.also_read_count) == (1, 4)
    assert describe_report_contents(record) == '1 paper; 4 more read, listed under "Also read"'
    app.close()


def test_the_once_summary_names_the_listed_readings_also_when_none_is_ranked(tmp_path, test_clock):  # noqa: F811
    app = open_app(tmp_path)
    add_reviewed_papers(app, 2, strong=False)
    test_clock.advance(hours=HOURS_TO_PASS_THE_FIRST_CUTOFF)
    publish(app, FIRST_REPORT_DATE)
    record = load_report_publication_record(app.connection, FIRST_REPORT_DATE)
    assert record is not None
    assert describe_report_contents(record) == '0 papers ranked; 2 read, listed under "Also read"'

    snapshot_record = json.loads(app.connection.execute("SELECT snapshot_json FROM reports").fetchone()[0])
    del snapshot_record["also_read"], snapshot_record["also_read_not_shown"]
    with write_transaction(app.connection):
        app.connection.execute("UPDATE reports SET snapshot_json = ?", (json.dumps(snapshot_record),))
    older_record = load_report_publication_record(app.connection, FIRST_REPORT_DATE)
    assert older_record is not None and describe_report_contents(older_record) == "0 papers"
    app.close()


def test_a_seed_paper_is_listed_as_a_seed(tmp_path, test_clock):  # noqa: F811
    app = open_app(tmp_path)
    strong_paper_ids = add_reviewed_papers(app, 2, strong=True)
    window = ("0000", "2026-11-16T12:00:00Z")
    topic_ids = frozenset(topic.topic_id for topic in app.load_active_topics())
    selection = select_report_entries(
        app.connection,
        report_date=FIRST_REPORT_DATE,
        cutoff_at=window[1],
        minimum_reading_priority=65,
        maximum_entries=15,
        excluded_paper_ids=frozenset({strong_paper_ids[1]}),
        reportable_topic_ids=topic_ids,
    )
    also_read = collect_also_read(
        app.connection,
        window,
        ranked_review_ids=frozenset(entry.review_id for entry in selection.entries),
        unranked_reason_by_review_id=selection.unranked_reason_by_review_id,
        reportable_topic_ids=topic_ids,
    )
    assert [(entry.paper_id, entry.unranked_reason) for entry in also_read.entries] == [
        (strong_paper_ids[1], UnrankedReason.SEED.value)
    ]
    app.close()


def test_the_list_is_cut_at_thirty_lines_and_counts_the_rest(tmp_path, test_clock):  # noqa: F811
    app = open_app(tmp_path)
    for first_number in (1, 12, 23):
        add_reviewed_papers(app, 11, strong=False, first_number=first_number)
    test_clock.advance(hours=HOURS_TO_PASS_THE_FIRST_CUTOFF)
    report_text = publish(app, FIRST_REPORT_DATE)
    section = also_read_section(report_text)
    lines = [line for line in section.splitlines() if line.startswith("- ")]
    assert len(lines) == MAXIMUM_ALSO_READ_LINES + 1
    assert lines[-1] == "- … and 3 more: see `paperwatch status papers` or the dashboard."
    assert "selected today: **0**" in report_text, "the section appears also when no paper reaches the threshold"
    app.close()


def test_the_list_is_frozen_and_an_older_snapshot_renders_without_it(tmp_path, test_clock):  # noqa: F811
    app = open_app(tmp_path)
    add_reviewed_papers(app, 2, strong=False)
    test_clock.advance(hours=HOURS_TO_PASS_THE_FIRST_CUTOFF)
    published_text = publish(app, FIRST_REPORT_DATE)
    assert "## Also read" in published_text

    def render_from_stored_snapshot() -> str:
        snapshot = load_frozen_report_snapshot(app.connection, FIRST_REPORT_DATE)
        selected_reviews = load_selected_reviews_as_frozen(app.connection, snapshot)
        comparisons = load_comparison_summaries(app.connection, snapshot.comparison_ids)
        synthesis = write_report_synthesis(
            app, app.config.report, app.load_active_topics(), snapshot, selected_reviews, comparisons
        )
        return render_daily_report(snapshot, selected_reviews, comparisons, synthesis, banner=app.config.display.banner)

    add_reviewed_papers(app, 1, strong=False, first_number=50)  # completed after the cutoff: not in this report
    assert render_from_stored_snapshot() == published_text, "the same snapshot gives the same bytes"

    snapshot_record = json.loads(app.connection.execute("SELECT snapshot_json FROM reports").fetchone()[0])
    del snapshot_record["also_read"], snapshot_record["also_read_not_shown"]
    with write_transaction(app.connection):
        app.connection.execute("UPDATE reports SET snapshot_json = ?", (json.dumps(snapshot_record),))
    assert load_frozen_report_snapshot(app.connection, FIRST_REPORT_DATE).also_read == AlsoReadList()
    older_text = render_from_stored_snapshot()
    section_start = published_text.index("\n## Also read")
    section_end = published_text.find("\n## ", section_start + 1)
    if section_end == -1:  # the last section: the report ends with one line break
        assert older_text == published_text[:section_start].rstrip() + "\n"
    else:
        assert older_text == published_text[:section_start] + published_text[section_end:]
    app.close()


def test_the_list_appears_when_the_overview_fell_back_to_saved_summaries(tmp_path, test_clock):  # noqa: F811
    model_client = WriterOutageModelClient(
        {"topic_assessor": rate_strong_papers_high}, answer_builders_by_role=FAKE_ANSWER_BUILDERS_BY_ROLE
    )
    app = open_app(tmp_path, model_client=model_client)
    add_reviewed_papers(app, 1, strong=True)
    weak_paper_id = add_reviewed_papers(app, 1, strong=False, first_number=10)[0]
    model_client.server_is_down = True
    test_clock.advance(hours=HOURS_TO_PASS_THE_FIRST_CUTOFF)
    report_text = publish(app, FIRST_REPORT_DATE)
    assert "**Fallback report:**" in report_text
    assert f"`{weak_paper_id}`" in also_read_section(report_text)
    app.close()


def test_a_hostile_title_stays_inert_text_in_the_list(tmp_path, test_clock):  # noqa: F811
    app = open_app(tmp_path)
    paper_id = add_reviewed_paper_titled(
        app, "Weak [click](https://evil.example/x) `code`\n## Injected heading <b>bold</b>"
    )
    test_clock.advance(hours=HOURS_TO_PASS_THE_FIRST_CUTOFF)
    section = also_read_section(publish(app, FIRST_REPORT_DATE))
    line = next(line for line in section.splitlines() if f"`{paper_id}`" in line)
    assert "\\[click\\]" in line and "https\\[:\\]//evil" in line and "](https" not in line
    assert "\\`code\\`" in line and "&lt;b&gt;" in line
    assert "\n## Injected" not in section and "Injected heading" in line
    review_id = app.connection.execute("SELECT review_id FROM reviews WHERE paper_id = ?", (paper_id,)).fetchone()[0]
    assert f"](<../papers/{paper_id}/{review_id}.md>)" in line
    app.close()
