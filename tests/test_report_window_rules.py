"""The report's statements about earlier reports and new releases use the same rules as its selection.

* the opening's line about new releases counts and rates them as the selection does (active topics only);
* a catch-up report for an earlier date never treats a later report as "previous".
"""

from __future__ import annotations

from test_collection import test_clock  # noqa: F401  (pytest fixture)
from test_daily_report import (
    FIRST_REPORT_DATE,
    HOURS_TO_PASS_THE_FIRST_CUTOFF,
    add_reviewed_papers,
    app,  # noqa: F401  (pytest fixture)
    publish,
    reported_paper_ids,
)
from test_evidence_reading import PARAGRAPH_FILLER, drain, install_extracted_text

from paperwatch.core.paper_records import CollectedPaperRecord
from paperwatch.pipeline.reporting.report_snapshot import load_frozen_report_snapshot
from paperwatch.storage.catalog import record_collected_paper
from paperwatch.storage.database import write_transaction
from paperwatch.storage.dispatch_order import dispatch_order_for_operator_request
from paperwatch.storage.promotions import promote_paper_directly_and_queue_review
from paperwatch.storage.reading_queue import enqueue_reading_if_needed
from paperwatch.topics.topic_operations import pause_topic


def test_the_new_release_line_rates_new_releases_only_by_active_topics(app, test_clock):  # noqa: F811
    add_reviewed_papers(app, 1, strong=True)  # rated 82 for its only topic
    with write_transaction(app.connection):
        pause_topic(app.connection, "team-safety", created_by="test")
    test_clock.advance(hours=HOURS_TO_PASS_THE_FIRST_CUTOFF)
    report_text = publish(app, FIRST_REPORT_DATE)
    assert reported_paper_ids(app, FIRST_REPORT_DATE) == []
    assert "- New releases: 1 reviewed since then, 0 selected (best reading priority 0/100)" in report_text


def test_a_catch_up_report_never_compares_with_a_later_report(app, test_clock):  # noqa: F811
    [paper_id] = add_reviewed_papers(app, 1, strong=True)  # the abstract reading, before the first cutoff
    test_clock.advance(days=1)
    install_extracted_text(
        app,
        paper_id,
        "1 Introduction\nWe measured 42 blocked exits across 7 warehouse trials.\n\n"
        + PARAGRAPH_FILLER * 12
        + "\n\n2 Results\nThe monitor rejected every plan that blocked an exit in all 7 trials.\n",
    )
    with write_transaction(app.connection):
        enqueue_reading_if_needed(
            app.connection, paper_id, dispatch_order=dispatch_order_for_operator_request(), max_attempts=3
        )
    drain(app)
    test_clock.advance(hours=HOURS_TO_PASS_THE_FIRST_CUTOFF)
    later_report = publish(app, "2026-11-17")  # reports the full-text reading
    assert reported_paper_ids(app, "2026-11-17") == [paper_id]

    catch_up_report = publish(app, FIRST_REPORT_DATE)  # the missed earlier date: the abstract reading was the latest
    assert reported_paper_ids(app, FIRST_REPORT_DATE) == [paper_id]
    assert "· update ·" not in catch_up_report and "Recommended on" not in catch_up_report
    assert "· update ·" not in later_report


def test_a_catch_up_report_counts_only_what_existed_at_its_own_cutoff(app, test_clock):  # noqa: F811
    add_reviewed_papers(app, 1, strong=True)  # known, read and queued-for-nothing before the first cutoff
    test_clock.advance(hours=HOURS_TO_PASS_THE_FIRST_CUTOFF)
    later_paper_id = record_collected_paper(
        app.connection,
        CollectedPaperRecord(
            provider="fixture",
            provider_paper_id="synthetic-0002",
            title="Weak runtime monitor study 02",
            authors=("A. Author",),
            abstract="We check joint robot plans against human exits with monitor variant 2.",
            first_published_date="2026-11-15",
            latest_revision_date=None,
            source_version="v1",
            discovery_route="test:fixture",
        ),
    ).paper_id
    assert promote_paper_directly_and_queue_review(app.connection, later_paper_id, max_attempts=3)  # queued, unread

    publish(app, FIRST_REPORT_DATE)  # written after the cutoff; the later paper did not exist at the cutoff
    statistics = load_frozen_report_snapshot(app.connection, FIRST_REPORT_DATE).statistics
    assert statistics.papers_in_catalog == 1
    assert statistics.jobs_queued == 0
