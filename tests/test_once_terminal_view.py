"""The terminal view of `run --once`: short lines for the stages and finished jobs, failures always, and a closing
summary that names what needs attention with the command that tells more."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from conftest import build_in_process_app

from paperwatch.app.scheduler.once_run_summary import summarize_once_run
from paperwatch.app.scheduler.once_terminal_view import condense_child_line
from paperwatch.app.scheduler.supervisor import OnceRunOutcome
from paperwatch.core.errors import ModelCallTimedOut
from paperwatch.storage.database import write_transaction
from paperwatch.storage.dispatch_order import dispatch_order_for_older_paper
from paperwatch.storage.jobs import claim_next_due_job, enqueue_job_if_absent, record_job_attempt_failure
from paperwatch.storage.service_health import record_service_pause_until

LONG_SEARCH_LINE = (
    "OpenAlex recent openalex-recent:tpc_774047baeb8e2bb8:openalex:keywords:d5108083e6 (battery cycle life prediction): 1 pages, 100 records, "
    "96 new, 0 new readings of promoted papers queued; capped (first page only: later pages need a provider API "
    "key (it resumes from this cursor once a key is configured))"
)
HISTORICAL_SEARCH_LINE = (
    "Historical search history-plan:tpc_774047baeb8e2bb8:676b9d3b33 (verbalized confidence): 1 pages this run, "
    "5 new; 5 of 75 candidates admitted in total; active (in progress; resumes from saved cursors next run)"
)
SOURCE_TEXT_LINE = (
    "Source text: 0 from local files, 0 downloaded (0 downloads left today), 0 unavailable (abstract only), 0 "
    "waiting for download budget, 0 waiting for a paused provider (waited 0 s), 0 arXiv versions found for papers "
    "known by an arXiv id; extraction: 0 extracted"
)


def test_a_long_stage_line_keeps_its_label_and_first_numbers_without_internal_ids():
    assert condense_child_line("collect", LONG_SEARCH_LINE) == (
        "OpenAlex recent (battery cycle life prediction): 1 pages, 100 records, 96 new ..."
    )
    assert condense_child_line("collect", HISTORICAL_SEARCH_LINE) == (
        "Historical search (verbalized confidence): 1 pages this run, 5 new"
    )
    condensed = condense_child_line("collect", SOURCE_TEXT_LINE)
    assert condensed is not None and condensed.startswith(
        "Source text: 0 from local files, 0 downloaded, 0 unavailable"
    )
    assert len(condensed) <= 115 and condensed.endswith(" ...")


def test_short_lines_and_progress_lines_stay_whole_and_detail_lines_are_left_out():
    progress = "Screening: 512 of 2,169 papers embedded (about 3 min left at the rate so far)"
    assert condense_child_line("collect", progress) == progress
    assert condense_child_line("collect", "  coverage gap recorded; recovery search scheduled") is None
    assert condense_child_line("collect", "") is None


def test_work_shows_one_line_per_finished_job_without_job_ids_and_hides_idle_lines():
    assert condense_child_line(
        "work",
        "work: completed review_paper j_68ac6592d801fc55: review saved for paper p_57f496b17f27fec6 (abstract_only, "
        "1 reading section, best reading priority 65/100)",
    ) == (
        "reading: review saved for paper p_57f496b17f27fec6 (abstract_only, 1 reading section, best reading priority "
        "65/100)"
    )
    assert condense_child_line("work", "work: no job is due") is None


def test_failures_and_their_hints_always_reach_the_terminal_and_a_successful_report_says_nothing():
    failure = "paperwatch: FAILED [model] the model server did not answer"
    assert condense_child_line("work", failure) == failure
    assert condense_child_line("report", failure) == failure
    assert condense_child_line("report", "  hint: start the model server") == "hint: start the model server"
    assert condense_child_line("report", "published report for 2026-12-19 with 6 papers") is None


def test_the_summary_names_each_problem_with_the_command_that_tells_more(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    try:
        started_at = datetime.now(UTC) - timedelta(minutes=3)
        enqueue_job_if_absent(
            app.connection,
            job_key="test:failing",
            kind="test_job",
            paper_id=None,
            input_version="1",
            input_payload={},
            dispatch_order=dispatch_order_for_older_paper(50.0),
            max_attempts=1,
        )
        claimed_job = claim_next_due_job(app.connection, lease_duration_seconds=300)
        assert claimed_job is not None
        with write_transaction(app.connection):
            record_job_attempt_failure(
                app.connection, claimed_job, ModelCallTimedOut("no answer"), retry_delay_seconds=0
            )
            record_service_pause_until(
                app.connection, "provider:openalex", datetime(2099, 1, 1, tzinfo=UTC), "HTTP 429"
            )
        outcome = OnceRunOutcome(started_at=started_at, collect_status=1, report_status=3, failed_work_runs=1)
        summary = summarize_once_run(
            app.connection, app.config, outcome, datetime.now(UTC), reports_published_before=frozenset()
        )
    finally:
        app.close()
    command = f"paperwatch --home {app.config.home_dir}"
    assert summary[0].startswith("Done in 3 min.") and summary[0].endswith(", 1 failed.")
    assert summary[1].startswith("Report: not published (see ") and "report --now` publishes it" in summary[1]
    attention = summary[summary.index("Needs attention:") + 1 : -2]
    assert any(line.startswith("  - collect failed (status 1): see ") for line in attention)
    assert (
        f"  - 1 job failed (model: 1): `{command} status jobs` shows why, `{command} retry-failed` queues them again"
        in (attention)
    )
    assert f"  - the model did not answer: `{command} doctor` checks the model server" in attention
    assert f"  - provider openalex is paused after errors: `{command} status providers` shows until when" in attention
    assert any(line.startswith("  - the report failed (status 3): see ") for line in attention)
