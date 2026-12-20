"""A failed collect is tried again, a stopped one is not, and neither counts as the day's collect.

The supervisor retries a failed collect after its usual growing delay, at most COLLECT_ATTEMPTS_PER_SCHEDULED_TIME
times for one scheduled collect time, then says so once and waits for the next collect time. A collect stopped by a
signal is not a failure. The run history read from the activity log leaves out failed, stopped and crashed collect
runs, and remembers that the home has collected even after the activity log has pruned its first runs.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta

from conftest import build_in_process_app
from test_scheduler_supervisor import STUB_SCRIPT, StubWorld, start_in_thread, stop_and_join

from paperwatch.app.scheduler.due_runs import RunHistory, find_due_runs
from paperwatch.app.scheduler.scheduler_run import read_run_history
from paperwatch.app.scheduler.supervisor import COLLECT_ATTEMPTS_PER_SCHEDULED_TIME
from paperwatch.config import ReportSettings, ScheduleSettings
from paperwatch.core.paper_records import CollectedPaperRecord
from paperwatch.pipeline.page_ingestion import ingest_records_with_checkpoints
from paperwatch.storage.activity_log import COMPONENT_COLLECT, OUTCOME_STOPPED, recorded_activity
from paperwatch.storage.schedule_history import load_collect_run_times

# The stubs' scheduled collect is 06:30 New York (10:30 UTC); the last successful collect was the day before.
COLLECTED_YESTERDAY = RunHistory(
    datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 6, 9, 14, 0, tzinfo=UTC), frozenset({"2026-06-10"})
)
STUB_KILLED_BY_SIGTERM = (
    STUB_SCRIPT
    + """elif behaviour == "killed_by_sigterm":
    record("killed")
    os.kill(os.getpid(), signal.SIGTERM)
"""
)


def test_a_failed_collect_is_retried_with_back_off_and_given_up_until_the_next_collect_time(tmp_path):
    world = StubWorld(tmp_path, {"collect": "crash", "work": "run"}, history=COLLECTED_YESTERDAY)
    supervisor = world.supervisor()
    thread = start_in_thread(supervisor)
    try:
        world.wait_for(lambda: world.events().count("collect crash") == COLLECT_ATTEMPTS_PER_SCHEDULED_TIME)
        time.sleep(1.5)  # restart delays are 0.1 .. 0.4 s: a fourth attempt would have started by now
        assert world.events().count("collect start --await-ratings") == COLLECT_ATTEMPTS_PER_SCHEDULED_TIME
        world.now += timedelta(days=1)  # the next scheduled collect time has passed
        world.wait_for(
            lambda: world.events().count("collect start --await-ratings") == COLLECT_ATTEMPTS_PER_SCHEDULED_TIME + 1
        )
    finally:
        stop_and_join(supervisor, thread)
    retry_lines = [line for line in world.emitted if line.startswith("collect exited with status 3")]
    assert retry_lines[0] == "collect exited with status 3; next start in 0.1 s"
    assert retry_lines[COLLECT_ATTEMPTS_PER_SCHEDULED_TIME - 1] == (
        "collect exited with status 3; the 06:30 collect failed 3 times; the next attempt is at the next collect time"
    )


def test_a_collect_stopped_by_a_signal_is_not_a_failure_and_is_not_restarted(tmp_path):
    world = StubWorld(tmp_path, {"collect": "killed_by_sigterm", "work": "run"}, history=COLLECTED_YESTERDAY)
    (world.directory / "stub.py").write_text(STUB_KILLED_BY_SIGTERM)
    supervisor = world.supervisor()
    thread = start_in_thread(supervisor)
    try:
        world.wait_for(lambda: "collect killed" in world.events())
        time.sleep(1.0)
    finally:
        stop_and_join(supervisor, thread)
    assert world.events().count("collect start --await-ratings") == 1
    assert "collect was stopped (was killed by SIGTERM); it runs again at the next collect time" in world.emitted
    assert not world.failing_reports


def test_failed_stopped_and_crashed_collect_runs_do_not_count_as_the_days_collect(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    try:
        with recorded_activity(app.connection, "run", component=COMPONENT_COLLECT):
            pass
        app.connection.execute("UPDATE activity_log SET started_at = '2026-06-09T14:00:00Z'")
        successful_start = datetime(2026, 6, 9, 14, 0, tzinfo=UTC)
        for outcome, finished in (("failed", True), (OUTCOME_STOPPED, True), (None, False)):
            app.connection.execute(
                """INSERT INTO activity_log (activity_id, component, step, process_id, process_token, started_at,
                       finished_at, outcome)
                   VALUES (?, 'collect', 'run', 1, 'p-gone', '2026-06-10T10:31:00Z', ?, ?)""",
                (f"act_{outcome}", "2026-06-10T10:40:00Z" if finished else None, outcome),
            )
        assert load_collect_run_times(app.connection, lambda token: False).last_started_at == successful_start
        # Without a liveness check (or while its process lives) an unfinished run is a collect in progress.
        assert load_collect_run_times(app.connection, lambda token: True).last_started_at == datetime(
            2026, 6, 10, 10, 31, tzinfo=UTC
        )
        history = read_run_history(app.connection, app.config.process_run_dir)  # 'p-gone' holds no lock
        assert history.last_collect_started_at == successful_start
        due = find_due_runs(
            ScheduleSettings(collect_times=("06:30",)),
            ReportSettings(timezone="America/New_York", publish_time="07:00"),
            datetime(2026, 6, 10, 15, 0, tzinfo=UTC),
            history,
        )
        assert due.collect_due
    finally:
        app.close()


def test_a_home_that_was_off_longer_than_the_activity_log_keeps_still_counts_as_having_collected(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    try:
        ingest_records_with_checkpoints(
            app.connection,
            [
                CollectedPaperRecord(
                    provider="arxiv",
                    provider_paper_id="2601.00001v1",
                    title="Synthetic paper",
                    authors=("A. Synthetic",),
                    abstract="SYNTHETIC abstract.",
                    first_published_date="2026-01-01",
                    latest_revision_date=None,
                    source_version="v1",
                    discovery_route="test:arxiv-feed",
                )
            ],
            admission_limit=None,
            active_seed_paper_ids=frozenset(),
            max_attempts_per_job=3,
        )
        app.connection.execute("UPDATE papers SET discovered_at = '2026-01-05T08:00:00Z'")
        # The first collect after 40 days off has pruned every older collect row; only its own row is left.
        with recorded_activity(app.connection, "run", component=COMPONENT_COLLECT):
            pass
        times = load_collect_run_times(app.connection)
        assert times.first_started_at == datetime(2026, 1, 5, 8, 0, tzinfo=UTC)
    finally:
        app.close()
