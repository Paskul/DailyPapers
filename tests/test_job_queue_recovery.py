"""The job queue recovers from what goes wrong around a job, without losing it and without running it for ever.

* an error while a result is committed or a job is settled never escapes the cycle with the job still claimed: a
  busy database releases it uncharged, anything else is charged, so a result that can never be written ends
  `failed` after max_attempts, and the single-threaded loop survives;
* a job whose worker stopped during every attempt is failed instead of being run again;
* full text that is missing at dispatch falls back to the abstract reading, and the paper is read;
* a reading the spend limit holds is not released by `collect`;
* a paused model's jobs are skipped, not waited for, and keep their place for when it is back;
* a failed reread of a reviewed paper leaves the paper `complete`;
* after a stop, job threads end within their grace even while a model call hangs, and their jobs are released
  uncharged.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from datetime import timedelta

import pytest
from conftest import build_in_process_app
from test_concurrent_work import (
    GENEROUS_SPEND_LIMITS,
    TEST_JOB_KIND,
    WAIT_SECONDS,
    enqueue_test_jobs,
    fake_with_slots,
    single_model_registry,
)
from test_paper_identity_and_readings import BASE_RECORD, collect, load_test_app

from paperwatch.app.worker import job_handlers, loop, work_cycle
from paperwatch.app.worker.job_handlers import JobHandlerResult
from paperwatch.app.worker.loop import run_worker_loop
from paperwatch.app.worker.work_cycle import WorkCycleOutcome, run_single_work_cycle
from paperwatch.config import ModelSettings
from paperwatch.core.clock import utc_now, utc_now_timestamp
from paperwatch.core.errors import ModelServiceUnavailable, SpendLimitReached, UnexpectedWorkerError
from paperwatch.core.worker_stop import request_worker_stop, reset_worker_stop_request
from paperwatch.models.registry import ModelRegistry, RegisteredModel
from paperwatch.models.service_guard import record_model_outage
from paperwatch.pipeline.discovery.phrase_suggestions import SUGGEST_PHRASES_JOB_KIND
from paperwatch.roles.base import run_role_once
from paperwatch.roles.healthcheck import HEALTHCHECK_EXPECTED_FINAL_ANSWER, HEALTHCHECK_ROLE
from paperwatch.storage.database import write_transaction
from paperwatch.storage.dispatch_order import dispatch_order_for_older_paper
from paperwatch.storage.jobs import (
    COMPARE_REVIEWS_JOB_KIND,
    REVIEW_PAPER_JOB_KIND,
    claim_next_due_job,
    enqueue_job_if_absent,
    release_job_without_charging_attempt,
)
from paperwatch.storage.reading_queue import (
    enqueue_reading_if_needed,
    new_reading_generation_id,
    settle_readings_held_for_source_text,
)
from paperwatch.storage.service_health import record_service_success


def expire_running_leases(connection: sqlite3.Connection) -> None:
    connection.execute("UPDATE jobs SET lease_expires_at = '2000-01-01T00:00:00Z' WHERE status = 'running'")


def handler_whose_writes_raise(error: Exception, calls: list[int]):
    def handle(_app, claimed_job) -> JobHandlerResult:
        calls.append(claimed_job.attempts_including_this_one)

        def write(_connection) -> None:
            raise error

        return JobHandlerResult(write, "written")

    return handle


def only_job(app) -> dict:
    return dict(app.connection.execute("SELECT status, attempts, max_attempts, last_error FROM jobs").fetchone())


def paper_status(app, paper_id: str) -> str:
    return app.connection.execute("SELECT status FROM papers WHERE paper_id = ?", (paper_id,)).fetchone()[0]


# --------------------------------------------------------------------------------------------------------------------
# Errors while committing or settling
# --------------------------------------------------------------------------------------------------------------------


def test_a_result_that_can_never_be_written_is_charged_each_time_and_fails_after_max_attempts(tmp_path, monkeypatch):
    app = load_test_app(tmp_path)
    paper_id, _ = collect(app, BASE_RECORD)
    calls: list[int] = []
    broken_writes = handler_whose_writes_raise(sqlite3.IntegrityError("constraint failed while writing"), calls)
    monkeypatch.setitem(job_handlers.JOB_HANDLERS_BY_KIND, REVIEW_PAPER_JOB_KIND, broken_writes)

    outcomes = []
    for _ in range(5):
        app.connection.execute("UPDATE jobs SET due_at = '2000-01-01T00:00:00Z' WHERE status = 'queued'")
        outcomes.append(run_single_work_cycle(app, probe_paused_model_now=False).outcome)
    assert outcomes[:3] == [
        WorkCycleOutcome.JOB_RETRY_SCHEDULED,
        WorkCycleOutcome.JOB_RETRY_SCHEDULED,
        WorkCycleOutcome.JOB_FAILED_PERMANENTLY,
    ]
    assert outcomes[3:] == [WorkCycleOutcome.NO_JOB_DUE] * 2
    assert calls == [1, 2, 3]
    job = only_job(app)
    assert (job["status"], job["attempts"]) == ("failed", 3)
    assert "saving the result of review_paper" in job["last_error"] and "IntegrityError" in job["last_error"]
    assert paper_status(app, paper_id) == "failed"


def test_a_busy_database_while_saving_releases_the_job_without_using_an_attempt(tmp_path, monkeypatch):
    app = load_test_app(tmp_path)
    paper_id, _ = collect(app, BASE_RECORD)
    calls: list[int] = []
    busy_writes = handler_whose_writes_raise(sqlite3.OperationalError("database is locked"), calls)
    monkeypatch.setitem(job_handlers.JOB_HANDLERS_BY_KIND, REVIEW_PAPER_JOB_KIND, busy_writes)

    report = run_single_work_cycle(app, probe_paused_model_now=False)
    assert report.outcome == WorkCycleOutcome.JOB_RELEASED_UNCHARGED
    job = only_job(app)
    assert (job["status"], job["attempts"]) == ("queued", 0)
    assert "locked by another writer" in job["last_error"]
    assert paper_status(app, paper_id) == "queued"


def test_the_single_threaded_loop_survives_an_error_that_escapes_a_cycle(tmp_path, monkeypatch):
    app = load_test_app(tmp_path)
    collect(app, BASE_RECORD)
    real_cycle = work_cycle.run_single_work_cycle
    cycle_calls = []

    def cycle_that_fails_once(*arguments, **keywords):
        cycle_calls.append(1)
        if len(cycle_calls) == 1:
            raise sqlite3.OperationalError("disk I/O error")
        return real_cycle(*arguments, **keywords)

    monkeypatch.setattr(loop, "run_single_work_cycle", cycle_that_fails_once)
    monkeypatch.setattr(loop, "RETRY_AFTER_LOCK_TIMEOUT_SECONDS", 0.05)
    reports = []

    def stop_after_the_job(report) -> None:
        reports.append(report)
        if report.outcome == WorkCycleOutcome.JOB_COMPLETED:
            request_worker_stop()

    run_worker_loop(app, on_started=lambda: None, on_cycle_report=stop_after_the_job)
    reset_worker_stop_request()
    assert [report.outcome for report in reports] == [WorkCycleOutcome.JOB_COMPLETED]
    assert only_job(app)["status"] == "done"


def test_a_job_whose_worker_stopped_during_every_attempt_is_failed_instead_of_run_again(tmp_path, monkeypatch):
    app = load_test_app(tmp_path)
    paper_id, _ = collect(app, BASE_RECORD)
    for _ in range(3):  # three workers claimed the job and died before settling it
        assert claim_next_due_job(app.connection, lease_duration_seconds=60) is not None
        expire_running_leases(app.connection)
    calls: list[int] = []
    monkeypatch.setitem(
        job_handlers.JOB_HANDLERS_BY_KIND, REVIEW_PAPER_JOB_KIND, handler_whose_writes_raise(RuntimeError(), calls)
    )

    assert run_single_work_cycle(app, probe_paused_model_now=False).outcome == WorkCycleOutcome.NO_JOB_DUE
    assert calls == []
    job = only_job(app)
    assert (job["status"], job["attempts"]) == ("failed", 3)
    assert job["last_error"].startswith("the worker stopped during each of its 3 attempts")
    assert paper_status(app, paper_id) == "failed"


# --------------------------------------------------------------------------------------------------------------------
# Readings: missing full text, spend-limit holds, rereads
# --------------------------------------------------------------------------------------------------------------------


def test_full_text_missing_at_dispatch_falls_back_to_the_abstract_reading_and_the_paper_is_read(tmp_path):
    app = load_test_app(tmp_path)
    paper_id, _ = collect(app, BASE_RECORD)  # the abstract reading is queued
    edition_id = app.connection.execute(
        "SELECT edition_id FROM paper_editions WHERE paper_id = ?", (paper_id,)
    ).fetchone()[0]
    with write_transaction(app.connection):  # full text was extracted, but its file is not in the cache
        app.connection.execute(
            """INSERT INTO edition_source_texts (edition_id, paper_id, acquisition_status, extraction_status,
                   extracted_text_file_name, normalized_text_sha256, extracted_text_characters, updated_at)
               VALUES (?, ?, 'acquired', 'extracted', ?, ?, 5000, ?)""",
            (edition_id, paper_id, "a" * 64 + ".txt", "b" * 64, utc_now_timestamp()),
        )
        enqueue_reading_if_needed(
            app.connection, paper_id, dispatch_order=dispatch_order_for_older_paper(0.5), max_attempts=3
        )

    fallback = run_single_work_cycle(app, probe_paused_model_now=False)
    assert "the next best input was queued instead" in fallback.message
    assert paper_status(app, paper_id) == "queued"
    assert run_single_work_cycle(app, probe_paused_model_now=False).outcome == WorkCycleOutcome.JOB_COMPLETED
    assert app.connection.execute("SELECT COUNT(*) FROM reviews WHERE paper_id = ?", (paper_id,)).fetchone()[0] == 1
    assert paper_status(app, paper_id) == "complete"


def test_collect_releases_only_the_readings_it_held_not_the_ones_the_spend_limit_holds(tmp_path):
    app = load_test_app(tmp_path)
    collect(app, BASE_RECORD)
    claimed = claim_next_due_job(app.connection, lease_duration_seconds=300)
    assert claimed is not None
    tomorrow = utc_now() + timedelta(hours=20)
    with write_transaction(app.connection):
        assert release_job_without_charging_attempt(
            app.connection,
            claimed,
            SpendLimitReached("daily hosted spend limit reached", resumes_at=tomorrow),
            not_due_before=tomorrow,
        )
        held_for_text = enqueue_job_if_absent(
            app.connection,
            job_key="held-for-text",
            kind=REVIEW_PAPER_JOB_KIND,
            paper_id=claimed.paper_id,
            input_version="other-input",
            input_payload={**claimed.input_payload, "reading_generation": "g_held"},
            dispatch_order=dispatch_order_for_older_paper(0.5),
            max_attempts=3,
            due_at="2999-01-01T00:00:00Z",
        )
        assert held_for_text
        outcome = settle_readings_held_for_source_text(app.connection)
    assert outcome.released == 1
    due_by_key = dict(app.connection.execute("SELECT job_key, due_at FROM jobs").fetchall())
    assert due_by_key["held-for-text"] <= utc_now_timestamp()
    spend_held_key = next(key for key in due_by_key if key != "held-for-text")
    assert due_by_key[spend_held_key] > utc_now_timestamp()


def test_a_reread_that_fails_permanently_leaves_a_reviewed_paper_complete(tmp_path, monkeypatch):
    app = load_test_app(tmp_path)
    paper_id, _ = collect(app, BASE_RECORD)
    assert run_single_work_cycle(app, probe_paused_model_now=False).outcome == WorkCycleOutcome.JOB_COMPLETED
    with write_transaction(app.connection):
        enqueue_reading_if_needed(
            app.connection,
            paper_id,
            dispatch_order=dispatch_order_for_older_paper(0.5),
            max_attempts=1,
            reading_generation=new_reading_generation_id(),
            operator_reason="check the new prompt",
        )

    def failing_reread(_app, _claimed_job) -> JobHandlerResult:
        raise UnexpectedWorkerError("the reread failed")

    monkeypatch.setitem(job_handlers.JOB_HANDLERS_BY_KIND, REVIEW_PAPER_JOB_KIND, failing_reread)
    report = run_single_work_cycle(app, probe_paused_model_now=False)
    assert report.outcome == WorkCycleOutcome.JOB_FAILED_PERMANENTLY
    assert paper_status(app, paper_id) == "complete"


# --------------------------------------------------------------------------------------------------------------------
# Paused models
# --------------------------------------------------------------------------------------------------------------------


def test_jobs_of_a_paused_model_are_skipped_and_keep_their_place_until_it_is_back(tmp_path, monkeypatch):
    app = build_in_process_app(tmp_path / "home")
    app.connection.execute("UPDATE jobs SET status = 'done'")
    second_model = RegisteredModel("second", ModelSettings(backend="fake"), fake_with_slots(1))
    app.model_registry = ModelRegistry(
        {
            "default": RegisteredModel("default", ModelSettings(backend="fake"), fake_with_slots(1)),
            "second": second_model,
        },
        {"phrase_suggester": "second"},
    )
    for job_key, kind, order in (("first", SUGGEST_PHRASES_JOB_KIND, 90.0), ("later", COMPARE_REVIEWS_JOB_KIND, 10.0)):
        enqueue_job_if_absent(
            app.connection,
            job_key=job_key,
            kind=kind,
            paper_id=None,
            input_version="1",
            input_payload={},
            dispatch_order=dispatch_order_for_older_paper(order),
            max_attempts=3,
        )
    handled: list[str] = []

    def record_handling(_app, claimed_job) -> JobHandlerResult:
        handled.append(claimed_job.job_key)
        return JobHandlerResult(lambda connection: None, "handled")

    for kind in (SUGGEST_PHRASES_JOB_KIND, COMPARE_REVIEWS_JOB_KIND):
        monkeypatch.setitem(job_handlers.JOB_HANDLERS_BY_KIND, kind, record_handling)
    record_model_outage(app.connection, second_model, ModelServiceUnavailable("connection refused"))

    assert run_single_work_cycle(app, probe_paused_model_now=False).outcome == WorkCycleOutcome.JOB_COMPLETED
    paused_report = run_single_work_cycle(app, probe_paused_model_now=False)
    assert paused_report.outcome == WorkCycleOutcome.MODEL_SERVICE_PAUSED
    assert paused_report.failure is not None and paused_report.failure.model_name == "second"
    assert handled == ["later"]
    first_job = app.connection.execute("SELECT status, attempts FROM jobs WHERE job_key = 'first'").fetchone()
    assert tuple(first_job) == ("queued", 0)

    record_service_success(app.connection, second_model.service_name)
    assert run_single_work_cycle(app, probe_paused_model_now=False).outcome == WorkCycleOutcome.JOB_COMPLETED
    assert handled == ["later", "first"]
    app.close()


# --------------------------------------------------------------------------------------------------------------------
# Stopping job threads
# --------------------------------------------------------------------------------------------------------------------


def test_after_a_stop_job_threads_end_within_their_grace_and_hanging_calls_leave_their_jobs_uncharged(
    tmp_path, monkeypatch
):
    app = build_in_process_app(tmp_path / "home", config_replacements=GENEROUS_SPEND_LIMITS)
    calls_in_flight = threading.Barrier(3, timeout=WAIT_SECONDS)  # two calls and the test
    let_calls_return = threading.Event()

    def hang_until_released(_request) -> str:
        calls_in_flight.wait()
        let_calls_return.wait(WAIT_SECONDS)
        return HEALTHCHECK_EXPECTED_FINAL_ANSWER

    app.model_registry = single_model_registry(
        fake_with_slots(2, hosted=True, answers={HEALTHCHECK_ROLE.role_name: hang_until_released})
    )
    app.connection.execute("UPDATE jobs SET status = 'done'")
    enqueue_test_jobs(app, 2)

    def handle_with_one_call(job_app, claimed_job) -> JobHandlerResult:
        run_role_once(
            role_definition=HEALTHCHECK_ROLE,
            role_input={},
            model_call_settings=job_app.model_call_settings,
            model_registry=job_app.model_registry,
            connection=job_app.connection,
            job_id=claimed_job.job_id,
        )
        return JobHandlerResult(lambda connection: None, "one call")

    monkeypatch.setitem(job_handlers.JOB_HANDLERS_BY_KIND, TEST_JOB_KIND, handle_with_one_call)
    monkeypatch.setattr(loop, "JOB_THREAD_STOP_GRACE_SECONDS", 0.5)

    def stop_while_both_calls_hang() -> None:
        calls_in_flight.wait()
        request_worker_stop()

    stopper = threading.Thread(target=stop_while_both_calls_hang)
    stopper.start()
    started = time.monotonic()
    try:
        run_worker_loop(app, on_started=lambda: None, on_cycle_report=lambda report: None, concurrency=2)
        loop_seconds = time.monotonic() - started
        jobs = app.connection.execute("SELECT status, attempts FROM jobs WHERE kind = ?", (TEST_JOB_KIND,)).fetchall()
    finally:
        let_calls_return.set()  # let the abandoned threads end before the stop flag is reset for other tests
        stopper.join(WAIT_SECONDS)
        for job_thread in [thread for thread in threading.enumerate() if thread.name.startswith("worker-job-")]:
            job_thread.join(WAIT_SECONDS)
        reset_worker_stop_request()
    assert loop_seconds < WAIT_SECONDS / 2  # the calls hung for up to WAIT_SECONDS; the loop did not wait for them
    assert [tuple(job) for job in jobs] == [("queued", 0), ("queued", 0)]
    # A call that returned after its job was released finds the lease gone and changes nothing.
    statuses = [row[0] for row in app.connection.execute("SELECT status FROM jobs WHERE kind = ?", (TEST_JOB_KIND,))]
    assert statuses == ["queued", "queued"]
    app.close()


@pytest.fixture(autouse=True)
def _no_stop_request_leaks_between_tests():
    reset_worker_stop_request()
    yield
    reset_worker_stop_request()
