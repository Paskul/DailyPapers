"""The long-running worker loop: run cycles until a stop is requested, sleeping while nothing is due.

While no job is due, or while a model is paused after an outage, the worker sleeps and issues zero inference calls
to it. A paused model is re-probed with its cheap health check (never billed) on an exponential back-off.

SIGTERM / SIGINT (e.g. the report service at the cutoff) request a stop: a wait for the model is aborted at once
(paperwatch.core.worker_stop), the current job goes back to the queue without using an attempt, and the loop ends.
With several job threads (`[worker] concurrency`), a signal cannot interrupt another thread's model call. Each job
thread goes back to the queue before its next call; a call already running gets until JOB_THREAD_STOP_GRACE_SECONDS
after the stop request to finish (a hosted answer that arrives in that time is kept). Then the main thread sends the
jobs still running back to the queue without using an attempt and the loop ends; the calls still in flight are
abandoned when the process exits (a local llama.cpp server cancels a generation whose connection closes; a hosted
call's spend reservation then stays "outcome unknown", paperwatch.models.spend_limits). Either way the worker ends
well within the supervisor's and systemd's stop grace.

An error that escapes a cycle (the database, a bug) is logged and the loop carries on after a short pause; the cycle
itself never leaves a claimed job behind unsettled when it can write (paperwatch.app.worker.work_cycle).

The batch route's steps (app/worker/batch_steps.py) run in the main thread after every cycle and while idle, or, with
job threads, every idle poll interval while the threads run.
"""

from __future__ import annotations

import dataclasses
import logging
import signal
import threading
import time
from collections.abc import Callable

from paperwatch.app.context import AppContext
from paperwatch.app.operator_requests import apply_operator_requests
from paperwatch.app.worker.batch_steps import run_batch_steps_between_jobs
from paperwatch.app.worker.job_admission import JobAdmission
from paperwatch.app.worker.work_cycle import (
    DiskFullWhileSaving,
    WorkCycleOutcome,
    WorkCycleReport,
    release_jobs_left_running_at_stop,
    run_single_work_cycle,
)
from paperwatch.config import DEFAULT_MODEL_NAME
from paperwatch.core.clock import utc_now
from paperwatch.core.plurals import count_noun
from paperwatch.core.worker_stop import (
    STOP_CHECK_INTERVAL_SECONDS,
    request_worker_stop,
    reset_worker_stop_request,
    stop_was_requested,
    wait_for_stop_request,
)
from paperwatch.models.registry import model_service_name
from paperwatch.storage.activity_log import COMPONENT_WORKER, recorded_activity
from paperwatch.storage.database import connect_database
from paperwatch.storage.jobs import find_next_job_due_time
from paperwatch.storage.service_health import read_service_health_state

LOGGER = logging.getLogger(__name__)
RETRY_AFTER_LOCK_TIMEOUT_SECONDS = 5.0
RETRY_AFTER_FULL_DISK_SECONDS = 600.0  # each try calls the model again (a hosted one is paid again) and may be lost too
MINIMUM_IDLE_SLEEP_SECONDS = 1.0
# How long after a stop request job threads may finish the model call they are in. Well below the 60 s the supervisor
# and the systemd unit give the worker before they kill it, so the jobs are always released, never charged.
JOB_THREAD_STOP_GRACE_SECONDS = 20.0


def run_worker_loop(
    app: AppContext,
    *,
    on_started: Callable[[], None],
    on_cycle_report: Callable[[WorkCycleReport], None],
    concurrency: int = 1,
) -> None:
    """Run work cycles until a stop is requested. `on_started` is called once the stop signals are handled, and
    `on_cycle_report` with the report of every cycle that did more than find no job due (from one thread at a time).

    With `concurrency` above 1, and models with more than one inference slot between them, up to that many job
    threads run cycles side by side (see run_job_threads); otherwise the main thread runs them one after another."""
    reset_worker_stop_request()
    job_admission = JobAdmission(app.model_registry)
    job_thread_count = min(concurrency, job_admission.useful_job_thread_count)

    def request_stop(signal_number: int, _frame: object) -> None:
        LOGGER.info("received signal %d; stopping now (a wait for the model is aborted)", signal_number)
        request_worker_stop()  # raises WorkerStopRequested if the main thread is waiting for the model

    previous_handlers = {
        signal_number: signal.signal(signal_number, request_stop) for signal_number in (signal.SIGTERM, signal.SIGINT)
    }
    on_started()
    try:
        run_detail = {"mode": "loop", "job_threads": job_thread_count}
        with recorded_activity(app.connection, "run", run_detail, component=COMPONENT_WORKER) as run_activity:
            if job_thread_count > 1:
                run_activity.add_detail(
                    completed_jobs=run_job_threads(app, job_thread_count, job_admission, on_cycle_report)
                )
                return
            completed_job_count = 0
            while not stop_was_requested():
                try:
                    cycle_report = run_single_work_cycle(app, probe_paused_model_now=False)
                except Exception:  # a database or programming error outside any job: log it and carry on
                    LOGGER.exception("unexpected error between jobs; trying again shortly")
                    wait_for_stop_request(RETRY_AFTER_LOCK_TIMEOUT_SECONDS)
                    continue
                if cycle_report.outcome != WorkCycleOutcome.NO_JOB_DUE:
                    on_cycle_report(cycle_report)
                completed_job_count += cycle_report.outcome == WorkCycleOutcome.JOB_COMPLETED
                if cycle_report.outcome == WorkCycleOutcome.STOPPED:
                    break
                run_batch_steps_between_jobs(app, queue_is_idle=cycle_report.outcome == WorkCycleOutcome.NO_JOB_DUE)
                apply_operator_requests(app)
                wait_for_stop_request(seconds_until_next_cycle(app, cycle_report))
            run_activity.add_detail(completed_jobs=completed_job_count)
    finally:
        for signal_number, previous_handler in previous_handlers.items():
            signal.signal(signal_number, previous_handler)


def run_job_threads(
    app: AppContext,
    job_thread_count: int,
    job_admission: JobAdmission,
    on_cycle_report: Callable[[WorkCycleReport], None],
) -> int:
    """Run `job_thread_count` job threads until a stop is requested; return how many jobs they completed.

    Each thread has its own database connection (a SQLite connection is never shared between threads) and runs
    the same cycle as the single-threaded loop: claim (under the admission lock), handle under its own lease
    keeper, commit or settle. A failure inside a job is settled for that job alone; an unexpected error outside a
    job is logged and the thread carries on after a short pause. A stop request cannot interrupt another thread's
    model call: each running job goes back to the queue before its next call, and a call still running
    JOB_THREAD_STOP_GRACE_SECONDS after the request is abandoned: its job is released here without using an attempt
    and the (daemon) thread is left to end with the process."""
    report_lock = threading.Lock()
    completed_job_counts = [0] * job_thread_count

    def run_cycles(thread_number: int) -> None:
        thread_app = dataclasses.replace(app, connection=connect_database(app.config.database_path))
        try:
            while not stop_was_requested():
                try:
                    cycle_report = run_single_work_cycle(
                        thread_app, probe_paused_model_now=False, job_admission=job_admission
                    )
                except Exception:  # a database or programming error outside any job: keep the other jobs running
                    LOGGER.exception("job thread %d: unexpected error between jobs", thread_number)
                    wait_for_stop_request(RETRY_AFTER_LOCK_TIMEOUT_SECONDS)
                    continue
                if cycle_report.outcome != WorkCycleOutcome.NO_JOB_DUE:
                    with report_lock:
                        on_cycle_report(cycle_report)
                completed_job_counts[thread_number] += cycle_report.outcome == WorkCycleOutcome.JOB_COMPLETED
                if cycle_report.outcome == WorkCycleOutcome.STOPPED:
                    return
                wait_for_stop_request(seconds_until_next_cycle(thread_app, cycle_report))
        finally:
            thread_app.connection.close()

    job_threads = [
        threading.Thread(
            target=run_cycles, args=(thread_number,), name=f"worker-job-{thread_number + 1}", daemon=True
        )  # daemon: a call abandoned at a stop must not keep the process alive
        for thread_number in range(job_thread_count)
    ]
    for job_thread in job_threads:
        job_thread.start()
    batch_steps_interval_seconds = float(app.config.worker.idle_poll_seconds)
    next_batch_steps_at = time.monotonic()
    stop_noticed_at: float | None = None
    while any(job_thread.is_alive() for job_thread in job_threads):
        time.sleep(STOP_CHECK_INTERVAL_SECONDS)  # short sleeps: the signal handler runs in this (the main) thread
        if stop_was_requested():
            stop_noticed_at = stop_noticed_at if stop_noticed_at is not None else time.monotonic()
            if time.monotonic() - stop_noticed_at >= JOB_THREAD_STOP_GRACE_SECONDS:
                _release_jobs_of_job_threads_at_stop(app, job_admission)
                break
        elif time.monotonic() >= next_batch_steps_at:
            run_batch_steps_between_jobs(app, queue_is_idle=False)
            apply_operator_requests(app)
            next_batch_steps_at = time.monotonic() + batch_steps_interval_seconds
    return sum(completed_job_counts)


def _release_jobs_of_job_threads_at_stop(app: AppContext, job_admission: JobAdmission) -> None:
    running_jobs = job_admission.running_jobs()
    try:
        released_count = release_jobs_left_running_at_stop(app, running_jobs)
    except Exception:  # e.g. a locked database: the leases expire and the jobs are reclaimed later
        LOGGER.exception("could not release the jobs still running at the stop")
        return
    LOGGER.info(
        "stopped with %s still in a model call; %d released without using an attempt",
        count_noun(len(running_jobs), "job"),
        released_count,
    )


def seconds_until_next_cycle(app: AppContext, cycle_report: WorkCycleReport) -> float:
    idle_poll_seconds = float(app.config.worker.idle_poll_seconds)
    if cycle_report.outcome == WorkCycleOutcome.NO_JOB_DUE:
        next_due_time = find_next_job_due_time(app.connection)
        if next_due_time is None:
            return idle_poll_seconds  # also how quickly newly collected work is noticed
        return min(idle_poll_seconds, max(MINIMUM_IDLE_SLEEP_SECONDS, (next_due_time - utc_now()).total_seconds()))
    if cycle_report.outcome == WorkCycleOutcome.MODEL_SERVICE_PAUSED:
        paused_model_name = (cycle_report.failure.model_name if cycle_report.failure else None) or DEFAULT_MODEL_NAME
        paused_until = read_service_health_state(app.connection, model_service_name(paused_model_name)).paused_until
        if paused_until is None:
            return MINIMUM_IDLE_SLEEP_SECONDS
        return min(idle_poll_seconds, max(MINIMUM_IDLE_SLEEP_SECONDS, (paused_until - utc_now()).total_seconds()))
    if isinstance(cycle_report.failure, DiskFullWhileSaving):
        return RETRY_AFTER_FULL_DISK_SECONDS
    if cycle_report.outcome == WorkCycleOutcome.JOB_RELEASED_UNCHARGED:
        return RETRY_AFTER_LOCK_TIMEOUT_SECONDS
    return 0.0  # a job just finished or failed: look for the next one immediately
