"""One cycle of the worker: guard the model services, claim a due job, run its handler under a renewed lease, and
commit its writes, or settle its failure.

Before claiming, every model a job kind uses is checked: the kinds whose models are paused after an outage are left
out of the claim, so the worker takes the next job it can run, and the skipped jobs keep their place in the dispatch
order for when the model is back. Jobs whose worker stopped during every attempt are failed before the claim.

While the handler runs, a JobLeaseKeeper thread renews the job's short lease, so a crashed worker's job is
reclaimable quickly while a live worker keeps its job however long the model takes. A stop request
(paperwatch.core.worker_stop) sends the current job back to the queue WITHOUT using an attempt; saved stage results of
a long paper are kept, so the next run continues with the first missing section. A job whose model call waits for a
batch (paperwatch.core.batch_wait) is parked without using an attempt until the batch answers.

An error while the result is committed or the job is settled never escapes the cycle with the job still claimed: a
busy database or a full disk sends the job back without using an attempt, and any other error is charged as a failed
attempt that names what failed. Saved reading stages are kept either way, so a retry repeats only the calls whose
results were not saved.
"""

from __future__ import annotations

import functools
import logging
import sqlite3
from dataclasses import dataclass
from enum import StrEnum

from paperwatch.app.context import AppContext
from paperwatch.app.worker.job_admission import JobAdmission, model_names_by_job_kind
from paperwatch.app.worker.job_handlers import JOB_HANDLERS_BY_KIND
from paperwatch.app.worker.lease_keeper import JobLeaseKeeper
from paperwatch.core.batch_wait import JobWaitsForBatch
from paperwatch.core.errors import (
    InferenceLockTimeout,
    PaperwatchError,
    SpendLimitReached,
    UnexpectedWorkerError,
    UnsafeOutputPath,
)
from paperwatch.core.plurals import count_noun
from paperwatch.core.worker_stop import WorkerStopRequested, stop_was_requested
from paperwatch.models.service_guard import ensure_model_service_available
from paperwatch.storage.activity_log import COMPONENT_WORKER, recorded_activity
from paperwatch.storage.catalog import set_paper_status
from paperwatch.storage.database import write_transaction
from paperwatch.storage.database_failures import DISK_FULL_HINT, is_disk_full_error
from paperwatch.storage.jobs import (
    ATTEMPT_SETTLEMENT_FAILED_PERMANENTLY,
    ATTEMPT_SETTLEMENT_LEASE_LOST,
    REVIEW_PAPER_JOB_KIND,
    ClaimedJob,
    claim_next_due_job,
    fail_jobs_whose_worker_stopped_on_every_attempt,
    finish_job_with_writes,
    park_job_waiting_for_batch,
    record_job_attempt_failure,
    release_job_without_charging_attempt,
)
from paperwatch.storage.reading_queue import refresh_paper_status_from_work

LOGGER = logging.getLogger(__name__)


class WorkCycleOutcome(StrEnum):
    NO_JOB_DUE = "no_job_due"
    JOB_COMPLETED = "job_completed"
    JOB_RETRY_SCHEDULED = "job_retry_scheduled"
    JOB_FAILED_PERMANENTLY = "job_failed_permanently"
    JOB_RELEASED_UNCHARGED = "job_released_uncharged"  # e.g. inference lock busy; not the job's fault
    MODEL_SERVICE_PAUSED = "model_service_paused"
    LEASE_LOST = "lease_lost"  # another worker reclaimed the job; our result was discarded
    STOPPED = "stopped"  # a stop request interrupted the job; it went back to the queue without using an attempt
    JOB_WAITING_FOR_BATCH = "job_waiting_for_batch"  # parked until its batch requests have results
    # Neither the result nor the failure could be written (the database stayed unavailable): the job stays claimed
    # until its lease runs out, and is then claimed again with the attempt charged.
    JOB_LEFT_CLAIMED = "job_left_claimed"


@dataclass(frozen=True)
class WorkCycleReport:
    outcome: WorkCycleOutcome
    message: str
    job_id: str | None = None
    paper_id: str | None = None
    failure: PaperwatchError | None = None


def run_single_work_cycle(
    app: AppContext, *, probe_paused_model_now: bool, job_admission: JobAdmission | None = None
) -> WorkCycleReport:
    """One cycle on `app.connection`. A job thread of a concurrent worker passes its process's `job_admission`, which
    decides which job kinds may be claimed and counts the claimed job as running until the cycle ends."""
    model_outages = _find_paused_models(app, probe_now_even_if_backing_off=probe_paused_model_now)
    paused_kinds = frozenset(
        kind
        for kind, model_names in model_names_by_job_kind(app.model_registry).items()
        if model_names & model_outages.keys()
    )
    if stop_was_requested():  # a stop arrived during the health check: claim nothing new
        return WorkCycleReport(WorkCycleOutcome.STOPPED, "stop requested; no job claimed")
    _fail_jobs_whose_worker_always_stopped(app)
    lease_seconds = app.config.worker.lease_seconds
    if job_admission is None:
        claimed_job = claim_next_due_job(
            app.connection, lease_duration_seconds=lease_seconds, excluded_kinds=paused_kinds
        )
    else:
        claimed_job = job_admission.claim(
            lambda excluded_kinds: claim_next_due_job(
                app.connection, lease_duration_seconds=lease_seconds, excluded_kinds=excluded_kinds | paused_kinds
            )
        )
    if claimed_job is None:
        if model_outages:  # the jobs that are due wait for a paused model; the loop sleeps until it may be back
            outage = next(iter(model_outages.values()))
            return WorkCycleReport(WorkCycleOutcome.MODEL_SERVICE_PAUSED, str(outage), failure=outage)
        return WorkCycleReport(WorkCycleOutcome.NO_JOB_DUE, "no job is due")
    try:
        return _run_claimed_job_with_activity(app, claimed_job)
    finally:
        if job_admission is not None:
            job_admission.finish(claimed_job)


def _find_paused_models(app: AppContext, *, probe_now_even_if_backing_off: bool) -> dict[str, PaperwatchError]:
    """The models (by name) whose work is paused after an outage, each with the pause that describes it. A pause
    whose back-off is over gets its cheap health probe here (ensure_model_service_available)."""
    used_model_names = set().union(*model_names_by_job_kind(app.model_registry).values())
    model_outages: dict[str, PaperwatchError] = {}
    for model in app.model_registry.models:
        if model.name not in used_model_names or model.name in model_outages:
            continue
        try:
            ensure_model_service_available(
                app.connection, model, probe_now_even_if_backing_off=probe_now_even_if_backing_off
            )
        except PaperwatchError as outage:
            if not outage.is_service_outage:
                raise
            outage.model_name = outage.model_name or model.name
            model_outages[model.name] = outage
    return model_outages


def _fail_jobs_whose_worker_always_stopped(app: AppContext) -> None:
    with write_transaction(app.connection):
        abandoned_jobs = fail_jobs_whose_worker_stopped_on_every_attempt(app.connection)
        for abandoned_job in abandoned_jobs:
            if abandoned_job.paper_id and abandoned_job.kind == REVIEW_PAPER_JOB_KIND:
                refresh_paper_status_from_work(app.connection, abandoned_job.paper_id)
    for abandoned_job in abandoned_jobs:
        LOGGER.warning(
            "job %s (%s) failed: its worker stopped during each of its %s",
            abandoned_job.job_id,
            abandoned_job.kind,
            count_noun(abandoned_job.attempts, "attempt"),
        )


def _run_claimed_job_with_activity(app: AppContext, claimed_job: ClaimedJob) -> WorkCycleReport:
    """Run the claimed job and settle it. Nothing raised after the claim leaves the job claimed unnoticed: an error
    from the commit or the settlement is settled here (_settle_after_error_outside_handler)."""
    try:
        return _record_and_run_claimed_job(app, claimed_job)
    except Exception as error_outside_handler:  # noqa: BLE001  # the handler's own errors are settled inside
        return _settle_after_error_outside_handler(app, claimed_job, error_outside_handler)


def _record_and_run_claimed_job(app: AppContext, claimed_job: ClaimedJob) -> WorkCycleReport:
    if claimed_job.paper_id and claimed_job.kind == REVIEW_PAPER_JOB_KIND:
        with write_transaction(app.connection):
            set_paper_status(app.connection, claimed_job.paper_id, "reviewing")
    LOGGER.info(
        "claimed %s (%s, attempt %d/%d)",
        claimed_job.job_id,
        claimed_job.kind,
        claimed_job.attempts_including_this_one,
        claimed_job.max_attempts,
    )
    job_detail = {
        "job_id": claimed_job.job_id,
        "kind": claimed_job.kind,
        "paper_id": claimed_job.paper_id,
        "attempt": claimed_job.attempts_including_this_one,
        "max_attempts": claimed_job.max_attempts,
    }
    with recorded_activity(app.connection, "job", job_detail, component=COMPONENT_WORKER) as job_activity:
        cycle_report = _run_claimed_job(app, claimed_job)
        job_activity.end_as(
            ACTIVITY_OUTCOME_BY_CYCLE_OUTCOME.get(cycle_report.outcome, cycle_report.outcome.value),
            note=None if cycle_report.outcome == WorkCycleOutcome.JOB_COMPLETED else cycle_report.message,
        )
    return cycle_report


# How a job's activity-log row ends (the dashboard shows it next to the job).
ACTIVITY_OUTCOME_BY_CYCLE_OUTCOME = {
    WorkCycleOutcome.JOB_COMPLETED: "ok",
    WorkCycleOutcome.JOB_RETRY_SCHEDULED: "retry",
    WorkCycleOutcome.JOB_FAILED_PERMANENTLY: "failed",
    WorkCycleOutcome.JOB_RELEASED_UNCHARGED: "released",
    WorkCycleOutcome.MODEL_SERVICE_PAUSED: "paused",
    WorkCycleOutcome.LEASE_LOST: "lease_lost",
    WorkCycleOutcome.STOPPED: "stopped",
    WorkCycleOutcome.JOB_WAITING_FOR_BATCH: "waiting_for_batch",
    WorkCycleOutcome.JOB_LEFT_CLAIMED: "left_claimed",
}


def _run_claimed_job(app: AppContext, claimed_job: ClaimedJob) -> WorkCycleReport:
    """Run the handler under a renewed lease, then commit its writes, or settle the failure."""
    try:
        job_handler = JOB_HANDLERS_BY_KIND.get(claimed_job.kind)
        if job_handler is None:
            raise UnexpectedWorkerError(f"no handler registered for job kind '{claimed_job.kind}'")
        with JobLeaseKeeper(
            app.config.database_path,
            claimed_job,
            lease_duration_seconds=app.config.worker.lease_seconds,
            renewal_interval_seconds=app.config.worker.lease_renewal_interval_seconds,
        ):
            handler_result = job_handler(app, claimed_job)
    except WorkerStopRequested as stop_request:
        return _release_job_after_stop_request(app, claimed_job, stop_request)
    except JobWaitsForBatch as batch_wait:
        return _park_job_for_batch(app, claimed_job, batch_wait)
    except PaperwatchError as failure:
        return _settle_failed_job(app, claimed_job, failure)
    except Exception as unexpected_exception:  # a bug: charge the attempt so it cannot loop forever
        if is_disk_full_error(unexpected_exception):
            raise  # no bug: _settle_after_error_outside_handler releases the job
        LOGGER.exception("unexpected error while handling %s", claimed_job.job_id)
        return _settle_failed_job(app, claimed_job, UnexpectedWorkerError(repr(unexpected_exception)))

    if not finish_job_with_writes(app.connection, claimed_job, handler_result.write_results):
        return WorkCycleReport(
            WorkCycleOutcome.LEASE_LOST,
            f"lease on {claimed_job.job_id} was lost; result discarded so a newer worker's result is not overwritten",
            job_id=claimed_job.job_id,
            paper_id=claimed_job.paper_id,
        )
    completion_message = f"completed {claimed_job.kind} {claimed_job.job_id}: {handler_result.describe_completion()}"
    if handler_result.after_commit is not None:
        try:
            handler_result.after_commit()
        except UnsafeOutputPath as unsafe_path:  # an altered row: `report` skips it too, `status` counts it
            LOGGER.warning("note of %s skipped: %s", claimed_job.job_id, unsafe_path)
            completion_message += f" (note skipped: {unsafe_path}; see `paperwatch status`)"
        except Exception as output_failure:  # noqa: BLE001  # the result is committed; `report` restores the note
            LOGGER.warning("note of %s not written: %r", claimed_job.job_id, output_failure)
            completion_message += f" (note not written yet: {output_failure}; `report` will restore it)"
    return WorkCycleReport(
        WorkCycleOutcome.JOB_COMPLETED, completion_message, job_id=claimed_job.job_id, paper_id=claimed_job.paper_id
    )


class JobInterruptedByStopRequest(PaperwatchError):
    """Recorded as the job's last error when a stop request sent it back to the queue (no attempt is used)."""

    failed_component = "worker"


class DatabaseBusyWhileSettling(PaperwatchError):
    """The database stayed locked by another writer while the job's result or failure was written; the job goes
    back to the queue without using an attempt (it is not the job's fault)."""

    failed_component = "database"


class DiskFullWhileSaving(PaperwatchError):
    """The database could not grow while the job's results were written; the job goes back to the queue without using
    an attempt (it is not the job's fault)."""

    failed_component = "database"


def is_database_busy_error(error: BaseException) -> bool:
    """True for SQLite's "database is locked" / "database is busy": another writer held the lock past the busy
    timeout. Waiting and trying again is the remedy; nothing is wrong with the job."""
    if not isinstance(error, sqlite3.OperationalError):
        return False
    primary_error_code = getattr(error, "sqlite_errorcode", -1) & 0xFF
    if primary_error_code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
        return True
    message = str(error).lower()
    return "database is locked" in message or "database is busy" in message


def _settle_after_error_outside_handler(app: AppContext, claimed_job: ClaimedJob, error: Exception) -> WorkCycleReport:
    """Settle a job after its commit or settlement raised, or after its handler met a full disk. A busy database and a
    full disk release it without using an attempt; a PaperwatchError is settled as the handler's own would be;
    anything else is charged as a failed attempt whose message names what failed, so a result that can never be
    written ends as `failed` instead of looping."""
    failure: PaperwatchError
    if is_database_busy_error(error):
        LOGGER.warning("database busy while settling %s: %s", claimed_job.job_id, error)
        failure = DatabaseBusyWhileSettling(
            f"the database was locked by another writer while the result of {claimed_job.kind} {claimed_job.job_id} "
            f"was saved ({error}); it goes back to the queue without using an attempt"
        )
    elif is_disk_full_error(error):
        LOGGER.error("the disk is full; the result of %s was not saved: %s", claimed_job.job_id, error)
        failure = DiskFullWhileSaving(
            f"the disk is full, so the result of {claimed_job.kind} {claimed_job.job_id} was not saved ({error})",
            operator_hint=DISK_FULL_HINT,
        )
    elif isinstance(error, PaperwatchError):
        LOGGER.warning("error while saving the result of %s: %s", claimed_job.job_id, error)
        failure = error
    else:
        LOGGER.error("unexpected error while saving the result of %s", claimed_job.job_id, exc_info=error)
        failure = UnexpectedWorkerError(
            f"saving the result of {claimed_job.kind} {claimed_job.job_id} failed: {type(error).__name__}: {error}"
        )
    try:
        return _settle_failed_job(app, claimed_job, failure)
    except Exception as settle_error:  # noqa: BLE001  # e.g. the database is still locked: the lease decides later
        LOGGER.error("could not settle %s either: %r", claimed_job.job_id, settle_error)
        return WorkCycleReport(
            WorkCycleOutcome.JOB_LEFT_CLAIMED,
            f"{failure}; settling job {claimed_job.job_id} failed too ({type(settle_error).__name__}: {settle_error}), "
            "so it stays claimed until its lease runs out and is then tried again with this attempt counted",
            job_id=claimed_job.job_id,
            paper_id=claimed_job.paper_id,
            failure=failure,
        )


def release_jobs_left_running_at_stop(app: AppContext, claimed_jobs: list[ClaimedJob]) -> int:
    """Send back, without using an attempt, the jobs of job threads that did not settle themselves before the stop's
    deadline (their model calls are abandoned with the process). A thread that settles later finds its lease gone and
    changes nothing. Saved reading stages are kept. Returns how many were released."""
    released_count = 0
    for claimed_job in claimed_jobs:
        interruption = JobInterruptedByStopRequest(
            "the worker stopped while this job's model call was still running; the call was abandoned"
        )
        with write_transaction(app.connection):
            if release_job_without_charging_attempt(app.connection, claimed_job, interruption):
                released_count += 1
                if claimed_job.paper_id and claimed_job.kind == REVIEW_PAPER_JOB_KIND:
                    refresh_paper_status_from_work(app.connection, claimed_job.paper_id)
    return released_count


def _release_job_after_stop_request(
    app: AppContext, claimed_job: ClaimedJob, stop_request: WorkerStopRequested
) -> WorkCycleReport:
    interruption = JobInterruptedByStopRequest(str(stop_request))
    with write_transaction(app.connection):
        released = release_job_without_charging_attempt(app.connection, claimed_job, interruption)
        if released and claimed_job.paper_id and claimed_job.kind == REVIEW_PAPER_JOB_KIND:
            refresh_paper_status_from_work(app.connection, claimed_job.paper_id)
    message = (
        f"stopped during {claimed_job.kind} {claimed_job.job_id}; "
        + (
            "it is back in the queue without using an attempt"
            if released
            else "its lease was already lost, so the newer worker's state is left untouched"
        )
        + "; saved reading stages are kept"
    )
    return WorkCycleReport(WorkCycleOutcome.STOPPED, message, job_id=claimed_job.job_id, paper_id=claimed_job.paper_id)


def _park_job_for_batch(app: AppContext, claimed_job: ClaimedJob, batch_wait: JobWaitsForBatch) -> WorkCycleReport:
    with write_transaction(app.connection):
        parked = park_job_waiting_for_batch(app.connection, claimed_job)
        if parked and claimed_job.paper_id and claimed_job.kind == REVIEW_PAPER_JOB_KIND:
            refresh_paper_status_from_work(app.connection, claimed_job.paper_id)
    if not parked:
        return WorkCycleReport(
            WorkCycleOutcome.LEASE_LOST,
            f"{batch_wait}; lease on {claimed_job.job_id} was already lost, so the newer worker's state is left untouched",
            job_id=claimed_job.job_id,
            paper_id=claimed_job.paper_id,
        )
    return WorkCycleReport(
        WorkCycleOutcome.JOB_WAITING_FOR_BATCH,
        f"{batch_wait}; job {claimed_job.job_id} is parked until the batch answers (no attempt used)",
        job_id=claimed_job.job_id,
        paper_id=claimed_job.paper_id,
    )


def _settle_failed_job(app: AppContext, claimed_job: ClaimedJob, failure: PaperwatchError) -> WorkCycleReport:
    report_about_this_job = functools.partial(
        WorkCycleReport, job_id=claimed_job.job_id, paper_id=claimed_job.paper_id, failure=failure
    )
    lease_lost_report = report_about_this_job(
        WorkCycleOutcome.LEASE_LOST,
        f"{failure}; lease on {claimed_job.job_id} was already lost, so the newer worker's state is left untouched",
    )
    with write_transaction(app.connection):
        if failure.is_service_outage or isinstance(
            failure, InferenceLockTimeout | SpendLimitReached | DatabaseBusyWhileSettling | DiskFullWhileSaving
        ):
            # Not the job's fault: it goes back without using an attempt. A reached spend limit holds it back until
            # the day or month rolls over; a paused model is checked again before each cycle (and probed by
            # `work --once`), so its jobs stay due.
            if not release_job_without_charging_attempt(
                app.connection,
                claimed_job,
                failure,
                not_due_before=failure.resumes_at if isinstance(failure, SpendLimitReached) else None,
            ):
                return lease_lost_report
            outcome = (
                WorkCycleOutcome.MODEL_SERVICE_PAUSED
                if failure.is_service_outage
                else WorkCycleOutcome.JOB_RELEASED_UNCHARGED
            )
            paused_model = f"model '{failure.model_name}' is paused; " if failure.model_name else ""
            message = (
                f"{failure}; {paused_model}job {claimed_job.job_id} returned to the queue without using an attempt"
            )
        else:
            settlement = record_job_attempt_failure(
                app.connection, claimed_job, failure, app.config.worker.retry_delay_seconds
            )
            if settlement == ATTEMPT_SETTLEMENT_LEASE_LOST:
                return lease_lost_report
            if settlement == ATTEMPT_SETTLEMENT_FAILED_PERMANENTLY:
                outcome = WorkCycleOutcome.JOB_FAILED_PERMANENTLY
                message = (
                    f"{failure}; job {claimed_job.job_id} failed permanently after "
                    f"{count_noun(claimed_job.attempts_including_this_one, 'attempt')}"
                )
            else:
                outcome = WorkCycleOutcome.JOB_RETRY_SCHEDULED
                message = (
                    f"{failure}; job {claimed_job.job_id} will retry "
                    f"(attempt {claimed_job.attempts_including_this_one}/{claimed_job.max_attempts} used)"
                )
        if claimed_job.paper_id and claimed_job.kind == REVIEW_PAPER_JOB_KIND:
            # Derived from all the paper's work: a failed reread of a paper that has a review stays `complete`.
            refresh_paper_status_from_work(app.connection, claimed_job.paper_id)
    if claimed_job.paper_id:
        message += f"; paper {claimed_job.paper_id} is preserved"
    return report_about_this_job(outcome, message)
