"""The batch route's steps in the worker: reconcile, poll, store results, submit, and release parked jobs.

The worker runs `run_batch_steps` between jobs and while idle, from one thread at a time (BATCH_STEPS_LOCK; a call
that finds the lock taken does nothing). Steps 1 and 2 run for every model with a batch interface that has a batch
in progress, so a batch already sent is collected even after its model's `batch` setting was turned off; step 3 only
for models with `batch = true`:

1. Reconcile: a submission still `submitting` RECONCILE_AFTER after its intent was recorded was interrupted between
   "submitted" and "recorded" (a crash, a timeout). The provider's batches created since the intent are listed. The
   provider shows a batch's request ids only in its results, so a batch is adopted only when it is the one unknown
   batch in the window with the same number of requests. With none, the provider never created the batch, and its
   requests are pending again. With more than one, which is ours cannot be told: the requests are counted at their
   estimate as possibly paid and sent again. The SDK never retries a creation (models/anthropic_backend.py), so a
   lost answer leaves at most one batch of ours behind.
2. Poll: an unfinished batch is asked about at most every `[batch] poll_interval_seconds`; once it has ended, every
   result is stored with its cost at the batch price, and requests without a result are errored. The poll interval
   is far below the provider's 29-day retention of results. Before anything is stored, every result's request id
   must be one of the submission's: an adopted batch that carries other ids belongs to somebody using the same API
   key. It is dropped (`not_ours`), its requests are counted at their estimate as possibly paid (our own batch may
   exist and run unseen) and sent again, and `status` says so.
3. Submit: pending requests are gathered for `[batch] gather_seconds` (or until no job is due) and submitted as one
   batch within the provider's size limits, after the intent is recorded, and only as many as fit under the spend
   limits at their estimated maximum cost.
4. A batch of a model that is no longer configured cannot be collected: UNCOLLECTABLE_AFTER after it was sent, its
   requests are counted at their estimate as possibly paid and given up.
5. Requests never sent whose model no longer uses the batch route are discarded (nothing was sent for them), and
   jobs whose requests all have results, or were discarded, go back to the queue and make the missing calls
   directly. So no job stays parked once no model uses the batch route.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from paperwatch.app.context import AppContext
from paperwatch.core.clock import utc_now
from paperwatch.core.errors import ModelCredentialsRejected, ModelRequestRejected, PaperwatchError
from paperwatch.core.plurals import choose_by_count, count_noun
from paperwatch.models.batch_interface import (
    BATCH_BYTES_SAFETY_MARGIN,
    BATCH_PROCESSING_ENDED,
    MAXIMUM_BATCH_BYTES,
    MAXIMUM_REQUESTS_PER_BATCH,
    BatchCapableBackend,
    ProviderBatch,
    batch_interface_of,
)
from paperwatch.models.registry import RegisteredModel
from paperwatch.models.spend_limits import HOSTED_SPEND_LOCK, hosted_spend_room_usd
from paperwatch.storage.activity_log import COMPONENT_WORKER, recorded_activity
from paperwatch.storage.batch_requests import (
    BatchRequestStatus,
    BatchResultToStore,
    BatchSubmissionStatus,
    StoredBatchSubmission,
    abandon_submission,
    discard_pending_requests_of_jobs_not_waiting,
    discard_pending_requests_off_the_batch_route,
    fail_submission,
    has_unfinished_batch_requests,
    known_provider_batch_ids,
    list_submissions,
    list_unfinished_submissions,
    load_submission_request_bodies,
    oldest_pending_request_created_at,
    record_submission_created,
    record_submission_intent,
    record_submission_polled,
    release_jobs_with_answered_batch_requests,
    resend_requests_counted_as_possibly_paid,
    select_pending_requests,
    store_submission_results,
    submission_request_ids,
)
from paperwatch.storage.database import write_transaction

LOGGER = logging.getLogger(__name__)
BATCH_STEPS_LOCK = threading.Lock()
# Longer than a batch submission request may take (models/anthropic_backend.BATCH_REQUEST_TIMEOUT_SECONDS, with the
# SDK's retries), so a submission in progress is never mistaken for an interrupted one.
RECONCILE_AFTER = timedelta(minutes=10)
LIST_SLACK = timedelta(minutes=5)  # clocks of this machine and the provider may differ a little
MISSING_RESULT_REASON = "the ended batch returned no result for this request"
# How long a batch of a model that is no longer configured is waited for (the model may be configured again) before
# it is given up: past the provider's 24-hour processing limit, well within its 29-day retention of results.
UNCOLLECTABLE_AFTER = timedelta(days=2)


@dataclass
class BatchStepReport:
    submitted_requests: int = 0
    submitted_batches: int = 0
    ended_batches: int = 0
    stored_results: int = 0
    released_jobs: int = 0
    requests_held_by_spend_limit: int = 0
    problems: list[str] = field(default_factory=list)

    @property
    def did_something(self) -> bool:
        return bool(self.submitted_batches or self.ended_batches or self.released_jobs or self.problems)

    def describe(self) -> str:
        parts = [
            f"submitted {count_noun(self.submitted_requests, 'request')} in {count_noun(self.submitted_batches, 'batch')}",
            f"{count_noun(self.ended_batches, 'batch')} ended with {count_noun(self.stored_results, 'result')}",
            f"{count_noun(self.released_jobs, 'parked job')} ready",
        ]
        if self.requests_held_by_spend_limit:
            parts.append(
                f"{count_noun(self.requests_held_by_spend_limit, 'request')} {choose_by_count(self.requests_held_by_spend_limit, 'waits', 'wait')} for spend room"
            )
        return "batches: " + "; ".join(parts + self.problems)


def batch_models(app: AppContext) -> list[tuple[RegisteredModel, BatchCapableBackend]]:
    """Every configured model with `batch = true` and a batch interface, once each."""
    return [
        (model, batch_interface) for model, batch_interface in _models_with_batch_interface(app) if model.settings.batch
    ]


def _models_with_batch_interface(app: AppContext) -> list[tuple[RegisteredModel, BatchCapableBackend]]:
    """Every configured model whose backend has a batch interface, whatever its `batch` setting, once each."""
    found: dict[str, tuple[RegisteredModel, BatchCapableBackend]] = {}
    for model in app.model_registry.models:
        batch_interface = batch_interface_of(model.backend)
        if batch_interface is not None:
            found.setdefault(model.name, (model, batch_interface))
    return list(found.values())


def run_batch_steps(
    app: AppContext, *, queue_is_idle: bool, now: Callable[[], datetime] | None = None
) -> BatchStepReport | None:
    """One round of the batch route's steps on `app.connection`; None when another thread is running them, or when
    no model uses the batch route and nothing waits for a batch. `now` is the clock (tests); `queue_is_idle` submits
    without gathering longer."""
    now = now or utc_now
    submitting_models = batch_models(app)
    if not submitting_models and not has_unfinished_batch_requests(app.connection):
        return None
    if not BATCH_STEPS_LOCK.acquire(blocking=False):
        return None
    try:
        report = BatchStepReport()
        submitting_model_names = {model.name for model, _batch_interface in submitting_models}
        with recorded_activity(app.connection, "batch_steps", component=COMPONENT_WORKER) as step_activity:
            for model, batch_interface in _models_with_batch_interface(app):
                try:
                    _reconcile_interrupted_submissions(app, model, batch_interface, now(), report)
                    _poll_open_batches(app, model, batch_interface, now(), report)
                    if model.name in submitting_model_names:
                        _submit_pending_requests(app, model, batch_interface, now(), queue_is_idle, report)
                except PaperwatchError as step_failure:  # e.g. the API is unreachable: try again next round
                    report.problems.append(f"model '{model.name}': {step_failure}")
                    LOGGER.warning("batch steps for model '%s': %s", model.name, step_failure)
            _give_up_batches_of_unconfigured_models(app, now(), report)
            discard_pending_requests_off_the_batch_route(app.connection, submitting_model_names)
            discard_pending_requests_of_jobs_not_waiting(app.connection)
            report.released_jobs = release_jobs_with_answered_batch_requests(app.connection)
            step_activity.add_detail(
                submitted_requests=report.submitted_requests,
                ended_batches=report.ended_batches,
                released_jobs=report.released_jobs,
            )
        return report
    finally:
        BATCH_STEPS_LOCK.release()


def _give_up_batches_of_unconfigured_models(app: AppContext, now: datetime, report: BatchStepReport) -> None:
    collectable_model_names = {model.name for model, _batch_interface in _models_with_batch_interface(app)}
    for submission in list_unfinished_submissions(app.connection):
        if submission.model_name in collectable_model_names or now - submission.intended_at < UNCOLLECTABLE_AFTER:
            continue
        note = (
            f"model '{submission.model_name}' is no longer configured with a batch interface, so this batch cannot be "
            "collected"
        )
        counted_usd = resend_requests_counted_as_possibly_paid(
            app.connection, submission.submission_id, status=BatchSubmissionStatus.ABANDONED, note=note
        )
        report.problems.append(f"{note}: requests counted as possibly paid (${counted_usd:.2f}); their jobs go on")


def _reconcile_interrupted_submissions(
    app: AppContext,
    model: RegisteredModel,
    batch_interface: BatchCapableBackend,
    now: datetime,
    report: BatchStepReport,
) -> None:
    interrupted = [
        submission
        for submission in list_submissions(app.connection, model.name, BatchSubmissionStatus.SUBMITTING)
        if submission.intended_at <= now - RECONCILE_AFTER
    ]
    if not interrupted:
        return
    known_ids = known_provider_batch_ids(app.connection)
    candidates = sorted(
        (
            provider_batch
            for provider_batch in batch_interface.list_batches_created_since(interrupted[0].intended_at - LIST_SLACK)
            if provider_batch.provider_batch_id not in known_ids
        ),
        key=lambda provider_batch: provider_batch.created_at,
    )
    for submission in interrupted:
        fitting = _fitting_batches(submission, candidates)
        if not fitting:
            abandon_submission(app.connection, submission.submission_id)
            LOGGER.info(
                "submission %s never reached the provider; its requests are pending again", submission.submission_id
            )
            continue
        if len(fitting) > 1:
            note = (
                f"{len(fitting)} unknown batches with {count_noun(submission.request_count, 'request')} {choose_by_count(submission.request_count, 'was', 'were')} created at the "
                "provider around the interrupted submission; which one is ours cannot be told"
            )
            counted_usd = resend_requests_counted_as_possibly_paid(
                app.connection, submission.submission_id, status=BatchSubmissionStatus.ABANDONED, note=note
            )
            report.problems.append(f"{note}: requests counted as possibly paid (${counted_usd:.2f}) and sent again")
            continue
        [adopted] = fitting
        candidates.remove(adopted)
        record_submission_created(
            app.connection, submission.submission_id, adopted.provider_batch_id, adopted.created_at, adopted.expires_at
        )
        report.problems.append(f"adopted batch {adopted.provider_batch_id} after an interrupted submission")


def _fitting_batches(submission: StoredBatchSubmission, candidates: list[ProviderBatch]) -> list[ProviderBatch]:
    earliest = submission.intended_at - LIST_SLACK
    latest = submission.intended_at + RECONCILE_AFTER
    return [
        provider_batch
        for provider_batch in candidates
        if provider_batch.request_total == submission.request_count and earliest <= provider_batch.created_at <= latest
    ]


def _poll_open_batches(
    app: AppContext,
    model: RegisteredModel,
    batch_interface: BatchCapableBackend,
    now: datetime,
    report: BatchStepReport,
) -> None:
    poll_interval = timedelta(seconds=app.config.batch.poll_interval_seconds)
    for submission in list_submissions(app.connection, model.name, BatchSubmissionStatus.IN_PROGRESS):
        last_asked = submission.last_polled_at or submission.provider_created_at or submission.intended_at
        if submission.provider_batch_id is None or now - last_asked < poll_interval:
            continue
        try:
            provider_batch = batch_interface.retrieve_batch(submission.provider_batch_id)
        except ModelRequestRejected as gone:  # e.g. 404: the provider no longer has the batch
            store_submission_results(
                app.connection, submission.submission_id, [], missing_reason=f"the batch is gone: {gone}"
            )
            report.ended_batches += 1
            continue
        record_submission_polled(app.connection, submission.submission_id, now)
        if provider_batch.processing_status != BATCH_PROCESSING_ENDED:
            continue
        missing_reason = MISSING_RESULT_REASON
        try:
            results = [
                BatchResultToStore(
                    request_id=result.request_id,
                    status=BatchRequestStatus(result.status),
                    result_json=result.result_json,
                    error_message=result.error_message,
                    cost_usd=result.cost_usd,
                )
                for result in batch_interface.fetch_batch_results(submission.provider_batch_id)
            ]
        except ModelRequestRejected as gone:  # e.g. the results are past the provider's retention
            results, missing_reason = [], f"the batch results are gone: {gone}"
        foreign_ids = {result.request_id for result in results} - submission_request_ids(
            app.connection, submission.submission_id
        )
        if foreign_ids:
            _drop_batch_that_is_not_ours(app, submission, len(foreign_ids), report)
            continue
        report.stored_results += store_submission_results(
            app.connection, submission.submission_id, results, missing_reason=missing_reason
        )
        report.ended_batches += 1


def _drop_batch_that_is_not_ours(
    app: AppContext, submission: StoredBatchSubmission, foreign_count: int, report: BatchStepReport
) -> None:
    note = (
        f"batch {submission.provider_batch_id} was adopted after an interrupted submission, but {foreign_count} of "
        "its results carry request ids of somebody else using the same API key"
    )
    counted_usd = resend_requests_counted_as_possibly_paid(
        app.connection, submission.submission_id, status=BatchSubmissionStatus.NOT_OURS, note=note
    )
    report.problems.append(
        f"{note}: nothing stored; requests counted as possibly paid (${counted_usd:.2f}) and sent again"
    )
    LOGGER.warning("%s; its requests are sent again", note)


def _submit_pending_requests(
    app: AppContext,
    model: RegisteredModel,
    batch_interface: BatchCapableBackend,
    now: datetime,
    queue_is_idle: bool,
    report: BatchStepReport,
) -> None:
    oldest_pending = oldest_pending_request_created_at(app.connection, model.name)
    if oldest_pending is None:
        return
    if not queue_is_idle and now - oldest_pending < timedelta(seconds=app.config.batch.gather_seconds):
        return  # more requests may follow: jobs are still running
    pending = select_pending_requests(
        app.connection,
        model.name,
        max_requests=MAXIMUM_REQUESTS_PER_BATCH,
        max_total_characters=int(MAXIMUM_BATCH_BYTES * BATCH_BYTES_SAFETY_MARGIN) // 4,  # up to 4 bytes a character
    )
    settings = app.model_call_settings
    # The room is read and the intent recorded in one write transaction, so no other thread or process commits the
    # same room (models/spend_limits.py).
    with HOSTED_SPEND_LOCK, write_transaction(app.connection):
        room_usd = hosted_spend_room_usd(app.connection, settings.spend, settings.report_timezone, now)
        affordable = []
        for request in pending:
            if request.estimated_max_cost_usd > room_usd:
                break
            room_usd -= request.estimated_max_cost_usd
            affordable.append(request)
        report.requests_held_by_spend_limit += len(pending) - len(affordable)
        if not affordable:
            return
        submission_id = record_submission_intent(
            app.connection, model.name, [request.request_id for request in affordable]
        )
    request_bodies = [
        (request_id, _parsed_body(request_json))
        for request_id, request_json in load_submission_request_bodies(app.connection, submission_id)
    ]
    if not request_bodies:
        abandon_submission(app.connection, submission_id)
        return
    try:
        provider_batch = batch_interface.submit_batch(request_bodies)
    except (ModelRequestRejected, ModelCredentialsRejected) as refused:  # the provider created nothing
        fail_submission(app.connection, submission_id, f"the provider refused the batch: {refused}")
        report.problems.append(
            f"the provider refused a batch of {count_noun(len(request_bodies), 'request')}: {refused}"
        )
        return
    # Any other failure (timeout, connection, 5xx) may or may not have created the batch: the intent stays
    # `submitting` and is reconciled against the provider's list RECONCILE_AFTER from now.
    record_submission_created(
        app.connection,
        submission_id,
        provider_batch.provider_batch_id,
        provider_batch.created_at,
        provider_batch.expires_at,
    )
    report.submitted_batches += 1
    report.submitted_requests += len(request_bodies)


def _parsed_body(request_json: str) -> dict[str, Any]:
    parsed = json.loads(request_json)
    if not isinstance(parsed, dict):
        raise ModelRequestRejected("a stored batch request body is not a JSON object")
    return parsed


def run_batch_steps_between_jobs(app: AppContext, *, queue_is_idle: bool) -> None:
    """The worker loop's call: a failure of the steps is logged and never stops the worker."""
    try:
        report = run_batch_steps(app, queue_is_idle=queue_is_idle)
    except Exception:
        LOGGER.exception("the batch steps failed; they run again after the next job or idle wait")
        return
    if report is not None and report.did_something:
        LOGGER.info("%s", report.describe())
