"""Role calls that wait for a hosted model's batch interface, and the batches they travel in.

Life of a request (batch_requests.status):
    pending    written by the role call that parked its job (roles/batch_route.py); nothing was sent yet
    submitted  part of a batch submission (model_batches); its provider id may not be known yet
    succeeded | errored | canceled | expired
               the provider's result, stored by the poller with its cost at the batch price
A stored result is used by the job's handler when it runs again; `consumed_at` marks the first use, whose model_calls
row then carries the cost. Until then the result's cost counts in the spend on its own (model_calls.sum_hosted_cost_usd).

Life of a submission (model_batches.status): `submitting` is written BEFORE the provider is asked (the intent), then
`in_progress` with the provider's batch id, then `ended` once the results are stored. A submission still `submitting`
after a crash is reconciled against the provider's list of batches (app/worker/batch_steps.py): adopted when exactly
one unknown batch fits, `abandoned` (its requests pending again) when none does. When more than one fits, or an
adopted batch's results carry request ids that are not the submission's (`not_ours`), the requests are counted at
their estimate as possibly paid (hosted_call_reservations, `possibly_paid_usd`) and are pending again.

A job parked for a batch (jobs.status = 'waiting_for_batch') holds no lease and is not due. It goes back to the queue
when none of its requests is pending or submitted any more.
"""

from __future__ import annotations

import dataclasses
import hashlib
import sqlite3
import uuid
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from paperwatch.core.clock import format_utc_timestamp, parse_utc_timestamp, utc_now_timestamp
from paperwatch.storage.database import write_transaction, write_transaction_unless_open
from paperwatch.storage.hosted_call_reservations import ReservationState, insert_hosted_call_reservation
from paperwatch.storage.model_calls import ModelCallRecord, record_model_call

BATCH_REQUEST_ID_PREFIX = "pw_"


class BatchRequestStatus(StrEnum):
    PENDING = "pending"
    SUBMITTED = "submitted"
    SUCCEEDED = "succeeded"
    ERRORED = "errored"
    CANCELED = "canceled"
    EXPIRED = "expired"

    @property
    def has_result(self) -> bool:
        return self not in (BatchRequestStatus.PENDING, BatchRequestStatus.SUBMITTED)


class BatchSubmissionStatus(StrEnum):
    SUBMITTING = "submitting"
    IN_PROGRESS = "in_progress"
    ENDED = "ended"
    ABANDONED = "abandoned"
    NOT_OURS = "not_ours"


@dataclass(frozen=True)
class StoredBatchRequest:
    request_id: str
    job_id: str
    request_sha256: str
    sequence_number: int
    model_name: str
    role_name: str
    status: BatchRequestStatus
    result_json: str | None
    error_message: str | None
    cost_usd: float | None
    result_at: str | None
    consumed: bool


@dataclass(frozen=True)
class PendingBatchRequest:
    request_id: str
    request_json: str
    estimated_max_cost_usd: float


@dataclass(frozen=True)
class StoredBatchSubmission:
    submission_id: str
    model_name: str
    status: BatchSubmissionStatus
    provider_batch_id: str | None
    request_count: int
    intended_at: datetime
    provider_created_at: datetime | None
    last_polled_at: datetime | None


@dataclass(frozen=True)
class BatchResultToStore:
    request_id: str
    status: BatchRequestStatus
    result_json: str | None
    error_message: str | None
    cost_usd: float | None


def request_body_sha256(request_json: str) -> str:
    return hashlib.sha256(request_json.encode("utf-8")).hexdigest()


def build_batch_request_id(job_id: str, model_name: str, request_sha256: str, sequence_number: int) -> str:
    """Stable for one job, model, exact request body (which names the stage, the role and a repair) and sequence
    number, so a job that runs again finds its own request. Fits the batch interface's custom_id rule
    (1-64 letters, digits, '-' and '_')."""
    digest = hashlib.sha256(f"{job_id}\n{model_name}\n{request_sha256}\n{sequence_number}".encode()).hexdigest()
    return f"{BATCH_REQUEST_ID_PREFIX}{digest[:48]}"


def _stored_request(row: sqlite3.Row) -> StoredBatchRequest:
    return StoredBatchRequest(
        request_id=row["request_id"],
        job_id=row["job_id"],
        request_sha256=row["request_sha256"],
        sequence_number=row["sequence_number"],
        model_name=row["model_name"],
        role_name=row["role_name"],
        status=BatchRequestStatus(row["status"]),
        result_json=row["result_json"],
        error_message=row["error_message"],
        cost_usd=row["cost_usd"],
        result_at=row["result_at"],
        consumed=row["consumed_at"] is not None,
    )


def find_latest_batch_request(
    connection: sqlite3.Connection, job_id: str, request_sha256: str
) -> StoredBatchRequest | None:
    """The newest request of this job with this exact body, or None."""
    row = connection.execute(
        """SELECT * FROM batch_requests WHERE job_id = ? AND request_sha256 = ?
           ORDER BY sequence_number DESC LIMIT 1""",
        (job_id, request_sha256),
    ).fetchone()
    return None if row is None else _stored_request(row)


def first_batch_request_created_at(connection: sqlite3.Connection, job_id: str) -> str | None:
    """When this job recorded its first batch request (a stored UTC timestamp), or None if it never has."""
    row = connection.execute("SELECT MIN(created_at) FROM batch_requests WHERE job_id = ?", (job_id,)).fetchone()
    return None if row is None or row[0] is None else str(row[0])


def load_batch_request(connection: sqlite3.Connection, request_id: str) -> StoredBatchRequest | None:
    row = connection.execute("SELECT * FROM batch_requests WHERE request_id = ?", (request_id,)).fetchone()
    return None if row is None else _stored_request(row)


def add_pending_batch_request(
    connection: sqlite3.Connection,
    *,
    job_id: str,
    model_name: str,
    role_name: str,
    request_json: str,
    sequence_number: int,
    estimated_max_cost_usd: float,
) -> str:
    """Record a request that waits for a batch and return its id. Idempotent: two threads or two runs of the same
    job that record the same request keep one row."""
    request_sha256 = request_body_sha256(request_json)
    request_id = build_batch_request_id(job_id, model_name, request_sha256, sequence_number)
    connection.execute(
        """INSERT INTO batch_requests (request_id, job_id, request_sha256, sequence_number, model_name, role_name,
               request_json, estimated_max_cost_usd, status, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?) ON CONFLICT DO NOTHING""",
        (
            request_id,
            job_id,
            request_sha256,
            sequence_number,
            model_name,
            role_name,
            request_json,
            estimated_max_cost_usd,
            utc_now_timestamp(),
        ),
    )
    return request_id


def record_batch_result_use(connection: sqlite3.Connection, request_id: str, model_call: ModelCallRecord) -> bool:
    """Log a role call that used the stored result of `request_id`. The first use carries the result's cost and marks
    it consumed; a later use (the job ran again) is logged at no cost, so every result is counted once. The caller
    logs the use as started when the result was stored, so the cost stays in the day the spend first counted it.
    Returns True for the first use."""
    with write_transaction(connection):
        marked = connection.execute(
            "UPDATE batch_requests SET consumed_at = ? WHERE request_id = ? AND consumed_at IS NULL",
            (utc_now_timestamp(), request_id),
        ).rowcount
        first_use = marked == 1
        if not first_use:
            model_call = dataclasses.replace(model_call, cost_usd=0.0)
        record_model_call(connection, dataclasses.replace(model_call, batch_request_id=request_id))
    return first_use


def release_jobs_with_answered_batch_requests(connection: sqlite3.Connection) -> int:
    """Put every parked job whose batch requests all have results back in the queue, due now. Returns how many."""
    now_timestamp = utc_now_timestamp()
    return connection.execute(
        """UPDATE jobs SET status = 'queued', due_at = ?, updated_at = ?
           WHERE status = 'waiting_for_batch'
             AND NOT EXISTS (SELECT 1 FROM batch_requests
                             WHERE batch_requests.job_id = jobs.job_id AND status IN ('pending', 'submitted'))""",
        (now_timestamp, now_timestamp),
    ).rowcount


def discard_pending_requests_of_jobs_not_waiting(connection: sqlite3.Connection) -> int:
    """Delete requests that were never submitted and whose job no longer waits (it finished, failed, or runs again
    and will record what it still needs). Nothing was sent for them, so nothing is lost or billed."""
    return connection.execute(
        """DELETE FROM batch_requests WHERE status = 'pending'
             AND NOT EXISTS (SELECT 1 FROM jobs WHERE jobs.job_id = batch_requests.job_id
                                                AND jobs.status IN ('waiting_for_batch', 'running'))"""
    ).rowcount


def discard_pending_requests_off_the_batch_route(
    connection: sqlite3.Connection, batch_route_model_names: Collection[str]
) -> int:
    """Delete requests that were never submitted and whose model no longer uses the batch route (its `batch` setting
    was turned off, or the model was renamed or removed). Nothing was sent for them; their jobs go back to the queue
    and make those calls directly. Returns how many were deleted."""
    model_names = sorted(batch_route_model_names)
    placeholders = ", ".join("?" for _ in model_names)
    return connection.execute(
        f"DELETE FROM batch_requests WHERE status = 'pending' AND model_name NOT IN ({placeholders})",  # noqa: S608  # only ? placeholders
        model_names,
    ).rowcount


def has_unfinished_batch_requests(connection: sqlite3.Connection) -> bool:
    """True while any request is pending or submitted, or any job is parked for a batch."""
    return bool(
        connection.execute(
            """SELECT EXISTS (SELECT 1 FROM batch_requests WHERE status IN ('pending', 'submitted'))
                      OR EXISTS (SELECT 1 FROM jobs WHERE status = 'waiting_for_batch')"""
        ).fetchone()[0]
    )


def select_pending_requests(
    connection: sqlite3.Connection, model_name: str, *, max_requests: int, max_total_characters: int
) -> list[PendingBatchRequest]:
    """The oldest pending requests of parked jobs on `model_name`, as many as fit the limits, oldest first."""
    selected: list[PendingBatchRequest] = []
    total_characters = 0
    for row in connection.execute(
        """SELECT request_id, request_json, estimated_max_cost_usd FROM batch_requests
           WHERE status = 'pending' AND model_name = ?
             AND EXISTS (SELECT 1 FROM jobs WHERE jobs.job_id = batch_requests.job_id
                                              AND jobs.status = 'waiting_for_batch')
           ORDER BY created_at, request_id""",
        (model_name,),
    ):
        if len(selected) >= max_requests or total_characters + len(row["request_json"]) > max_total_characters:
            break
        selected.append(PendingBatchRequest(row["request_id"], row["request_json"], row["estimated_max_cost_usd"]))
        total_characters += len(row["request_json"])
    return selected


def sum_estimated_cost_of_unanswered_requests(connection: sqlite3.Connection) -> float:
    """The estimated cost of every submitted request without a result yet: spend that may still arrive."""
    total_row = connection.execute(
        "SELECT COALESCE(SUM(estimated_max_cost_usd), 0.0) AS total FROM batch_requests WHERE status = 'submitted'"
    ).fetchone()
    return float(total_row["total"])


def record_submission_intent(connection: sqlite3.Connection, model_name: str, request_ids: Sequence[str]) -> str:
    """Before the provider is asked: a `submitting` submission that owns `request_ids` (marked submitted). Returns the
    submission id. Requests that are no longer pending are left out of it. Joins the caller's transaction if one is
    open (the spend room check, app/worker/batch_steps.py)."""
    submission_id = f"sub_{uuid.uuid4().hex}"
    now_timestamp = utc_now_timestamp()
    with write_transaction_unless_open(connection):
        connection.execute(
            """INSERT INTO model_batches (submission_id, model_name, status, request_count, intended_at)
               VALUES (?, ?, 'submitting', 0, ?)""",
            (submission_id, model_name, now_timestamp),
        )
        claimed_count = 0
        for request_id in request_ids:
            claimed_count += connection.execute(
                """UPDATE batch_requests SET status = 'submitted', submission_id = ?, submitted_at = ?
                   WHERE request_id = ? AND status = 'pending'""",
                (submission_id, now_timestamp, request_id),
            ).rowcount
        connection.execute(
            "UPDATE model_batches SET request_count = ? WHERE submission_id = ?", (claimed_count, submission_id)
        )
    return submission_id


def load_submission_request_bodies(connection: sqlite3.Connection, submission_id: str) -> list[tuple[str, str]]:
    """(request id, request body) of every request of the submission."""
    return [
        (row["request_id"], row["request_json"])
        for row in connection.execute(
            "SELECT request_id, request_json FROM batch_requests WHERE submission_id = ? ORDER BY request_id",
            (submission_id,),
        )
    ]


def record_submission_created(
    connection: sqlite3.Connection,
    submission_id: str,
    provider_batch_id: str,
    provider_created_at: datetime,
    provider_expires_at: datetime,
) -> None:
    connection.execute(
        """UPDATE model_batches SET status = 'in_progress', provider_batch_id = ?, provider_created_at = ?,
               provider_expires_at = ?
           WHERE submission_id = ? AND status = 'submitting'""",
        (
            provider_batch_id,
            format_utc_timestamp(provider_created_at),
            format_utc_timestamp(provider_expires_at),
            submission_id,
        ),
    )


def abandon_submission(connection: sqlite3.Connection, submission_id: str) -> None:
    """The provider never created this batch: its requests are pending again (they are submitted anew)."""
    with write_transaction(connection):
        connection.execute(
            """UPDATE batch_requests SET status = 'pending', submission_id = NULL, submitted_at = NULL
               WHERE submission_id = ? AND status = 'submitted'""",
            (submission_id,),
        )
        connection.execute(
            "UPDATE model_batches SET status = 'abandoned' WHERE submission_id = ? AND status = 'submitting'",
            (submission_id,),
        )


def resend_requests_counted_as_possibly_paid(
    connection: sqlite3.Connection, submission_id: str, *, status: BatchSubmissionStatus, note: str
) -> float:
    """The provider may have run this submission's requests in a batch paperwatch cannot identify: count each at its
    estimate as a reservation with an unknown outcome, make it pending again (it is submitted anew), and end the
    submission with `status` and `note`. One transaction. Returns the amount counted."""
    now_timestamp = utc_now_timestamp()
    counted_usd = 0.0
    with write_transaction(connection):
        for row in connection.execute(
            """SELECT request_id, job_id, model_name, role_name, estimated_max_cost_usd FROM batch_requests
               WHERE submission_id = ? AND status = 'submitted'""",
            (submission_id,),
        ).fetchall():
            insert_hosted_call_reservation(
                connection,
                model_name=row["model_name"],
                role_name=row["role_name"],
                job_id=row["job_id"],
                reserved_usd=row["estimated_max_cost_usd"],
                process_token=None,
                state=ReservationState.UNKNOWN,
                note=f"batch request {row['request_id']} may have run in a batch that cannot be identified",
            )
            counted_usd += float(row["estimated_max_cost_usd"])
        connection.execute(
            """UPDATE batch_requests SET status = 'pending', submission_id = NULL, submitted_at = NULL
               WHERE submission_id = ? AND status = 'submitted'""",
            (submission_id,),
        )
        connection.execute(
            """UPDATE model_batches SET status = ?, note = ?, possibly_paid_usd = ?, ended_at = ?
               WHERE submission_id = ?""",
            (str(status), note, counted_usd, now_timestamp, submission_id),
        )
    return counted_usd


def submission_request_ids(connection: sqlite3.Connection, submission_id: str) -> set[str]:
    return {
        row[0]
        for row in connection.execute("SELECT request_id FROM batch_requests WHERE submission_id = ?", (submission_id,))
    }


@dataclass(frozen=True)
class PossiblyPaidSubmission:
    """A submission whose requests were sent again although the provider may have billed them once already."""

    submission_id: str
    model_name: str
    status: BatchSubmissionStatus
    provider_batch_id: str | None
    possibly_paid_usd: float
    ended_at: datetime
    note: str | None


def list_possibly_paid_submissions(connection: sqlite3.Connection, since: datetime) -> list[PossiblyPaidSubmission]:
    return [
        PossiblyPaidSubmission(
            submission_id=row["submission_id"],
            model_name=row["model_name"],
            status=BatchSubmissionStatus(row["status"]),
            provider_batch_id=row["provider_batch_id"],
            possibly_paid_usd=float(row["possibly_paid_usd"]),
            ended_at=parse_utc_timestamp(row["ended_at"]),
            note=row["note"],
        )
        for row in connection.execute(
            """SELECT * FROM model_batches WHERE possibly_paid_usd IS NOT NULL AND ended_at >= ?
               ORDER BY ended_at, submission_id""",
            (format_utc_timestamp(since),),
        )
    ]


def fail_submission(connection: sqlite3.Connection, submission_id: str, reason: str) -> None:
    """The provider refused to create this batch (it never existed): its requests get `reason` as an errored result,
    so their jobs retry under the usual rules instead of resubmitting the same refused batch."""
    now_timestamp = utc_now_timestamp()
    with write_transaction(connection):
        connection.execute(
            """UPDATE batch_requests SET status = 'errored', error_message = ?, result_at = ?
               WHERE submission_id = ? AND status = 'submitted'""",
            (reason, now_timestamp, submission_id),
        )
        connection.execute(
            "UPDATE model_batches SET status = 'abandoned', ended_at = ? WHERE submission_id = ?",
            (now_timestamp, submission_id),
        )


def oldest_pending_request_created_at(connection: sqlite3.Connection, model_name: str) -> datetime | None:
    row = connection.execute(
        "SELECT MIN(created_at) FROM batch_requests WHERE status = 'pending' AND model_name = ?", (model_name,)
    ).fetchone()
    return parse_utc_timestamp(row[0]) if row and row[0] else None


def list_submissions(
    connection: sqlite3.Connection, model_name: str, status: BatchSubmissionStatus
) -> list[StoredBatchSubmission]:
    return [
        _stored_submission(row)
        for row in connection.execute(
            "SELECT * FROM model_batches WHERE model_name = ? AND status = ? ORDER BY intended_at",
            (model_name, str(status)),
        )
    ]


def list_unfinished_submissions(connection: sqlite3.Connection) -> list[StoredBatchSubmission]:
    """Every submission still `submitting` or `in_progress`, of any model, oldest first."""
    return [
        _stored_submission(row)
        for row in connection.execute(
            "SELECT * FROM model_batches WHERE status IN ('submitting', 'in_progress') ORDER BY intended_at"
        )
    ]


def _stored_submission(row: sqlite3.Row) -> StoredBatchSubmission:
    return StoredBatchSubmission(
        submission_id=row["submission_id"],
        model_name=row["model_name"],
        status=BatchSubmissionStatus(row["status"]),
        provider_batch_id=row["provider_batch_id"],
        request_count=row["request_count"],
        intended_at=parse_utc_timestamp(row["intended_at"]),
        provider_created_at=(parse_utc_timestamp(row["provider_created_at"]) if row["provider_created_at"] else None),
        last_polled_at=parse_utc_timestamp(row["last_polled_at"]) if row["last_polled_at"] else None,
    )


def known_provider_batch_ids(connection: sqlite3.Connection) -> set[str]:
    return {
        row[0]
        for row in connection.execute("SELECT provider_batch_id FROM model_batches WHERE provider_batch_id IS NOT NULL")
    }


def record_submission_polled(connection: sqlite3.Connection, submission_id: str, moment: datetime) -> None:
    connection.execute(
        "UPDATE model_batches SET last_polled_at = ? WHERE submission_id = ?",
        (format_utc_timestamp(moment), submission_id),
    )


def store_submission_results(
    connection: sqlite3.Connection, submission_id: str, results: Iterable[BatchResultToStore], *, missing_reason: str
) -> int:
    """Store the results of an ended batch and end the submission, in one transaction. Requests of the submission
    without a result are `errored` with `missing_reason`. A billed result for a request that already has one (the
    same request answered by two batches) is logged as a model call of its own, so what the provider billed is
    counted. Returns how many results were stored."""
    now_timestamp = utc_now_timestamp()
    stored_count = 0
    with write_transaction(connection):
        for result in results:
            updated = connection.execute(
                """UPDATE batch_requests SET status = ?, result_json = ?, error_message = ?, cost_usd = ?,
                       result_at = ?
                   WHERE request_id = ? AND status = 'submitted'""",
                (
                    str(result.status),
                    result.result_json,
                    result.error_message,
                    result.cost_usd,
                    now_timestamp,
                    result.request_id,
                ),
            ).rowcount
            stored_count += updated
            if not updated and result.cost_usd:
                _log_duplicate_result_cost(connection, result, now_timestamp)
        connection.execute(
            """UPDATE batch_requests SET status = 'errored', error_message = ?, result_at = ?
               WHERE submission_id = ? AND status = 'submitted'""",
            (missing_reason, now_timestamp, submission_id),
        )
        connection.execute(
            "UPDATE model_batches SET status = 'ended', ended_at = ? WHERE submission_id = ?",
            (now_timestamp, submission_id),
        )
    return stored_count


def _log_duplicate_result_cost(connection: sqlite3.Connection, result: BatchResultToStore, now_timestamp: str) -> None:
    request_row = connection.execute(
        "SELECT job_id, model_name, role_name FROM batch_requests WHERE request_id = ?", (result.request_id,)
    ).fetchone()
    if request_row is None:  # not one of ours: nothing to attribute it to
        return
    record_model_call(
        connection,
        ModelCallRecord(
            role_name=request_row["role_name"],
            prompt_version="batch-duplicate",
            job_id=request_row["job_id"],
            model_name=request_row["model_name"],
            backend=None,
            hosted=True,
            model_identity=None,
            backend_build=None,
            started_at=now_timestamp,
            duration_seconds=0.0,
            outcome="batch_duplicate",
            input_tokens=None,
            output_tokens=None,
            cache_read_tokens=None,
            cache_write_tokens=None,
            cost_usd=result.cost_usd,
            refusal_category=None,
            error_message="a second batch answered this request; its result is not used",
            prompt_seconds=None,
            generation_seconds=None,
            draft_tokens=None,
            draft_tokens_accepted=None,
            answer_text=None,
            batch_request_id=result.request_id,
        ),
    )


@dataclass(frozen=True)
class OpenBatchSummary:
    model_name: str
    provider_batch_id: str | None  # None while the submission is not confirmed
    status: BatchSubmissionStatus
    request_count: int
    submitted_at: datetime


@dataclass(frozen=True)
class BatchWorkSummary:
    """What `status` and the dashboard show about the batch route."""

    parked_job_count: int
    oldest_parked_since: datetime | None
    pending_request_count: int  # recorded, not yet submitted
    open_batches: tuple[OpenBatchSummary, ...]


def summarize_batch_work(connection: sqlite3.Connection) -> BatchWorkSummary:
    parked_row = connection.execute(
        "SELECT COUNT(*) AS parked, MIN(updated_at) AS oldest FROM jobs WHERE status = 'waiting_for_batch'"
    ).fetchone()
    pending_count = connection.execute("SELECT COUNT(*) FROM batch_requests WHERE status = 'pending'").fetchone()[0]
    open_batches = tuple(
        OpenBatchSummary(
            model_name=row["model_name"],
            provider_batch_id=row["provider_batch_id"],
            status=BatchSubmissionStatus(row["status"]),
            request_count=row["request_count"],
            submitted_at=parse_utc_timestamp(row["intended_at"]),
        )
        for row in connection.execute(
            """SELECT * FROM model_batches WHERE status IN ('submitting', 'in_progress')
               ORDER BY intended_at, submission_id"""
        )
    )
    return BatchWorkSummary(
        parked_job_count=parked_row["parked"],
        oldest_parked_since=parse_utc_timestamp(parked_row["oldest"]) if parked_row["oldest"] else None,
        pending_request_count=int(pending_count),
        open_batches=open_batches,
    )
