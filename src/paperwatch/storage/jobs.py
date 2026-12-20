"""The job queue: unique logical jobs, short-transaction claims with leases, and lease-checked completion.

Job life cycle: queued -> running -> done, with delayed retries (back to queued) and a terminal `failed` state.
A job whose model calls wait for a hosted model's batch is parked (running -> waiting_for_batch, no lease, no attempt
used) and goes back to queued once every request has a result (paperwatch.storage.batch_requests).
  * Claim: one short BEGIN IMMEDIATE transaction picks the next due job and stamps a fresh lease token.
  * Expired leases (a crashed worker) are reclaimable by the same claim query while the job has attempts left; a job
    whose worker stopped during every attempt is failed instead of run again.
  * Finish: the result writes and `status = done` commit in ONE transaction, and only if the lease token still
    matches, so a stale worker can never overwrite a newer result.
  * Leases are short; a worker renews its lease while a long call runs (paperwatch.app.worker.lease_keeper), so a crashed
    worker's job is reclaimable within one lease period instead of after the slowest possible call.
  * A service outage releases the job without charging an attempt; a paper-specific failure charges one.
Claim order (paperwatch.storage.dispatch_order): the effective priority class first (a new release whose fresh
window has ended counts as class 2, and so does a comparison that has waited COMPARISON_AGING_HOURS), then the two
within-class order values (higher first), then queue age. Each claim is one bounded job, so a higher-priority arrival
runs right after the current job.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Callable, Collection
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from paperwatch.core.clock import format_utc_timestamp, parse_utc_timestamp, utc_now, utc_now_timestamp
from paperwatch.core.errors import DatabaseError, PaperwatchError
from paperwatch.core.identifiers import JOB_ID_PREFIX, new_internal_id
from paperwatch.core.plurals import count_noun
from paperwatch.security.terminal_text import render_on_one_line
from paperwatch.storage.database import write_transaction
from paperwatch.storage.dispatch_order import COMPARISON_AGING_HOURS, JobDispatchOrder, JobPriorityClass

REVIEW_PAPER_JOB_KIND = "review_paper"  # classes 0-3: a reading of one paper
COMPARE_REVIEWS_JOB_KIND = "compare_reviews"  # class 4: a comparison of two completed reviews

# The class a job is claimed under right now (:now is a stored UTC timestamp): a new release past its fresh window
# drops to older literature, and a comparison that has waited COMPARISON_AGING_HOURS rises to it (comparisons would never
# run while the reading queue is never empty).
EFFECTIVE_PRIORITY_CLASS_SQL = f"""CASE WHEN priority = {int(JobPriorityClass.NEW_RELEASE)}
                   AND new_release_fresh_until IS NOT NULL AND new_release_fresh_until <= :now
              THEN {int(JobPriorityClass.HISTORICAL_SEARCH)}
              WHEN priority = {int(JobPriorityClass.COMPARISON)}
                   AND created_at <= strftime('%Y-%m-%dT%H:%M:%SZ', :now, '-{COMPARISON_AGING_HOURS} hours')
              THEN {int(JobPriorityClass.HISTORICAL_SEARCH)} ELSE priority END"""

# A queued reading is held while every topic its paper was promoted for is paused or archived: the worker does not
# claim it, and resuming a topic releases it in its old place in the dispatch order (nothing about the job changes).
# A paper promoted without a topic (a direct promotion) and an operator's reread are never held this way.
READING_HELD_FOR_INACTIVE_TOPICS_SQL = f"""(jobs.kind = '{REVIEW_PAPER_JOB_KIND}'
         AND json_extract(jobs.input_json, '$.operator_reason') IS NULL
         AND EXISTS (SELECT 1 FROM paper_promotions AS promotion
                     WHERE promotion.paper_id = jobs.paper_id
                       AND COALESCE(promotion.topic_id, promotion.best_topic_id) IS NOT NULL
                       AND NOT EXISTS (SELECT 1 FROM topics AS promoting_topic
                                       WHERE promoting_topic.status = 'active'
                                         AND promoting_topic.topic_id IN (promotion.topic_id,
                                                                          promotion.best_topic_id))))"""  # noqa: S608  # module constants only

# Which jobs a worker may claim at :now. A queued job once it is due and not held for its topics. A running job whose
# lease expired (its worker crashed or was killed) while it still has attempts left; one that has used them all is
# failed instead (fail_jobs_whose_worker_stopped_on_every_attempt), so a job that kills its worker cannot loop.
CLAIMABLE_JOB_SQL = f"""((jobs.status = 'queued' AND jobs.due_at <= :now
                          AND NOT {READING_HELD_FOR_INACTIVE_TOPICS_SQL})
                         OR (jobs.status = 'running' AND jobs.lease_expires_at <= :now
                             AND jobs.attempts < jobs.max_attempts))"""


@dataclass(frozen=True)
class ClaimedJob:
    job_id: str
    job_key: str
    kind: str
    paper_id: str | None
    input_version: str
    input_payload: dict[str, Any]
    attempts_including_this_one: int
    max_attempts: int
    lease_token: str

    def required_paper_id(self) -> str:
        """The paper of a paper job (review_paper); a job row without one is corrupt."""
        if self.paper_id is None:
            raise DatabaseError(f"job {self.job_id} ({self.kind}) has no paper_id")
        return self.paper_id


class LeaseLostError(Exception):
    """Raised inside a finish transaction when another worker reclaimed the job; the transaction rolls back."""


def build_review_job_key(paper_id: str, review_input_key: str) -> str:
    return f"{REVIEW_PAPER_JOB_KIND}:{paper_id}:{review_input_key}"


def enqueue_job_if_absent(
    connection: sqlite3.Connection,
    *,
    job_key: str,
    kind: str,
    paper_id: str | None,
    input_version: str,
    input_payload: dict[str, Any],
    dispatch_order: JobDispatchOrder,
    max_attempts: int,
    due_at: str | None = None,
) -> bool:
    """Insert the job unless a job with the same logical key exists (whatever its status). Returns True if added.

    `due_at` in the future holds a new job back (e.g. until `collect` has acquired the paper's source text); by
    default the job is due at once."""
    now_timestamp = utc_now_timestamp()
    insert_cursor = connection.execute(
        """INSERT INTO jobs (job_id, job_key, kind, paper_id, input_version, input_json, priority,
               within_class_order_primary, within_class_order_secondary, new_release_fresh_until,
               status, attempts, max_attempts, due_at, created_at, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', 0, ?, ?, ?, ?) ON CONFLICT DO NOTHING""",
        (
            new_internal_id(JOB_ID_PREFIX),
            job_key,
            kind,
            paper_id,
            input_version,
            json.dumps(input_payload),
            int(dispatch_order.priority_class),
            dispatch_order.within_class_order_primary,
            dispatch_order.within_class_order_secondary,
            dispatch_order.new_release_fresh_until,
            max_attempts,
            due_at or now_timestamp,
            now_timestamp,
            now_timestamp,
        ),
    )
    return insert_cursor.rowcount == 1


def upgrade_queued_job_dispatch_order_if_higher(
    connection: sqlite3.Connection, job_key: str, dispatch_order: JobDispatchOrder
) -> bool:
    """A paper that qualifies for several classes runs in the highest one: move a still-QUEUED job up to
    `dispatch_order` if that is claimed earlier than its current order. Never moves a job down. Returns True if
    changed. Call inside a write transaction."""
    job_row = connection.execute(
        """SELECT priority, within_class_order_primary, within_class_order_secondary FROM jobs
           WHERE job_key = ? AND status = 'queued'""",
        (job_key,),
    ).fetchone()
    if job_row is None:
        return False
    current_order = JobDispatchOrder(
        JobPriorityClass(job_row["priority"]),
        job_row["within_class_order_primary"],
        job_row["within_class_order_secondary"],
    )
    if not dispatch_order.is_higher_than(current_order):
        return False
    connection.execute(
        """UPDATE jobs SET priority = ?, within_class_order_primary = ?, within_class_order_secondary = ?,
               new_release_fresh_until = ?, updated_at = ? WHERE job_key = ? AND status = 'queued'""",
        (
            int(dispatch_order.priority_class),
            dispatch_order.within_class_order_primary,
            dispatch_order.within_class_order_secondary,
            dispatch_order.new_release_fresh_until,
            utc_now_timestamp(),
            job_key,
        ),
    )
    return True


def claim_next_due_job(
    connection: sqlite3.Connection, *, lease_duration_seconds: float, excluded_kinds: Collection[str] = ()
) -> ClaimedJob | None:
    """Claim the first due job in dispatch order (CLAIMABLE_JOB_SQL), skipping jobs of `excluded_kinds` (the kinds
    whose models are paused, or have no free slot in this process). Skipped jobs keep their place in the order. One
    short write transaction: two connections never claim the same job."""
    now_timestamp = utc_now_timestamp()
    lease_token = uuid.uuid4().hex
    lease_expires_at = format_utc_timestamp(utc_now() + timedelta(seconds=lease_duration_seconds))
    excluded_kind_values = sorted(excluded_kinds)
    excluded_kind_names = {f"excluded_kind_{position}": kind for position, kind in enumerate(excluded_kind_values)}
    kind_filter_sql = (
        f"AND kind NOT IN ({', '.join(':' + name for name in excluded_kind_names)})" if excluded_kind_names else ""
    )
    with write_transaction(connection):
        job_row = connection.execute(
            f"""SELECT * FROM jobs
               WHERE {CLAIMABLE_JOB_SQL}
                 {kind_filter_sql}
               ORDER BY {EFFECTIVE_PRIORITY_CLASS_SQL}, within_class_order_primary DESC,
                        within_class_order_secondary DESC, created_at, job_id
               LIMIT 1""",  # noqa: S608  # interpolates module constants and named placeholders only
            {"now": now_timestamp, **excluded_kind_names},
        ).fetchone()
        if job_row is None:
            return None
        connection.execute(
            """UPDATE jobs SET status = 'running', attempts = attempts + 1, lease_token = ?, lease_expires_at = ?,
                   updated_at = ? WHERE job_id = ?""",
            (lease_token, lease_expires_at, now_timestamp, job_row["job_id"]),
        )
    return ClaimedJob(
        job_id=job_row["job_id"],
        job_key=job_row["job_key"],
        kind=job_row["kind"],
        paper_id=job_row["paper_id"],
        input_version=job_row["input_version"],
        input_payload=json.loads(job_row["input_json"]),
        attempts_including_this_one=job_row["attempts"] + 1,
        max_attempts=job_row["max_attempts"],
        lease_token=lease_token,
    )


def finish_job_with_writes(
    connection: sqlite3.Connection, claimed_job: ClaimedJob, write_results: Callable[[sqlite3.Connection], None]
) -> bool:
    """Commit `write_results` and mark the job done atomically, only if our lease still holds. False if lost."""
    try:
        with write_transaction(connection):
            update_cursor = connection.execute(
                """UPDATE jobs SET status = 'done', lease_token = NULL, lease_expires_at = NULL,
                       last_error = NULL, last_error_component = NULL, updated_at = ?
                   WHERE job_id = ? AND lease_token = ? AND status = 'running'""",
                (utc_now_timestamp(), claimed_job.job_id, claimed_job.lease_token),
            )
            if update_cursor.rowcount != 1:
                raise LeaseLostError(claimed_job.job_id)
            write_results(connection)
    except LeaseLostError:
        return False
    return True


def renew_job_lease(
    connection: sqlite3.Connection,
    job_id: str,
    lease_token: str,
    lease_duration_seconds: float,
) -> bool:
    """Push the lease expiry forward if we still hold the lease. False means another worker reclaimed the job."""
    now = utc_now()
    renew_cursor = connection.execute(
        """UPDATE jobs SET lease_expires_at = ?, updated_at = ?
           WHERE job_id = ? AND lease_token = ? AND status = 'running'""",
        (
            format_utc_timestamp(now + timedelta(seconds=lease_duration_seconds)),
            format_utc_timestamp(now),
            job_id,
            lease_token,
        ),
    )
    return renew_cursor.rowcount == 1


def release_job_without_charging_attempt(
    connection: sqlite3.Connection,
    claimed_job: ClaimedJob,
    failure: PaperwatchError,
    *,
    not_due_before: datetime | None = None,
) -> bool:
    """Put the job back exactly as it was (minus the lease) because the failure was not the job's fault.
    `not_due_before` holds it back until then (a spend limit that resets at the start of a day or month).

    Returns False if our lease was already gone (another worker owns the job now); nothing is changed then.
    """
    release_cursor = connection.execute(
        """UPDATE jobs SET status = 'queued', attempts = MAX(attempts - 1, 0), lease_token = NULL,
               lease_expires_at = NULL, last_error_component = ?, last_error = ?, updated_at = ?,
               due_at = MAX(due_at, ?)
           WHERE job_id = ? AND lease_token = ? AND status = 'running'""",
        (
            failure.failed_component,
            render_on_one_line(str(failure)),  # a model-chosen value cannot start a forged line
            utc_now_timestamp(),
            format_utc_timestamp(not_due_before) if not_due_before is not None else "",
            claimed_job.job_id,
            claimed_job.lease_token,
        ),
    )
    return release_cursor.rowcount == 1


def park_job_waiting_for_batch(connection: sqlite3.Connection, claimed_job: ClaimedJob) -> bool:
    """Park the job until its batch requests have results: no lease, not due, and the claim's attempt given back
    (waiting is not a failure). False if our lease was already gone; nothing is changed then."""
    park_cursor = connection.execute(
        """UPDATE jobs SET status = 'waiting_for_batch', attempts = MAX(attempts - 1, 0), lease_token = NULL,
               lease_expires_at = NULL, last_error_component = NULL, last_error = NULL, updated_at = ?
           WHERE job_id = ? AND lease_token = ? AND status = 'running'""",
        (utc_now_timestamp(), claimed_job.job_id, claimed_job.lease_token),
    )
    return park_cursor.rowcount == 1


ATTEMPT_SETTLEMENT_RETRY_SCHEDULED = "retry_scheduled"
ATTEMPT_SETTLEMENT_FAILED_PERMANENTLY = "failed_permanently"
ATTEMPT_SETTLEMENT_LEASE_LOST = "lease_lost"


def record_job_attempt_failure(
    connection: sqlite3.Connection, claimed_job: ClaimedJob, failure: PaperwatchError, retry_delay_seconds: int
) -> str:
    """Charge the failed attempt. Returns one of the ATTEMPT_SETTLEMENT_* values.

    'lease_lost' means another worker reclaimed the job meanwhile; nothing is changed, so a stale worker's failure
    never overwrites a newer worker's state.
    """
    out_of_attempts = (
        claimed_job.attempts_including_this_one >= claimed_job.max_attempts or failure.ends_job_immediately
    )  # retrying the same input cannot help
    new_status = "failed" if out_of_attempts else "queued"
    retry_due_at = format_utc_timestamp(
        utc_now() + timedelta(seconds=retry_delay_seconds * claimed_job.attempts_including_this_one)
    )
    settle_cursor = connection.execute(
        """UPDATE jobs SET status = ?, due_at = ?, lease_token = NULL, lease_expires_at = NULL,
               last_error_component = ?, last_error = ?, updated_at = ?
           WHERE job_id = ? AND lease_token = ? AND status = 'running'""",
        (
            new_status,
            retry_due_at,
            failure.failed_component,
            render_on_one_line(str(failure)),  # a model-chosen value cannot start a forged line
            utc_now_timestamp(),
            claimed_job.job_id,
            claimed_job.lease_token,
        ),
    )
    if settle_cursor.rowcount != 1:
        return ATTEMPT_SETTLEMENT_LEASE_LOST
    return ATTEMPT_SETTLEMENT_FAILED_PERMANENTLY if out_of_attempts else ATTEMPT_SETTLEMENT_RETRY_SCHEDULED


@dataclass(frozen=True)
class AbandonedJob:
    """A job failed because its worker stopped during every one of its attempts."""

    job_id: str
    kind: str
    paper_id: str | None
    attempts: int


def fail_jobs_whose_worker_stopped_on_every_attempt(connection: sqlite3.Connection) -> list[AbandonedJob]:
    """Fail every running job whose lease has expired after it used all its attempts: each attempt ended with its
    worker gone (a crash, a kill, a database it could not write) before the job was settled, so running it again
    would most likely end the same way. Call inside a write transaction."""
    now_timestamp = utc_now_timestamp()
    abandoned_jobs = [
        AbandonedJob(row["job_id"], row["kind"], row["paper_id"], row["attempts"])
        for row in connection.execute(
            """SELECT job_id, kind, paper_id, attempts FROM jobs
               WHERE status = 'running' AND lease_expires_at <= ? AND attempts >= max_attempts""",
            (now_timestamp,),
        )
    ]
    for abandoned_job in abandoned_jobs:
        connection.execute(
            """UPDATE jobs SET status = 'failed', lease_token = NULL, lease_expires_at = NULL,
                   last_error_component = 'worker', last_error = ?, updated_at = ?
               WHERE job_id = ? AND status = 'running'""",
            (
                (
                    f"the worker stopped during each of its {count_noun(abandoned_job.attempts, 'attempt')} before the job was "
                    "settled (a crash, a kill, or a database it could not write); it is not tried again "
                    "(`paperwatch retry-failed` puts it back)"
                ),
                now_timestamp,
                abandoned_job.job_id,
            ),
        )
    return abandoned_jobs


def find_next_job_due_time(connection: sqlite3.Connection) -> datetime | None:
    """Earliest moment a claimable job becomes due or a running lease expires; None if nothing will become
    claimable (held readings wait for a topic, not for a moment)."""
    next_due_row = connection.execute(
        f"""SELECT MIN(moment) AS next_moment FROM (
               SELECT MIN(due_at) AS moment FROM jobs
               WHERE status = 'queued' AND NOT {READING_HELD_FOR_INACTIVE_TOPICS_SQL}
               UNION ALL
               SELECT MIN(lease_expires_at) FROM jobs WHERE status = 'running')"""  # noqa: S608  # module constants only
    ).fetchone()
    return parse_utc_timestamp(next_due_row["next_moment"]) if next_due_row["next_moment"] else None


@dataclass(frozen=True)
class QueuedClassSummary:
    """Queued jobs of one effective priority class, so the operator sees when new arrivals delay older work."""

    priority_class: JobPriorityClass
    queued_count: int
    oldest_queued_at: datetime


def summarize_queued_jobs_by_class(connection: sqlite3.Connection, moment: datetime) -> list[QueuedClassSummary]:
    return [
        QueuedClassSummary(
            JobPriorityClass(summary_row["effective_class"]),
            summary_row["queued_count"],
            parse_utc_timestamp(summary_row["oldest_queued_at"]),
        )
        for summary_row in connection.execute(
            f"""SELECT {EFFECTIVE_PRIORITY_CLASS_SQL} AS effective_class, COUNT(*) AS queued_count,
                           MIN(created_at) AS oldest_queued_at
                    FROM jobs WHERE status = 'queued' GROUP BY effective_class ORDER BY effective_class""",  # noqa: S608  # interpolates module constants only; values are bound
            {"now": format_utc_timestamp(moment)},
        )
    ]
