"""Failed jobs and putting them back in the queue (`jobs`), for the operator command `paperwatch retry-failed`.

A requeued job is the SAME logical job: it keeps its input, its priority, and its saved reading stages.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from paperwatch.core.clock import utc_now_timestamp
from paperwatch.storage.catalog import set_paper_status
from paperwatch.storage.jobs import REVIEW_PAPER_JOB_KIND

REQUEUE_NOTE_PREFIX = "requeued by the operator after: "
MAXIMUM_STORED_ERROR_CHARACTERS = 2000


@dataclass(frozen=True)
class JobSummary:
    """A job as the operator sees it; `status` is any job status."""

    job_id: str
    kind: str
    paper_id: str | None
    status: str
    attempts: int
    last_error_component: str | None
    last_error: str | None


_JOB_COLUMNS = "job_id, kind, paper_id, status, attempts, last_error_component, last_error"


def _job_summary(row: sqlite3.Row) -> JobSummary:
    return JobSummary(
        job_id=row["job_id"],
        kind=row["kind"],
        paper_id=row["paper_id"],
        status=row["status"],
        attempts=row["attempts"],
        last_error_component=row["last_error_component"],
        last_error=row["last_error"],
    )


def load_jobs_by_id(connection: sqlite3.Connection, job_ids: tuple[str, ...]) -> list[JobSummary]:
    """The existing jobs among `job_ids` whatever their status, oldest first."""
    placeholders = ", ".join("?" for _job_id in job_ids)
    return [
        _job_summary(row)
        for row in connection.execute(
            f"SELECT {_JOB_COLUMNS} FROM jobs WHERE job_id IN ({placeholders}) ORDER BY created_at",  # noqa: S608  # only constants and ? placeholders are interpolated
            job_ids,
        )
    ]


def load_failed_jobs_of_components(connection: sqlite3.Connection, components: tuple[str, ...]) -> list[JobSummary]:
    """The failed jobs whose last failure came from one of `components`, oldest first."""
    placeholders = ", ".join("?" for _component in components)
    return [
        _job_summary(row)
        for row in connection.execute(
            f"""SELECT {_JOB_COLUMNS} FROM jobs WHERE status = 'failed' AND last_error_component IN ({placeholders})
                ORDER BY created_at, job_id""",  # noqa: S608  # only constants and ? placeholders are interpolated
            components,
        )
    ]


def requeue_failed_job(connection: sqlite3.Connection, failed_job: JobSummary) -> bool:
    """Call inside a write transaction. Only a job that is still `failed` changes; returns whether it was requeued."""
    previous_error = f"[{failed_job.last_error_component}] {failed_job.last_error or ''}"
    requeue_cursor = connection.execute(
        """UPDATE jobs SET status = 'queued', attempts = 0, due_at = ?, lease_token = NULL, lease_expires_at = NULL,
               last_error = ?, updated_at = ? WHERE job_id = ? AND status = 'failed'""",
        (
            utc_now_timestamp(),
            (REQUEUE_NOTE_PREFIX + previous_error)[:MAXIMUM_STORED_ERROR_CHARACTERS],
            utc_now_timestamp(),
            failed_job.job_id,
        ),
    )
    if requeue_cursor.rowcount != 1:
        return False
    if failed_job.paper_id and failed_job.kind == REVIEW_PAPER_JOB_KIND:
        set_paper_status(connection, failed_job.paper_id, "queued")
    return True
