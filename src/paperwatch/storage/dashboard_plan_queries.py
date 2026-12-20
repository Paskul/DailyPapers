"""What is queued and what has been measured, read from the database, for the dashboard's plan panel.

They only read.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from paperwatch.storage.jobs import EFFECTIVE_PRIORITY_CLASS_SQL


@dataclass(frozen=True)
class QueuedClassCount:
    """The queued jobs of one effective priority class; `held_count` of them are not due yet."""

    effective_class: int
    job_count: int
    oldest_created_at: str
    held_count: int


@dataclass(frozen=True)
class QueuedJobInClaimOrder:
    job_id: str
    kind: str
    paper_id: str | None
    priority: int
    attempts: int
    max_attempts: int
    due_at: str
    last_error: str | None
    effective_class: int


@dataclass(frozen=True)
class ModelCallDuration:
    outcome: str
    duration_seconds: float


@dataclass(frozen=True)
class ProviderRequestBudgetUse:
    provider_name: str
    requests_reserved: int


def count_queued_jobs_by_effective_class(
    connection: sqlite3.Connection, moment_timestamp: str
) -> list[QueuedClassCount]:
    """Queued jobs per effective priority class at `moment_timestamp`, claimed-first class first."""
    return [
        QueuedClassCount(row["effective_class"], row["job_count"], row["oldest"], row["held_count"] or 0)
        for row in connection.execute(
            f"""SELECT {EFFECTIVE_PRIORITY_CLASS_SQL} AS effective_class, COUNT(*) AS job_count,
                       MIN(created_at) AS oldest, SUM(due_at > :now) AS held_count
                FROM jobs WHERE status = 'queued' GROUP BY effective_class ORDER BY effective_class""",  # noqa: S608  # interpolates module constants only; values are bound
            {"now": moment_timestamp},
        )
    ]


def load_next_queued_jobs_in_claim_order(
    connection: sqlite3.Connection, moment_timestamp: str, limit: int
) -> list[QueuedJobInClaimOrder]:
    """The queued jobs in the order the worker claims them: due jobs first, a held job (for example one waiting
    for its PDF) after them whatever its class."""
    return [
        QueuedJobInClaimOrder(
            job_id=row["job_id"],
            kind=row["kind"],
            paper_id=row["paper_id"],
            priority=row["priority"],
            attempts=row["attempts"],
            max_attempts=row["max_attempts"],
            due_at=row["due_at"],
            last_error=row["last_error"],
            effective_class=row["effective_class"],
        )
        for row in connection.execute(
            f"""SELECT job_id, kind, paper_id, priority, attempts, max_attempts, due_at, last_error,
                       {EFFECTIVE_PRIORITY_CLASS_SQL} AS effective_class
                FROM jobs WHERE status = 'queued'
                ORDER BY due_at > :now, {EFFECTIVE_PRIORITY_CLASS_SQL}, within_class_order_primary DESC,
                         within_class_order_secondary DESC, created_at, job_id
                LIMIT {int(limit)}""",  # noqa: S608  # interpolates module constants and an int; values are bound
            {"now": moment_timestamp},
        )
    ]


def load_model_seconds_of_reviews_completed_since(connection: sqlite3.Connection, since_timestamp: str) -> list[float]:
    """For each review completed since then: the seconds of all model calls of its job (repairs included)."""
    return [
        row["model_seconds"]
        for row in connection.execute(
            """SELECT (SELECT COALESCE(SUM(call.duration_seconds), 0) FROM model_calls AS call
                       WHERE call.job_id = review.job_id) AS model_seconds
               FROM reviews AS review WHERE review.completed_at >= ? AND review.job_id IS NOT NULL""",
            (since_timestamp,),
        )
    ]


def load_reading_model_call_durations_since(
    connection: sqlite3.Connection, since_timestamp: str
) -> list[ModelCallDuration]:
    """The calls of the reading roles (section reader, reviewer, topic assessor) started since then."""
    return [
        ModelCallDuration(row["outcome"], row["duration_seconds"])
        for row in connection.execute(
            """SELECT outcome, duration_seconds FROM model_calls WHERE started_at >= ?
                 AND role_name IN ('section_reader', 'reviewer', 'topic_assessor')""",
            (since_timestamp,),
        )
    ]


def count_unfinished_review_jobs(connection: sqlite3.Connection) -> int:
    """Reading jobs that are queued or running."""
    return int(
        connection.execute(
            "SELECT COUNT(*) FROM jobs WHERE kind = 'review_paper' AND status IN ('queued', 'running', 'waiting_for_batch')"
        ).fetchone()[0]
    )


def load_provider_request_budget_use(
    connection: sqlite3.Connection, budget_date: str
) -> list[ProviderRequestBudgetUse]:
    """Requests reserved per provider on a UTC date (YYYY-MM-DD), ordered by provider."""
    return [
        ProviderRequestBudgetUse(row["provider_name"], row["requests_reserved"])
        for row in connection.execute(
            "SELECT provider_name, requests_reserved FROM provider_request_budgets WHERE budget_date = ? "
            "ORDER BY provider_name",
            (budget_date,),
        )
    ]
