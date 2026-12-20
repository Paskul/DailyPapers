"""Read models for the dashboard's overview: a day's funnel, the open queue, service and provider health, and the
latest report's headline items.

Every function reads only, takes bound values, and touches a bounded number of rows through an index, so the
overview stays fast on a catalog of 100,000 candidates. Times are stored UTC timestamps (`2026-11-20T21:49:03Z`).
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

OK_REQUEST_OUTCOMES = ("ok", "redirect", "not_found")  # outcomes that are not a provider problem


@dataclass(frozen=True)
class DayFunnel:
    """How many papers passed each step between two moments (one local day)."""

    found: int  # new in the catalog
    scored: int  # got a screening score for at least one topic
    ranked: int  # were in a topic's ranked pool
    promoted: int  # chosen for a reading
    text_ready: int  # full text acquired and extracted
    read: int  # reviews completed


@dataclass(frozen=True)
class OpenJobCount:
    kind: str
    status: str  # queued | running | waiting_for_batch (parked until its batch answer arrives; not stuck)
    job_count: int
    earliest_due_at: str | None


@dataclass(frozen=True)
class FailedJob:
    job_id: str
    kind: str
    paper_id: str | None
    attempts: int
    last_error_component: str | None
    last_error: str | None
    updated_at: str


@dataclass(frozen=True)
class ServiceStateRecord:
    """Pause and back-off bookkeeping of one external service (`service_state`)."""

    service: str  # 'model:<name>', 'provider:<name>' or 'provider:<name>/<operation>'
    paused_until: str | None
    consecutive_failures: int
    last_error: str | None
    last_failure_at: str | None
    last_success_at: str | None


@dataclass(frozen=True)
class ProviderRequestCount:
    provider_name: str
    outcome: str
    request_count: int
    last_started_at: str
    last_error_message: str | None


@dataclass(frozen=True)
class ReportHeadlineItem:
    rank: int
    paper_id: str
    title: str
    entry_label: str
    reading_priority: int | None
    best_topic_key: str | None
    review_id: str
    one_sentence_summary: str | None


def _count(connection: sqlite3.Connection, sql: str, values: tuple[object, ...]) -> int:
    return int(connection.execute(sql, values).fetchone()[0])


def count_day_funnel(connection: sqlite3.Connection, start_timestamp: str, end_timestamp: str) -> DayFunnel:
    """The funnel of [start, end): each count is one index range scan."""
    window = (start_timestamp, end_timestamp)
    return DayFunnel(
        found=_count(connection, "SELECT COUNT(*) FROM papers WHERE discovered_at >= ? AND discovered_at < ?", window),
        scored=_count(
            connection,
            "SELECT COUNT(DISTINCT paper_id) FROM candidate_topic_scores WHERE scored_at >= ? AND scored_at < ?",
            window,
        ),
        ranked=_count(
            connection,
            """SELECT COUNT(DISTINCT paper_id) FROM candidate_topic_scores
               WHERE ranked_at >= ? AND ranked_at < ? AND fused_score IS NOT NULL""",
            window,
        ),
        promoted=_count(
            connection, "SELECT COUNT(*) FROM paper_promotions WHERE promoted_at >= ? AND promoted_at < ?", window
        ),
        text_ready=_count(
            connection,
            """SELECT COUNT(DISTINCT paper_id) FROM edition_source_texts
               WHERE acquired_at >= ? AND acquired_at < ? AND extraction_status = 'extracted'""",
            window,
        ),
        read=_count(connection, "SELECT COUNT(*) FROM reviews WHERE completed_at >= ? AND completed_at < ?", window),
    )


def count_promotions_by_reason(connection: sqlite3.Connection, start: str, end: str) -> dict[str, int]:
    """Promotions in [start, end) per reason (new_release, topic_share, spare_slot, near_cutoff, direct, reference)."""
    return {
        row[0]: int(row[1])
        for row in connection.execute(
            """SELECT promotion_reason, COUNT(*) FROM paper_promotions WHERE promoted_at >= ? AND promoted_at < ?
               GROUP BY promotion_reason ORDER BY promotion_reason""",
            (start, end),
        )
    }


def count_report_items(connection: sqlite3.Connection, report_date: str) -> int:
    return _count(connection, "SELECT COUNT(*) FROM report_items WHERE report_date = ?", (report_date,))


def count_open_jobs(connection: sqlite3.Connection) -> list[OpenJobCount]:
    """Open jobs per kind and status (queued, running, and parked waiting for a batch), with the earliest due time."""
    return [
        OpenJobCount(row["kind"], row["status"], int(row["job_count"]), row["earliest_due_at"])
        for row in connection.execute(
            """SELECT kind, status, COUNT(*) AS job_count, MIN(due_at) AS earliest_due_at FROM jobs
               WHERE status IN ('queued', 'running', 'waiting_for_batch')
               GROUP BY kind, status ORDER BY kind, status"""
        )
    ]


def load_jobs_failed_since(connection: sqlite3.Connection, since_timestamp: str, limit: int) -> list[FailedJob]:
    """Jobs that failed for good since a moment, the latest first."""
    return [
        FailedJob(
            job_id=row["job_id"],
            kind=row["kind"],
            paper_id=row["paper_id"],
            attempts=int(row["attempts"]),
            last_error_component=row["last_error_component"],
            last_error=row["last_error"],
            updated_at=row["updated_at"],
        )
        for row in connection.execute(
            """SELECT job_id, kind, paper_id, attempts, last_error_component, last_error, updated_at FROM jobs
               WHERE status = 'failed' AND updated_at >= ? ORDER BY updated_at DESC, job_id DESC LIMIT ?""",
            (since_timestamp, limit),
        )
    ]


def count_jobs_failed_since(connection: sqlite3.Connection, since_timestamp: str) -> int:
    return _count(
        connection, "SELECT COUNT(*) FROM jobs WHERE status = 'failed' AND updated_at >= ?", (since_timestamp,)
    )


def load_service_states(connection: sqlite3.Connection) -> list[ServiceStateRecord]:
    """Every service's state, by name (one row per configured model and per provider that ever failed)."""
    return [
        ServiceStateRecord(
            service=row["service"],
            paused_until=row["paused_until"],
            consecutive_failures=int(row["consecutive_failures"]),
            last_error=row["last_error"],
            last_failure_at=row["last_failure_at"],
            last_success_at=row["last_success_at"],
        )
        for row in connection.execute("SELECT * FROM service_state ORDER BY service")
    ]


def count_provider_requests_since(connection: sqlite3.Connection, since_timestamp: str) -> list[ProviderRequestCount]:
    """Requests per provider and outcome since a moment, with the latest error message of each group."""
    return [
        ProviderRequestCount(
            provider_name=row["provider_name"],
            outcome=row["outcome"],
            request_count=int(row["request_count"]),
            last_started_at=row["last_started_at"],
            last_error_message=row["last_error_message"],
        )
        for row in connection.execute(
            """SELECT provider_name, outcome, COUNT(*) AS request_count, MAX(started_at) AS last_started_at,
                      (SELECT latest.error_message FROM outbound_requests AS latest
                       WHERE latest.provider_name = grouped.provider_name AND latest.outcome = grouped.outcome
                         AND latest.started_at >= ?
                       ORDER BY latest.started_at DESC LIMIT 1) AS last_error_message
               FROM outbound_requests AS grouped WHERE started_at >= ?
               GROUP BY provider_name, outcome ORDER BY provider_name, outcome""",
            (since_timestamp, since_timestamp),
        )
    ]


def load_provider_requests_reserved(connection: sqlite3.Connection, budget_date: str) -> dict[str, int]:
    """{provider: requests reserved on the UTC budget date}."""
    return {
        row["provider_name"]: int(row["requests_reserved"])
        for row in connection.execute(
            "SELECT provider_name, requests_reserved FROM provider_request_budgets WHERE budget_date = ?",
            (budget_date,),
        )
    }


def load_provider_cost_spent(connection: sqlite3.Connection, budget_date: str) -> dict[str, dict[str, float]]:
    """{provider: {cost pool: cost spent on the UTC budget date}}."""
    spent: dict[str, dict[str, float]] = {}
    for row in connection.execute(
        "SELECT provider_name, cost_pool, cost_spent FROM provider_cost_spending WHERE budget_date = ?",
        (budget_date,),
    ):
        spent.setdefault(row["provider_name"], {})[row["cost_pool"]] = float(row["cost_spent"])
    return spent


@dataclass(frozen=True)
class HostedSpendReservations:
    """What of the counted hosted spend between two moments is reserved at a worst case (models/spend_limits.py),
    by the stored state: a running reservation of a process that died stays `running` here until it is read with
    process liveness (status does)."""

    running_usd: float  # calls whose request is out
    unknown_usd: float  # calls that timed out, broke off or were stopped, and batch requests counted as possibly paid


def load_hosted_spend_reservations(
    connection: sqlite3.Connection, start_timestamp: str, end_timestamp: str
) -> HostedSpendReservations:
    row = connection.execute(
        """SELECT TOTAL(CASE WHEN state = 'running' THEN reserved_usd END) AS running,
                  TOTAL(CASE WHEN state = 'unknown' THEN reserved_usd END) AS unknown
           FROM hosted_call_reservations WHERE reserved_at >= ? AND reserved_at < ?""",
        (start_timestamp, end_timestamp),
    ).fetchone()
    return HostedSpendReservations(running_usd=float(row["running"]), unknown_usd=float(row["unknown"]))


def find_latest_report_date(connection: sqlite3.Connection) -> str | None:
    row = connection.execute("SELECT MAX(report_date) FROM reports").fetchone()
    return None if row is None or row[0] is None else str(row[0])


def load_report_headline_items(
    connection: sqlite3.Connection, report_date: str, limit: int
) -> list[ReportHeadlineItem]:
    """The report's first items by rank, each with its review's one-sentence summary."""
    return [
        ReportHeadlineItem(
            rank=int(row["rank"]),
            paper_id=row["paper_id"],
            title=row["title"],
            entry_label=row["entry_label"],
            reading_priority=row["reading_priority"],
            best_topic_key=row["topic_key"],
            review_id=row["review_id"],
            one_sentence_summary=row["one_sentence_summary"],
        )
        for row in connection.execute(
            """SELECT item.rank, item.paper_id, paper.title, item.entry_label, item.reading_priority,
                      topic.topic_key, item.review_id,
                      json_extract(review.review_json, '$.one_sentence_summary') AS one_sentence_summary
               FROM report_items AS item
               JOIN papers AS paper ON paper.paper_id = item.paper_id
               JOIN reviews AS review ON review.review_id = item.review_id
               LEFT JOIN topics AS topic ON topic.topic_id = item.best_topic_id
               WHERE item.report_date = ? ORDER BY item.rank LIMIT ?""",
            (report_date, limit),
        )
    ]
