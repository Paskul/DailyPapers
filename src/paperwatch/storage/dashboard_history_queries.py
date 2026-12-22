"""What happened over a stretch of time, read from the database, for the dashboard's timeline.

Model calls, outbound requests, promotions, source texts, reviews, failed jobs, and reports with their timestamps, and
counts of them in an interval. All timestamps are stored UTC timestamps; they only read.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from paperwatch.storage.schedule_history import WHOLE_COLLECT_RUN_SQL


@dataclass(frozen=True)
class ModelCallRecord:
    call_id: str
    role_name: str
    prompt_version: str
    job_id: str | None
    started_at: str
    duration_seconds: float
    outcome: str
    completion_tokens: int | None
    error_message: str | None


@dataclass(frozen=True)
class OutboundRequestSpan:
    started_at: str
    duration_seconds: float


@dataclass(frozen=True)
class FinishedCollectRun:
    started_at: str
    finished_at: str
    outcome: str


@dataclass(frozen=True)
class OutboundRequestGroupCount:
    provider_name: str
    outcome: str
    request_count: int


@dataclass(frozen=True)
class JobKindAndStatus:
    kind: str
    status: str


@dataclass(frozen=True)
class ReportLifecycle:
    report_date: str
    status: str
    created_at: str
    published_at: str | None


@dataclass(frozen=True)
class CompletedReview:
    review_id: str
    paper_id: str
    coverage: str
    completed_at: str
    paper_title: str
    best_priority_score: float | None  # on the 0-100 priority scale; None when the review has no such assessment


@dataclass(frozen=True)
class FailedJobEvent:
    job_id: str
    kind: str
    updated_at: str
    last_error_component: str | None
    last_error: str | None
    paper_title: str | None


@dataclass(frozen=True)
class PublishedReport:
    report_date: str
    synthesis_status: str | None
    published_at: str
    fallback_reason: str | None
    paper_count: int


@dataclass(frozen=True)
class ServiceFailure:
    service: str
    last_failure_at: str
    last_error: str | None


@dataclass(frozen=True)
class ModelCallOutcomeTotals:
    outcome: str
    call_count: int
    total_seconds: float


def load_model_calls_started_since(connection: sqlite3.Connection, since_timestamp: str) -> list[ModelCallRecord]:
    """Every model call that started at or after `since_timestamp`, oldest first."""
    return [
        ModelCallRecord(
            call_id=row["call_id"],
            role_name=row["role_name"],
            prompt_version=row["prompt_version"],
            job_id=row["job_id"],
            started_at=row["started_at"],
            duration_seconds=row["duration_seconds"],
            outcome=row["outcome"],
            completion_tokens=row["completion_tokens"],
            error_message=row["error_message"],
        )
        for row in connection.execute(
            """SELECT call_id, role_name, prompt_version, job_id, started_at, duration_seconds, outcome,
                      output_tokens AS completion_tokens, error_message FROM model_calls WHERE started_at >= ? ORDER BY started_at""",
            (since_timestamp,),
        )
    ]


def load_outbound_request_spans_since(
    connection: sqlite3.Connection, since_timestamp: str
) -> list[OutboundRequestSpan]:
    return [
        OutboundRequestSpan(row["started_at"], row["duration_seconds"])
        for row in connection.execute(
            "SELECT started_at, duration_seconds FROM outbound_requests WHERE started_at >= ?", (since_timestamp,)
        )
    ]


def load_last_finished_collect_run(connection: sqlite3.Connection) -> FinishedCollectRun | None:
    """The newest whole collect run that ended by itself (well, failed or stopped), however long ago."""
    row = connection.execute(
        f"""SELECT started_at, finished_at, outcome FROM activity_log
            WHERE {WHOLE_COLLECT_RUN_SQL} AND finished_at IS NOT NULL ORDER BY started_at DESC LIMIT 1"""  # noqa: S608  # module constant only
    ).fetchone()
    return None if row is None else FinishedCollectRun(row["started_at"], row["finished_at"], row["outcome"])


def load_promotion_times_since(connection: sqlite3.Connection, since_timestamp: str) -> list[str]:
    return [
        row["at"]
        for row in connection.execute(
            "SELECT promoted_at AS at FROM paper_promotions WHERE promoted_at >= ?", (since_timestamp,)
        )
    ]


def load_source_text_acquisition_times_since(connection: sqlite3.Connection, since_timestamp: str) -> list[str]:
    return [
        row["at"]
        for row in connection.execute(
            "SELECT acquired_at AS at FROM edition_source_texts WHERE acquired_at >= ?", (since_timestamp,)
        )
    ]


def count_outbound_requests_by_provider_and_outcome(
    connection: sqlite3.Connection, first_timestamp: str, last_timestamp: str
) -> list[OutboundRequestGroupCount]:
    """Outbound requests started within [first_timestamp, last_timestamp], per provider and outcome."""
    return [
        OutboundRequestGroupCount(row["provider_name"], row["outcome"], row["request_count"])
        for row in connection.execute(
            """SELECT provider_name, outcome, COUNT(*) AS request_count FROM outbound_requests
               WHERE started_at >= ? AND started_at <= ? GROUP BY provider_name, outcome""",
            (first_timestamp, last_timestamp),
        )
    ]


def _end_operator(*, end_is_inclusive: bool) -> str:
    return "<=" if end_is_inclusive else "<"


def count_papers_discovered_between(
    connection: sqlite3.Connection, first_timestamp: str, end_timestamp: str, *, end_is_inclusive: bool
) -> int:
    return int(
        connection.execute(
            f"SELECT COUNT(*) FROM papers WHERE discovered_at >= ? AND discovered_at {_end_operator(end_is_inclusive=end_is_inclusive)} ?",  # noqa: S608  # the operator is one of two constants; values are bound
            (first_timestamp, end_timestamp),
        ).fetchone()[0]
    )


def count_promotions_between(
    connection: sqlite3.Connection, first_timestamp: str, end_timestamp: str, *, end_is_inclusive: bool
) -> int:
    return int(
        connection.execute(
            f"SELECT COUNT(*) FROM paper_promotions WHERE promoted_at >= ? AND promoted_at {_end_operator(end_is_inclusive=end_is_inclusive)} ?",  # noqa: S608  # the operator is one of two constants; values are bound
            (first_timestamp, end_timestamp),
        ).fetchone()[0]
    )


def count_source_texts_acquired_between(
    connection: sqlite3.Connection, first_timestamp: str, last_timestamp: str
) -> int:
    """Source texts acquired within [first_timestamp, last_timestamp]."""
    return int(
        connection.execute(
            "SELECT COUNT(*) FROM edition_source_texts WHERE acquired_at >= ? AND acquired_at <= ?",
            (first_timestamp, last_timestamp),
        ).fetchone()[0]
    )


def count_reviews_completed_between(connection: sqlite3.Connection, first_timestamp: str, end_timestamp: str) -> int:
    """Reviews completed within [first_timestamp, end_timestamp)."""
    return int(
        connection.execute(
            "SELECT COUNT(*) FROM reviews WHERE completed_at >= ? AND completed_at < ?",
            (first_timestamp, end_timestamp),
        ).fetchone()[0]
    )


def count_outbound_requests_between(connection: sqlite3.Connection, first_timestamp: str, end_timestamp: str) -> int:
    """Outbound requests started within [first_timestamp, end_timestamp)."""
    return int(
        connection.execute(
            "SELECT COUNT(*) FROM outbound_requests WHERE started_at >= ? AND started_at < ?",
            (first_timestamp, end_timestamp),
        ).fetchone()[0]
    )


def summarize_model_calls_by_outcome_between(
    connection: sqlite3.Connection, first_timestamp: str, end_timestamp: str
) -> list[ModelCallOutcomeTotals]:
    """Model calls started within [first_timestamp, end_timestamp): count and total seconds per outcome."""
    return [
        ModelCallOutcomeTotals(row["outcome"], row["call_count"], row["seconds"] or 0)
        for row in connection.execute(
            "SELECT outcome, COUNT(*) AS call_count, SUM(duration_seconds) AS seconds FROM model_calls "
            "WHERE started_at >= ? AND started_at < ? GROUP BY outcome",
            (first_timestamp, end_timestamp),
        )
    ]


def load_job_kind_and_status(connection: sqlite3.Connection, job_id: str) -> JobKindAndStatus | None:
    row = connection.execute("SELECT kind, status FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
    return None if row is None else JobKindAndStatus(row["kind"], row["status"])


def load_reports_touched_since(connection: sqlite3.Connection, since_timestamp: str) -> list[ReportLifecycle]:
    """Reports created or published at or after `since_timestamp`, oldest first."""
    return [
        ReportLifecycle(row["report_date"], row["status"], row["created_at"], row["published_at"])
        for row in connection.execute(
            """SELECT report_date, status, created_at, published_at FROM reports
               WHERE created_at >= ? OR published_at >= ? ORDER BY created_at""",
            (since_timestamp, since_timestamp),
        )
    ]


def load_reviews_completed_since(connection: sqlite3.Connection, since_timestamp: str) -> list[CompletedReview]:
    return [
        CompletedReview(
            row["review_id"],
            row["paper_id"],
            row["coverage"],
            row["completed_at"],
            row["title"],
            row["best_score"],
        )
        for row in connection.execute(
            """SELECT review.review_id, review.paper_id, review.coverage, review.completed_at, paper.title,
                      (SELECT MAX(topic_score) FROM review_topic_assessments AS assessment
                       WHERE assessment.review_id = review.review_id) AS best_score
               FROM reviews AS review JOIN papers AS paper ON paper.paper_id = review.paper_id
               WHERE review.completed_at >= ?""",
            (since_timestamp,),
        )
    ]


def load_jobs_failed_since(connection: sqlite3.Connection, since_timestamp: str) -> list[FailedJobEvent]:
    """Jobs in the terminal `failed` state that were last updated at or after `since_timestamp`."""
    return [
        FailedJobEvent(
            row["job_id"],
            row["kind"],
            row["updated_at"],
            row["last_error_component"],
            row["last_error"],
            row["title"],
        )
        for row in connection.execute(
            """SELECT job.job_id, job.kind, job.updated_at, job.last_error_component, job.last_error, paper.title
               FROM jobs AS job LEFT JOIN papers AS paper ON paper.paper_id = job.paper_id
               WHERE job.status = 'failed' AND job.updated_at >= ?""",
            (since_timestamp,),
        )
    ]


def load_reports_published_since(connection: sqlite3.Connection, since_timestamp: str) -> list[PublishedReport]:
    return [
        PublishedReport(
            row["report_date"], row["synthesis_status"], row["published_at"], row["fallback_reason"], row["papers"]
        )
        for row in connection.execute(
            """SELECT report_date, status, synthesis_status, published_at, fallback_reason,
                      (SELECT COUNT(*) FROM report_items AS item WHERE item.report_date = report.report_date)
                          AS papers FROM reports AS report WHERE published_at >= ?""",
            (since_timestamp,),
        )
    ]


def load_service_failures_since(connection: sqlite3.Connection, since_timestamp: str) -> list[ServiceFailure]:
    return [
        ServiceFailure(row["service"], row["last_failure_at"], row["last_error"])
        for row in connection.execute(
            "SELECT service, last_failure_at, last_error FROM service_state WHERE last_failure_at >= ?",
            (since_timestamp,),
        )
    ]
