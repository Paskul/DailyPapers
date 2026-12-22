"""Read-only counts for the closing summary of `paperwatch run --once`: what happened since the run started.

Every count is of rows written at or after `since` (a stored UTC timestamp), so it covers this run's own work. The
queries change nothing.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

UNFINISHED_JOB_STATUSES = ("queued", "running", "waiting_for_batch")


@dataclass(frozen=True)
class RunResultCounts:
    papers_found: int  # catalogued for the first time
    abstracts_rated: int  # papers whose abstract was rated, for one topic or several
    readings: int  # reviews completed
    readings_from_abstract_only: int
    comparisons: int
    failed_jobs: int  # jobs that failed for good (no attempt left) during the run
    failed_jobs_by_component: dict[str, int]  # the component named by each failure ("model", "extractor", ...)
    unfinished_jobs: int  # queued, running, or waiting for a batch at the end (any age)


@dataclass(frozen=True)
class ReportPublicationRecord:
    report_date: str
    status: str  # writing | pending | published
    output_path: str
    cutoff_at: str
    scheduled_cutoff_at: str
    published_at: str | None
    paper_count: int
    also_read_count: int  # readings of the report's window listed under "Also read" (0 for an older snapshot)


def count_results_since(connection: sqlite3.Connection, since: str) -> RunResultCounts:
    def count(sql: str, parameters: tuple[str, ...] = (since,)) -> int:
        return int(connection.execute(sql, parameters).fetchone()[0])

    failed_by_component = {
        str(row[0] or "unknown"): int(row[1])
        for row in connection.execute(
            "SELECT last_error_component, COUNT(*) FROM jobs WHERE status = 'failed' AND updated_at >= ? "
            "GROUP BY last_error_component ORDER BY COUNT(*) DESC, last_error_component",
            (since,),
        )
    }
    return RunResultCounts(
        papers_found=count("SELECT COUNT(*) FROM papers WHERE discovered_at >= ?"),
        abstracts_rated=count("SELECT COUNT(DISTINCT paper_id) FROM abstract_triage_ratings WHERE rated_at >= ?"),
        readings=count("SELECT COUNT(*) FROM reviews WHERE completed_at >= ?"),
        readings_from_abstract_only=count(
            "SELECT COUNT(*) FROM reviews WHERE completed_at >= ? AND coverage = 'abstract_only'"
        ),
        comparisons=count("SELECT COUNT(*) FROM comparisons WHERE completed_at >= ?"),
        failed_jobs=sum(failed_by_component.values()),
        failed_jobs_by_component=failed_by_component,
        unfinished_jobs=count(
            "SELECT COUNT(*) FROM jobs WHERE status IN (?, ?, ?)",
            UNFINISHED_JOB_STATUSES,
        ),
    )


def load_report_publication_record(connection: sqlite3.Connection, report_date: str) -> ReportPublicationRecord | None:
    row = connection.execute(
        "SELECT report_date, status, output_path, cutoff_at, scheduled_cutoff_at, published_at, "
        "(SELECT COUNT(*) FROM report_items WHERE report_items.report_date = reports.report_date) AS paper_count, "
        "COALESCE(json_array_length(snapshot_json, '$.also_read'), 0) "
        "+ COALESCE(json_extract(snapshot_json, '$.also_read_not_shown'), 0) AS also_read_count "
        "FROM reports WHERE report_date = ?",
        (report_date,),
    ).fetchone()
    if row is None:
        return None
    return ReportPublicationRecord(
        report_date=row["report_date"],
        status=row["status"],
        output_path=row["output_path"],
        cutoff_at=row["cutoff_at"],
        scheduled_cutoff_at=row["scheduled_cutoff_at"],
        published_at=row["published_at"],
        paper_count=int(row["paper_count"]),
        also_read_count=int(row["also_read_count"]),
    )


def load_paused_service_names(connection: sqlite3.Connection, service_name_prefix: str, moment: str) -> list[str]:
    """Services with the prefix whose pause lasts beyond `moment`, without the prefix, by name."""
    return [
        str(row[0]).removeprefix(service_name_prefix)
        for row in connection.execute(
            "SELECT service FROM service_state WHERE substr(service, 1, ?) = ? AND paused_until > ? ORDER BY service",
            (len(service_name_prefix), service_name_prefix, moment),
        )
    ]
