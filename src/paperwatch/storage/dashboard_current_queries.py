"""What the pipeline is doing right now, read from the database: the activity log, running jobs, and the model.

These answer the dashboard's "now" questions. They only read.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass


@dataclass(frozen=True)
class ActivityLogRecord:
    """One row of the activity log; `detail_json` is ids and counts only."""

    activity_id: str
    parent_activity_id: str | None
    component: str
    step: str
    detail_json: str | None
    process_id: int
    process_token: str | None
    started_at: str
    finished_at: str | None
    outcome: str | None
    note: str | None


@dataclass(frozen=True)
class RunningJob:
    job_id: str
    kind: str
    paper_id: str | None
    priority: int
    attempts: int
    max_attempts: int
    input_version: str
    updated_at: str


@dataclass(frozen=True)
class ModelCallOfJob:
    role_name: str
    outcome: str
    started_at: str
    duration_seconds: float


@dataclass(frozen=True)
class ModelCallTiming:
    started_at: str
    duration_seconds: float


@dataclass(frozen=True)
class LatestReportSummary:
    report_date: str
    status: str
    synthesis_status: str | None
    published_at: str | None
    output_path: str | None
    paper_count: int


@dataclass(frozen=True)
class LastSuccessfulModelCall:
    started_at: str
    duration_seconds: float
    role_name: str


def load_activity_log_records_overlapping(
    connection: sqlite3.Connection, window_start_timestamp: str
) -> list[ActivityLogRecord]:
    """Every step that started in the window, ended in it, or has not ended, oldest first."""
    return [
        ActivityLogRecord(
            activity_id=row["activity_id"],
            parent_activity_id=row["parent_activity_id"],
            component=row["component"],
            step=row["step"],
            detail_json=row["detail_json"],
            process_id=row["process_id"],
            # A database from before process tokens has no such column; its open steps show as interrupted.
            process_token=row["process_token"] if "process_token" in row.keys() else None,  # noqa: SIM118  # Row's `in` tests values
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            outcome=row["outcome"],
            note=row["note"],
        )
        for row in connection.execute(
            """SELECT * FROM activity_log WHERE started_at >= ? OR finished_at IS NULL OR finished_at >= ?
               ORDER BY started_at, rowid""",
            (window_start_timestamp, window_start_timestamp),
        )
    ]


def load_running_jobs(connection: sqlite3.Connection, moment_timestamp: str) -> list[RunningJob]:
    """The jobs that are running with a lease still valid at `moment_timestamp`, least recently updated first."""
    return [
        RunningJob(
            row["job_id"],
            row["kind"],
            row["paper_id"],
            row["priority"],
            row["attempts"],
            row["max_attempts"],
            row["input_version"],
            row["updated_at"],
        )
        for row in connection.execute(
            """SELECT job_id, kind, paper_id, priority, attempts, max_attempts, input_version, updated_at
               FROM jobs WHERE status = 'running' AND lease_expires_at > ? ORDER BY updated_at""",
            (moment_timestamp,),
        )
    ]


def load_running_job_ids(connection: sqlite3.Connection, moment_timestamp: str) -> list[str]:
    """The ids of the jobs that are running with a lease still valid at `moment_timestamp`, least recently updated first."""
    return [
        row["job_id"]
        for row in connection.execute(
            "SELECT job_id FROM jobs WHERE status = 'running' AND lease_expires_at > ? ORDER BY updated_at",
            (moment_timestamp,),
        )
    ]


def find_earliest_queued_job_due_time(connection: sqlite3.Connection) -> str | None:
    row = connection.execute("SELECT MIN(due_at) AS next_due FROM jobs WHERE status = 'queued'").fetchone()
    return None if row is None else row["next_due"]


def load_saved_reading_stage_keys(connection: sqlite3.Connection, paper_id: str, review_input_key: str) -> list[str]:
    """The keys of the reading stages saved for one paper's reading input (`section:N`, `synthesis`, ...)."""
    return [
        row["stage_key"]
        for row in connection.execute(
            "SELECT stage_key FROM review_stage_results WHERE paper_id = ? AND review_input_key = ?",
            (paper_id, review_input_key),
        )
    ]


def load_model_calls_of_job(connection: sqlite3.Connection, job_id: str) -> list[ModelCallOfJob]:
    """The job's model calls, oldest first."""
    return [
        ModelCallOfJob(row["role_name"], row["outcome"], row["started_at"], row["duration_seconds"])
        for row in connection.execute(
            """SELECT role_name, outcome, started_at, duration_seconds FROM model_calls WHERE job_id = ?
               ORDER BY started_at""",
            (job_id,),
        )
    ]


def load_latest_model_call_timing(connection: sqlite3.Connection) -> ModelCallTiming | None:
    """When the most recently started model call began and how long it ran, whatever its outcome."""
    row = connection.execute(
        "SELECT started_at, duration_seconds FROM model_calls ORDER BY started_at DESC LIMIT 1"
    ).fetchone()
    return None if row is None else ModelCallTiming(row["started_at"], row["duration_seconds"])


def find_latest_outbound_request_start(connection: sqlite3.Connection, since_timestamp: str) -> str | None:
    """The start of the most recent outbound request at or after `since_timestamp`, if any."""
    row = connection.execute(
        "SELECT MAX(started_at) AS latest FROM outbound_requests WHERE started_at >= ?", (since_timestamp,)
    ).fetchone()
    return None if row is None else row["latest"]


def load_latest_report_summary(connection: sqlite3.Connection) -> LatestReportSummary | None:
    row = connection.execute(
        """SELECT report_date, status, synthesis_status, published_at, output_path,
                  (SELECT COUNT(*) FROM report_items AS item WHERE item.report_date = report.report_date) AS papers
           FROM reports AS report ORDER BY report_date DESC LIMIT 1"""
    ).fetchone()
    if row is None:
        return None
    return LatestReportSummary(
        row["report_date"],
        row["status"],
        row["synthesis_status"],
        row["published_at"],
        row["output_path"],
        row["papers"],
    )


def load_last_successful_model_call_with_duration(connection: sqlite3.Connection) -> LastSuccessfulModelCall | None:
    row = connection.execute(
        "SELECT started_at, duration_seconds, role_name FROM model_calls WHERE outcome = 'ok' "
        "ORDER BY started_at DESC LIMIT 1"
    ).fetchone()
    return (
        None if row is None else LastSuccessfulModelCall(row["started_at"], row["duration_seconds"], row["role_name"])
    )


def count_model_calls_by_outcome_since(connection: sqlite3.Connection, since_timestamp: str) -> dict[str, int]:
    return {
        row["outcome"]: row["call_count"]
        for row in connection.execute(
            "SELECT outcome, COUNT(*) AS call_count FROM model_calls WHERE started_at >= ? GROUP BY outcome",
            (since_timestamp,),
        )
    }
