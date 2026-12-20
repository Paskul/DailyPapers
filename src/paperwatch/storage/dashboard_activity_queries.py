"""Read models for the dashboard's activity view: the activity log and the job list, newest first, one page at a
time (keyset cursors on indexed columns, `limit + 1` rows so the caller knows whether a next page exists)."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass


@dataclass(frozen=True)
class ActivityLogEntry:
    activity_id: str
    parent_activity_id: str | None
    component: str  # collect | work | report | scheduler | other
    step: str
    detail_json: str  # ids and counts only, never paper text
    process_id: int
    started_at: str
    finished_at: str | None
    outcome: str | None
    note: str | None


@dataclass(frozen=True)
class JobListEntry:
    job_id: str
    kind: str
    paper_id: str | None
    paper_title: str | None
    status: str
    priority: int
    attempts: int
    max_attempts: int
    due_at: str
    last_error_component: str | None
    last_error: str | None
    created_at: str
    updated_at: str


def load_activity_log_page(
    connection: sqlite3.Connection,
    *,
    component: str | None,
    before_started_at: str | None,
    before_activity_id: str | None,
    limit: int,
) -> list[ActivityLogEntry]:
    conditions: list[str] = []
    values: list[object] = []
    if component is not None:
        conditions.append("component = ?")
        values.append(component)
    if before_started_at is not None and before_activity_id is not None:
        conditions.append("(started_at < ? OR (started_at = ? AND activity_id < ?))")
        values += [before_started_at, before_started_at, before_activity_id]
    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    return [
        ActivityLogEntry(
            activity_id=row["activity_id"],
            parent_activity_id=row["parent_activity_id"],
            component=row["component"],
            step=row["step"],
            detail_json=row["detail_json"],
            process_id=int(row["process_id"]),
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            outcome=row["outcome"],
            note=row["note"],
        )
        for row in connection.execute(
            f"""SELECT * FROM activity_log {where_clause}
                ORDER BY started_at DESC, activity_id DESC LIMIT ?""",  # noqa: S608  # constant conditions only
            (*values, limit + 1),
        )
    ]


def load_job_page(
    connection: sqlite3.Connection,
    *,
    status: str | None,
    kind: str | None,
    before_updated_at: str | None,
    before_job_id: str | None,
    limit: int,
) -> list[JobListEntry]:
    conditions: list[str] = []
    values: list[object] = []
    if status is not None:
        conditions.append("job.status = ?")
        values.append(status)
    if kind is not None:
        conditions.append("job.kind = ?")
        values.append(kind)
    if before_updated_at is not None and before_job_id is not None:
        conditions.append("(job.updated_at < ? OR (job.updated_at = ? AND job.job_id < ?))")
        values += [before_updated_at, before_updated_at, before_job_id]
    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    return [
        JobListEntry(
            job_id=row["job_id"],
            kind=row["kind"],
            paper_id=row["paper_id"],
            paper_title=row["title"],
            status=row["status"],
            priority=int(row["priority"]),
            attempts=int(row["attempts"]),
            max_attempts=int(row["max_attempts"]),
            due_at=row["due_at"],
            last_error_component=row["last_error_component"],
            last_error=row["last_error"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
        for row in connection.execute(
            f"""SELECT job.job_id, job.kind, job.paper_id, paper.title, job.status, job.priority, job.attempts,
                       job.max_attempts, job.due_at, job.last_error_component, job.last_error, job.created_at,
                       job.updated_at
                FROM jobs AS job LEFT JOIN papers AS paper ON paper.paper_id = job.paper_id {where_clause}
                ORDER BY job.updated_at DESC, job.job_id DESC LIMIT ?""",  # noqa: S608  # constant conditions only
            (*values, limit + 1),
        )
    ]
