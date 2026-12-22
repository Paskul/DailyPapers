"""What the scheduler (`paperwatch run`) and the operator's alerts need to know about past runs. Read-only queries."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from paperwatch.core.clock import format_utc_timestamp, parse_utc_timestamp
from paperwatch.storage.activity_log import (
    COMPONENT_SCHEDULER,
    COMPONENT_WORKER,
    OUTCOME_FAILED,
    STEP_DAILY_RUN,
    STEP_RUN_ONCE,
)
from paperwatch.storage.jobs import CLAIMABLE_JOB_SQL
from paperwatch.storage.reports import load_published_report_dates


@dataclass(frozen=True)
class CollectRunTimes:
    first_started_at: datetime | None  # when the home first collected (see load_collect_run_times)
    last_started_at: datetime | None  # the last collect run that did not fail and was not stopped


WHOLE_COLLECT_RUN_SQL = "component = 'collect' AND step = 'run' AND parent_activity_id IS NULL"


def load_collect_run_times(
    connection: sqlite3.Connection, is_writer_alive: Callable[[str | None], bool] | None = None
) -> CollectRunTimes:
    """Start times of the whole collect runs in the activity log.

    The last start counts only a run that finished well or is still running: a run that failed or was stopped is
    left out, and so is an unfinished run whose process has ended (it crashed or was killed), as `is_writer_alive`
    tells from the row's process token (paperwatch.storage.process_liveness; None: every unfinished run counts).

    The first start is the oldest collect run, or the discovery of the oldest paper if that is older: the activity
    log keeps 30 days, and a home that was off for longer has still collected before."""
    first_row = connection.execute(
        f"""SELECT MIN(first_moment) AS first_started_at FROM (
                SELECT MIN(started_at) AS first_moment FROM activity_log WHERE {WHOLE_COLLECT_RUN_SQL}
                UNION ALL
                SELECT MIN(discovered_at) FROM papers)"""  # noqa: S608  # module constant only
    ).fetchone()
    last_started_at: datetime | None = None
    for run_row in connection.execute(
        f"""SELECT started_at, finished_at, process_token FROM activity_log
            WHERE {WHOLE_COLLECT_RUN_SQL} AND (outcome IS NULL OR outcome NOT IN ('failed', 'stopped'))
            ORDER BY started_at DESC"""  # noqa: S608  # module constant only
    ):
        if (
            run_row["finished_at"] is None
            and is_writer_alive is not None
            and not is_writer_alive(run_row["process_token"])
        ):
            continue
        last_started_at = parse_utc_timestamp(run_row["started_at"])
        break
    return CollectRunTimes(
        first_started_at=parse_utc_timestamp(first_row["first_started_at"]) if first_row["first_started_at"] else None,
        last_started_at=last_started_at,
    )


def load_last_triage_finished_at(connection: sqlite3.Connection) -> datetime | None:
    """When the last abstract-triage job finished (its ratings are what a follow-up collect promotes from)."""
    row = connection.execute(
        "SELECT MAX(updated_at) AS finished_at FROM jobs WHERE kind = 'abstract_triage' AND status = 'done'"
    ).fetchone()
    return parse_utc_timestamp(row["finished_at"]) if row["finished_at"] else None


def count_triage_jobs_due_at(connection: sqlite3.Connection, moment: datetime) -> int:
    """Abstract-triage jobs that are claimable at `moment` (queued and due, or running with an expired lease)."""
    moment_text = format_utc_timestamp(moment)
    return int(
        connection.execute(
            """SELECT COUNT(*) FROM jobs WHERE kind = 'abstract_triage'
                   AND ((status = 'queued' AND due_at <= ?) OR (status = 'running' AND lease_expires_at <= ?))""",
            (moment_text, moment_text),
        ).fetchone()[0]
    )


def load_published_report_date_set(connection: sqlite3.Connection) -> frozenset[str]:
    return frozenset(load_published_report_dates(connection))


def count_jobs_due_at(connection: sqlite3.Connection, moment: datetime) -> int:
    """Jobs a worker could claim at `moment` (storage.jobs.CLAIMABLE_JOB_SQL): due queued jobs that are not held for
    their topics, and running jobs whose lease expired with attempts left."""
    return int(
        connection.execute(
            f"SELECT COUNT(*) FROM jobs WHERE {CLAIMABLE_JOB_SQL}",  # noqa: S608  # module constant; values are bound
            {"now": format_utc_timestamp(moment)},
        ).fetchone()[0]
    )


@dataclass(frozen=True)
class SchedulerRun:
    """One `paperwatch run`, or one `paperwatch run --once`."""

    is_once: bool
    started_at: datetime
    finished_at: datetime | None  # None while it runs, and after it died without being stopped
    failure: str | None  # the error that ended it; None when it was stopped, or has not ended
    process_token: str | None


def load_last_scheduler_run(connection: sqlite3.Connection) -> SchedulerRun | None:
    """The newest one of either kind: it tells whether the home is kept by `paperwatch run` or run by hand."""
    row = connection.execute(
        """SELECT step, started_at, finished_at, outcome, note, process_token FROM activity_log
           WHERE parent_activity_id IS NULL AND component = ? AND step IN (?, ?)
           ORDER BY started_at DESC, rowid DESC LIMIT 1""",
        (COMPONENT_SCHEDULER, STEP_DAILY_RUN, STEP_RUN_ONCE),
    ).fetchone()
    if row is None:
        return None
    return SchedulerRun(
        is_once=row["step"] == STEP_RUN_ONCE,
        started_at=parse_utc_timestamp(row["started_at"]),
        finished_at=parse_utc_timestamp(row["finished_at"]) if row["finished_at"] else None,
        failure=(row["note"] or "no reason recorded") if row["outcome"] == OUTCOME_FAILED else None,
        process_token=row["process_token"],
    )


def is_worker_running(connection: sqlite3.Connection, is_writer_alive: Callable[[str | None], bool]) -> bool:
    """Whether a worker process lives now, as `is_writer_alive` tells from the process token of its open rows."""
    return any(
        is_writer_alive(row["process_token"])
        for row in connection.execute(
            "SELECT DISTINCT process_token FROM activity_log WHERE finished_at IS NULL AND component = ?",
            (COMPONENT_WORKER,),
        )
    )


def load_last_worker_job_finished_at(connection: sqlite3.Connection) -> datetime | None:
    """When a worker last ended a job, well or not, within the 30 days that the activity log keeps."""
    row = connection.execute(
        "SELECT MAX(finished_at) AS finished_at FROM activity_log WHERE component = ? AND step = 'job'",
        (COMPONENT_WORKER,),
    ).fetchone()
    return parse_utc_timestamp(row["finished_at"]) if row["finished_at"] else None
