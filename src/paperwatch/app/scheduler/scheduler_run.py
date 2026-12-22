"""Wire the supervisor to one home: its settings, its database, and this Python as the program that runs commands."""

from __future__ import annotations

import functools
import sqlite3
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from paperwatch.app.operator_requests import OperatorRequestSettings, ThrottledOperatorRequestApplier
from paperwatch.app.scheduler.due_runs import RunHistory
from paperwatch.app.scheduler.supervisor import (
    ChildCommand,
    CommandLineBuilder,
    Supervisor,
    SupervisorHooks,
    SupervisorSettings,
    SupervisorTiming,
)
from paperwatch.app.unfinished_reports import load_report_dates_to_finish
from paperwatch.config.sections.paths import PROCESS_RUN_DIR_NAME
from paperwatch.core.clock import parse_utc_timestamp, utc_now
from paperwatch.storage.abstract_triage_store import (
    load_reading_slots_used_up_at,
    load_slots_awaiting_ratings_since,
)
from paperwatch.storage.activity_log import (
    COMPONENT_SCHEDULER,
    OUTCOME_FAILED,
    ActivityHandle,
    finish_activity,
    start_activity,
)
from paperwatch.storage.process_liveness import is_process_token_alive
from paperwatch.storage.schedule_history import (
    count_jobs_due_at,
    count_triage_jobs_due_at,
    load_collect_run_times,
    load_last_triage_finished_at,
    load_published_report_date_set,
)


def paperwatch_command_line(home_dir: Path, python_executable: str = sys.executable) -> CommandLineBuilder:
    """Commands run as `<this python> -m paperwatch --home <home> <command> ...`: the same installation."""

    def build(command: ChildCommand, arguments: tuple[str, ...]) -> list[str]:
        return [python_executable, "-m", "paperwatch", "--home", str(home_dir), str(command), *arguments]

    return build


def read_run_history(connection: sqlite3.Connection, process_run_dir: Path | None = None) -> RunHistory:
    """`process_run_dir` tells a running collect or report from one that crashed (paperwatch.storage.
    process_liveness)."""
    is_writer_alive = functools.partial(is_process_token_alive, process_run_dir) if process_run_dir else None
    collect_times = load_collect_run_times(connection, is_writer_alive)
    return RunHistory(
        first_collect_started_at=collect_times.first_started_at,
        last_collect_started_at=collect_times.last_started_at,
        published_report_dates=load_published_report_date_set(connection),
        last_triage_finished_at=load_last_triage_finished_at(connection),
        slots_awaiting_ratings_since=parse_utc_timestamp(since)
        if (since := load_slots_awaiting_ratings_since(connection)) is not None
        else None,
        reading_slots_used_up_at=parse_utc_timestamp(used_up_at)
        if (used_up_at := load_reading_slots_used_up_at(connection)) is not None
        else None,
        unfinished_report_dates=load_report_dates_to_finish(connection, is_writer_alive),
    )


@contextmanager
def recorded_scheduler_run(connection: sqlite3.Connection, step: str) -> Iterator[ActivityHandle]:
    """The row of `paperwatch run` (or `run --once`) in the activity log, open while the block runs. The rows that the
    block writes meanwhile, such as a failing child, stay rows of their own and are not steps of this one."""
    handle = ActivityHandle(start_activity(connection, step, component=COMPONENT_SCHEDULER))
    try:
        yield handle
    except BaseException as run_error:
        handle.end_as(OUTCOME_FAILED, note=f"{type(run_error).__name__}: {run_error}")
        raise
    finally:
        finish_activity(connection, handle.activity_id, handle.outcome, note=handle.note)


def record_failing_child(
    connection: sqlite3.Connection, command: str, consecutive_failures: int, exit_description: str
) -> None:
    """One finished, failed step in the activity log, so the dashboard and `status` show the failing command."""
    activity_id = start_activity(
        connection,
        "child_failing",
        {"command": command, "consecutive_failures": consecutive_failures},
        component=COMPONENT_SCHEDULER,
    )
    finish_activity(connection, activity_id, OUTCOME_FAILED, note=f"{command} {exit_description}")


def _apply_no_requests() -> None:
    """Without inbox settings (tests of the schedule alone) there is nothing to apply."""


def build_supervisor(
    settings: SupervisorSettings,
    connection: sqlite3.Connection,
    *,
    home_dir: Path,
    emit: Callable[[str], None],
    timing: SupervisorTiming | None = None,
    operator_request_settings: OperatorRequestSettings | None = None,
    show_child_output: Callable[[ChildCommand, str], None] | None = None,
) -> Supervisor:
    """`operator_request_settings`: apply the dashboard's requests every few seconds (None: never).
    `show_child_output`: where `run --once` shows the children's lines (None: only in the log files)."""
    hooks = SupervisorHooks(
        command_line=paperwatch_command_line(home_dir),
        read_run_history=lambda: read_run_history(connection, settings.lock_path.parent / PROCESS_RUN_DIR_NAME),
        count_jobs_due_now=lambda: count_jobs_due_at(connection, utc_now()),
        count_triage_jobs_due_now=lambda: count_triage_jobs_due_at(connection, utc_now()),
        triage_finished_after=lambda moment: (
            (finished := load_last_triage_finished_at(connection)) is not None and finished > moment
        ),
        slots_awaiting_ratings=lambda: load_slots_awaiting_ratings_since(connection) is not None,
        record_failing_child=lambda command, failures, description: record_failing_child(
            connection, command, failures, description
        ),
        emit=emit,
        recorded_run=functools.partial(recorded_scheduler_run, connection),
        show_child_output=show_child_output,
        apply_operator_requests=ThrottledOperatorRequestApplier(connection, operator_request_settings)
        if operator_request_settings is not None
        else _apply_no_requests,
    )
    return Supervisor(settings=settings, hooks=hooks, timing=timing or SupervisorTiming())
