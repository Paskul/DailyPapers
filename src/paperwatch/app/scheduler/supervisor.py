"""`paperwatch run`: keep the daily schedule without systemd, by supervising the commands as child processes.

The supervisor decides with paperwatch.app.scheduler.due_runs what is due, and starts each command as a child
process of the same Python (`python -m paperwatch --home <home> <command>`), so every command arms its own egress
policy in its own process: only `collect` may reach paper providers. The supervisor itself opens no connection and
starts no program other than that Python.

  collect    at each collect time, and once at start if one was missed; never two at once
  work       all the time
  report     at the publish time, once at start if one was missed, and at once when an older one was left unfinished.
             When the report writer uses the same local model as the worker, the worker is stopped first (its stop
             request: a running model call is aborted and its job goes back to the queue without using an attempt) and
             started again when the report ends.
  dashboard  the dashboard, all the time, when asked for

Failures: a child that exits unexpectedly (or a collect or report that fails) is started again after a delay that
doubles with each consecutive failure, up to a maximum; a run that lasted long enough resets the count. A collect is
tried at most COLLECT_ATTEMPTS_PER_SCHEDULED_TIME times for one scheduled collect time; then the supervisor says so
once and waits for the next collect time. A collect stopped by a signal from outside (the operator) is not a failure
and is not retried before the next collect time. When a child fails FAILING_CHILD_THRESHOLD times in a row the
supervisor says so in the activity log, and keeps everything else running.

Time limits: a collect or report that runs longer than its limit (paperwatch.app.scheduler.time_limits, the limits of
the systemd units) is stopped like a child at the end, and that counts as a failure, so the usual retry follows.

Stopping: the first SIGINT, SIGTERM or SIGHUP (the terminal was closed) stops the children one after another (collect,
report, work, then the dashboard), each with SIGTERM and, if it has not exited within its grace period, SIGKILL. A
second SIGINT or SIGTERM kills the remaining children at once and exits. Children run in their own session, so a Ctrl+C
in the terminal, or its end, reaches only the supervisor, which then stops them in that order. A SIGHUP that was
ignored when the supervisor started (`nohup paperwatch run &`) stays ignored.

Output: children run unbuffered (PYTHONUNBUFFERED), so each line reaches <state>/logs/<command>.log when it is
printed, stamped with that time. The supervisor's own events (a child started, exited, failed) go to its output and
to the child's log. In `run --once` the terminal is for a person watching one run: it shows a heading per step, the
children's lines through `show_child_output` (paperwatch.app.scheduler.once_terminal_view condenses them), and only
the process events that report a failure; every event stays in the log files.

Only one supervisor runs per home: it holds an exclusive lock on <state>/scheduler.lock for its lifetime. It also keeps
one row open in the activity log, which tells `status` and the dashboard who keeps the schedule
(paperwatch.app.scheduler.schedule_keeper).
"""

from __future__ import annotations

import fcntl
import os
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum
from pathlib import Path
from zoneinfo import ZoneInfo

from paperwatch.app.scheduler.child_logs import RotatingRedactedLog, copy_stream_into_log
from paperwatch.app.scheduler.due_runs import DueRuns, RunHistory, find_due_runs
from paperwatch.app.scheduler.time_limits import COLLECT_TIME_LIMIT, report_time_limit
from paperwatch.config import ReportSettings, ScheduleSettings
from paperwatch.core.clock import utc_now
from paperwatch.core.errors import SchedulerAlreadyRunning
from paperwatch.core.plurals import count_noun
from paperwatch.core.regular_files import open_regular_file
from paperwatch.storage.activity_log import OUTCOME_STOPPED, STEP_DAILY_RUN, STEP_RUN_ONCE, ActivityHandle


class ChildCommand(StrEnum):
    COLLECT = "collect"
    WORK = "work"
    REPORT = "report"
    DASHBOARD = "dashboard"


STOP_ORDER = (ChildCommand.COLLECT, ChildCommand.REPORT, ChildCommand.WORK, ChildCommand.DASHBOARD)
CONTINUOUS_COMMANDS = frozenset({ChildCommand.WORK, ChildCommand.DASHBOARD})
FAILING_CHILD_THRESHOLD = 5
COLLECT_ATTEMPTS_PER_SCHEDULED_TIME = 3
# The collect that searches: a follow-up collect without searches always comes after it (the next tick's due rules,
# or the next step of `run --once`), so it may keep slots open for the abstract ratings it asks for.
AWAIT_RATINGS_ARGUMENTS = ("--await-ratings",)
# How a child that was stopped by SIGTERM or SIGINT (rather than failing) exits: killed by the signal, or 130 after
# handling Ctrl+C (paperwatch.interfaces.cli.main), or 128 + the signal number from a shell in between.
STOPPED_BY_SIGNAL_EXIT_STATUSES = frozenset({-signal.SIGTERM, -signal.SIGINT, 130, 128 + signal.SIGTERM})
ONCE_MODE_WORK_FAILURE_LIMIT = 3  # `run --once` stops reading after this many failed jobs in a row (e.g. no model)

# Builds the argument list that starts one command: (command, extra arguments) -> argv.
CommandLineBuilder = Callable[[ChildCommand, tuple[str, ...]], list[str]]


@dataclass(frozen=True)
class SupervisorSettings:
    """What the supervisor needs from the configuration (built by paperwatch.app.context)."""

    schedule: ScheduleSettings
    report: ReportSettings
    pause_worker_for_report: bool  # the report writer and the worker share one local model
    dashboard_arguments: tuple[str, ...] | None  # arguments for `dashboard`; None: no dashboard
    logs_dir: Path
    lock_path: Path


@dataclass(frozen=True)
class SupervisorTiming:
    tick_seconds: float = 1.0
    restart_initial_delay_seconds: float = 10.0
    restart_maximum_delay_seconds: float = 900.0
    stable_run_seconds: float = 600.0  # a continuous child that ran this long starts its failure count afresh
    stop_grace_seconds: float = 60.0  # as the worker unit's TimeoutStopSec
    log_maximum_bytes: int = 5 * 1024 * 1024
    log_kept_old_files: int = 3


@contextmanager
def _unrecorded_run(_step: str) -> Iterator[ActivityHandle]:
    yield ActivityHandle(None)


@dataclass(frozen=True)
class SupervisorHooks:
    """The supervisor's view of the outside world, replaceable in tests."""

    command_line: CommandLineBuilder
    read_run_history: Callable[[], RunHistory]
    count_jobs_due_now: Callable[[], int]
    record_failing_child: Callable[[str, int, str], None]  # (command, consecutive failures, last exit description)
    emit: Callable[[str], None]  # one line per event, for the supervisor's own output
    # keeps the row of this run (STEP_DAILY_RUN or STEP_RUN_ONCE) open in the activity log while the block runs
    recorded_run: Callable[[str], AbstractContextManager[ActivityHandle]] = _unrecorded_run
    now: Callable[[], datetime] = utc_now
    apply_operator_requests: Callable[[], None] = lambda: None  # the dashboard's requests (app.operator_requests)
    monotonic: Callable[[], float] = time.monotonic
    # abstract triage (`run --once` only): rating jobs claimable now, and whether one finished after the given moment
    count_triage_jobs_due_now: Callable[[], int] = lambda: 0
    triage_finished_after: Callable[[datetime], bool] = lambda moment: False
    # whether the last promotion run kept slots open for a follow-up pass (`collect --await-ratings`)
    slots_awaiting_ratings: Callable[[], bool] = lambda: False
    # `run --once` only: each (redacted) output line of a child as it arrives, for the terminal; None shows nothing
    show_child_output: Callable[[ChildCommand, str], None] | None = None


@dataclass
class OnceRunOutcome:
    """What `run --once` did, step by step, for its closing summary (paperwatch.app.scheduler.once_run_summary)."""

    started_at: datetime
    collect_status: int | None = None  # None: not run (or not finished)
    report_status: int | None = None
    failed_work_runs: int = 0
    gave_up_on_queue: bool = False  # stopped reading after ONCE_MODE_WORK_FAILURE_LIMIT failures in a row
    interrupted: bool = False


@dataclass
class _ChildState:
    command: ChildCommand
    process: subprocess.Popen[bytes] | None = None
    output_thread: threading.Thread | None = None
    started_at: float = 0.0
    time_limit: timedelta | None = None  # of the process that runs now; None: it may run for ever
    is_out_of_time: bool = False  # it was asked to stop because of that limit
    stop_requested_at: float | None = None
    consecutive_failures: int = 0
    not_before: float = 0.0
    reported_failing: bool = False

    @property
    def is_running(self) -> bool:
        return self.process is not None


@dataclass
class Supervisor:
    settings: SupervisorSettings
    hooks: SupervisorHooks
    timing: SupervisorTiming = field(default_factory=SupervisorTiming)

    def __post_init__(self) -> None:
        self._children = {command: _ChildState(command) for command in ChildCommand}
        self._logs: dict[ChildCommand, RotatingRedactedLog] = {}
        self._stop_requests = 0
        self._worker_held_for_report = False
        self._collect_started_at: datetime | None = None  # the collect this supervisor started last, unless it failed
        self._collect_started_for_moment: datetime | None = None  # the scheduled collect time it belongs to
        self._collect_failures: tuple[datetime | None, int] = (None, 0)  # (scheduled collect time, failed attempts)
        self._report_started_for_dates: frozenset[str] = frozenset()  # the due date, and older unfinished ones
        self._finished_report_dates: frozenset[str] = frozenset()
        self._once_mode = False
        self.once_outcome: OnceRunOutcome | None = None  # set by run_once

    # ---- control ---------------------------------------------------------------------------------------------------

    def request_stop(self) -> None:
        """What a stop signal does: the first stops the children in order, the second at once. Takes no lock (it runs
        inside a signal handler); the loops notice it within one tick."""
        self._stop_requests += 1

    @contextmanager
    def signals_handled(self) -> Iterator[None]:
        """Route SIGINT, SIGTERM and SIGHUP to request_stop for the duration (call from the main thread)."""

        def handle_signal(signal_number: int, _frame: object) -> None:
            # One closed terminal can send SIGHUP twice (the shell and the system): that is no second request.
            if signal_number != signal.SIGHUP or not self._stop_requests:
                self.request_stop()

        stop_signals = [signal.SIGINT, signal.SIGTERM]
        if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:
            stop_signals.append(signal.SIGHUP)
        previous_handlers = {
            signal_number: signal.signal(signal_number, handle_signal) for signal_number in stop_signals
        }
        try:
            yield
        finally:
            for signal_number, previous_handler in previous_handlers.items():
                signal.signal(signal_number, previous_handler)

    # ---- the two modes ---------------------------------------------------------------------------------------------

    def run_forever(self) -> int:
        """Follow the daily schedule until stopped. Returns the exit code."""
        with self._single_instance_lock(), self.hooks.recorded_run(STEP_DAILY_RUN) as run_record:
            self.hooks.emit("scheduler started")
            try:
                while not self._stop_requests:
                    self._supervise_once()
                    self._sleep_unless_stopping(self.timing.tick_seconds)
                run_record.end_as(OUTCOME_STOPPED)
            finally:
                self._stop_all_children()
                self._close_logs()
            self.hooks.emit("scheduler stopped")
        return 0

    def run_once(self) -> int:
        """One collect, then work until no job is due, then today's report cut off now (`report --now`). Returns 0 if
        all of it succeeded, 130 if it was stopped. With abstract triage: the collect keeps the slots of topics whose
        new papers wait for a rating open (AWAIT_RATINGS_ARGUMENTS); then work until no rating job is due; if a rating
        job was due, slots were kept open or ratings arrived, collect again without searches (it promotes from the
        ratings that exist, also when the rating step failed); then work until no job is due. What happened is kept
        in `once_outcome` for the closing summary."""
        self._once_mode = True
        outcome = self.once_outcome = OnceRunOutcome(started_at=self.hooks.now())
        consecutive_work_failures = 0
        with self._single_instance_lock(), self.hooks.recorded_run(STEP_RUN_ONCE) as run_record:
            try:
                self.hooks.emit("Collecting papers")
                outcome.collect_status = self._run_to_completion(
                    ChildCommand.COLLECT, AWAIT_RATINGS_ARGUMENTS, COLLECT_TIME_LIMIT
                )
                if self._stop_requests:
                    outcome.interrupted = True
                    return 130
                rating_job_was_due = self.hooks.count_triage_jobs_due_now() > 0
                if rating_job_was_due:
                    self.hooks.emit("Rating abstracts")
                while self.hooks.count_triage_jobs_due_now() > 0 and not self._stop_requests:
                    work_status = self._run_to_completion(ChildCommand.WORK, ("--once",))
                    consecutive_work_failures = self._count_work_run(work_status, consecutive_work_failures)
                    if consecutive_work_failures >= ONCE_MODE_WORK_FAILURE_LIMIT:
                        break
                follow_up_owed = (
                    rating_job_was_due
                    or self.hooks.slots_awaiting_ratings()
                    or self.hooks.triage_finished_after(outcome.started_at)
                )
                if follow_up_owed and not self._stop_requests:
                    self.hooks.emit("Promoting from the ratings")
                    self._run_to_completion(ChildCommand.COLLECT, ("--skip-searches",), COLLECT_TIME_LIMIT)
                consecutive_work_failures = 0
                if (jobs_due := self.hooks.count_jobs_due_now()) > 0 and not self._stop_requests:
                    self.hooks.emit(f"Reading: {count_noun(jobs_due, 'job')} due now (more may follow from them)")
                while self.hooks.count_jobs_due_now() > 0 and not self._stop_requests:
                    work_status = self._run_to_completion(ChildCommand.WORK, ("--once",))
                    consecutive_work_failures = self._count_work_run(work_status, consecutive_work_failures)
                    if consecutive_work_failures >= ONCE_MODE_WORK_FAILURE_LIMIT:
                        outcome.gave_up_on_queue = True
                        self.hooks.emit(
                            f"work failed {consecutive_work_failures} times in a row; skipping the rest of the queue "
                            "(see the work log)"
                        )
                        break
                if self._stop_requests:
                    outcome.interrupted = True
                    return 130
                self.hooks.emit("Publishing today's report")
                report_count = 1 + len(self.hooks.read_run_history().unfinished_report_dates)
                outcome.report_status = self._run_to_completion(
                    ChildCommand.REPORT, ("--now",), report_time_limit(self.settings.report, report_count)
                )
                if self._stop_requests:
                    outcome.interrupted = True
                    return 130
            finally:
                if outcome.interrupted:
                    run_record.end_as(OUTCOME_STOPPED)
                self._close_logs()
        return 0 if outcome.collect_status == 0 and outcome.report_status == 0 and consecutive_work_failures == 0 else 1

    def _count_work_run(self, work_status: int, consecutive_failures: int) -> int:
        """Count one `work --once` run in the outcome; returns the new number of failures in a row."""
        if work_status == 0:
            return 0
        if self.once_outcome is not None:
            self.once_outcome.failed_work_runs += 1
        return consecutive_failures + 1

    # ---- one supervision step --------------------------------------------------------------------------------------

    def _supervise_once(self) -> None:
        self.hooks.apply_operator_requests()
        self._reap_exited_children()
        for running_state in self._children.values():
            self._stop_when_out_of_time(running_state)
            self._kill_after_grace(running_state)
        due_runs = self._decide_due_runs()
        work_state = self._children[ChildCommand.WORK]
        report_state = self._children[ChildCommand.REPORT]

        collect_may_start = (
            due_runs is not None
            and self._ready(self._children[ChildCommand.COLLECT])
            and self._collect_attempts_left(due_runs.latest_collect_moment)
        )
        if collect_may_start and due_runs is not None and due_runs.collect_due:
            self._start_collect(due_runs.latest_collect_moment, AWAIT_RATINGS_ARGUMENTS)
        elif collect_may_start and due_runs is not None and due_runs.follow_up_collect_due:
            self._start_collect(due_runs.latest_collect_moment, ("--skip-searches",))

        report_may_start = due_runs is not None and due_runs.report_due and self._ready(report_state)
        if report_may_start and self.settings.pause_worker_for_report and work_state.is_running:
            if work_state.stop_requested_at is None:
                self.hooks.emit("stopping the worker so the report writer gets the model")
                self._request_child_stop(work_state)
            self._worker_held_for_report = True
        elif report_may_start and due_runs is not None:
            due_dates = frozenset({due_runs.report_date} if due_runs.report_date else ())
            self._report_started_for_dates = due_dates | due_runs.unfinished_report_dates
            self._worker_held_for_report = self.settings.pause_worker_for_report
            time_limit = report_time_limit(self.settings.report, len(self._report_started_for_dates))
            self._start_child(report_state, (), time_limit)
        elif self._worker_held_for_report and not report_state.is_running:
            self._worker_held_for_report = False  # the report ended, or waits for its retry: work goes on meanwhile

        if not self._worker_held_for_report:
            self._start_if_allowed(ChildCommand.WORK, ())
        if self.settings.dashboard_arguments is not None:
            self._start_if_allowed(ChildCommand.DASHBOARD, self.settings.dashboard_arguments)

    def _collect_attempts_left(self, scheduled_moment: datetime | None) -> bool:
        failed_moment, failed_attempts = self._collect_failures
        return failed_moment != scheduled_moment or failed_attempts < COLLECT_ATTEMPTS_PER_SCHEDULED_TIME

    def _start_collect(self, scheduled_moment: datetime | None, arguments: tuple[str, ...]) -> None:
        self._collect_started_at = self.hooks.now()
        self._collect_started_for_moment = scheduled_moment
        self._start_child(self._children[ChildCommand.COLLECT], arguments, COLLECT_TIME_LIMIT)

    def _decide_due_runs(self) -> DueRuns | None:
        try:
            stored_history = self.hooks.read_run_history()
        except Exception as history_error:  # noqa: BLE001  # a busy or broken database must not stop the supervisor
            self.hooks.emit(f"could not read the run history ({type(history_error).__name__}); retrying")
            return None
        # What this supervisor started counts too, even before (or if never) the child recorded it.
        collect_times = [
            moment
            for moment in (stored_history.last_collect_started_at, self._collect_started_at)
            if moment is not None
        ]
        first_collect_times = [
            moment
            for moment in (stored_history.first_collect_started_at, self._collect_started_at)
            if moment is not None
        ]
        history = RunHistory(
            first_collect_started_at=min(first_collect_times) if first_collect_times else None,
            last_collect_started_at=max(collect_times) if collect_times else None,
            published_report_dates=stored_history.published_report_dates | self._finished_report_dates,
            last_triage_finished_at=stored_history.last_triage_finished_at,
            slots_awaiting_ratings_since=stored_history.slots_awaiting_ratings_since,
            unfinished_report_dates=stored_history.unfinished_report_dates - self._finished_report_dates,
        )
        return find_due_runs(self.settings.schedule, self.settings.report, self.hooks.now(), history)

    def _sleep_unless_stopping(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while not self._stop_requests and (seconds_left := deadline - time.monotonic()) > 0:
            time.sleep(min(seconds_left, 0.1))

    def _ready(self, state: _ChildState) -> bool:
        return not state.is_running and self.hooks.monotonic() >= state.not_before

    def _start_if_allowed(self, command: ChildCommand, arguments: tuple[str, ...]) -> None:
        state = self._children[command]
        if self._ready(state):
            self._start_child(state, arguments)

    # ---- children --------------------------------------------------------------------------------------------------

    def _start_child(self, state: _ChildState, arguments: tuple[str, ...], time_limit: timedelta | None = None) -> None:
        command_line = self.hooks.command_line(state.command, arguments)
        try:
            process = subprocess.Popen(  # noqa: S603  # paperwatch's own Python with fixed arguments, no shell
                command_line,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},  # each line reaches the log when it is printed
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                close_fds=True,
                start_new_session=True,  # a terminal's Ctrl+C reaches the supervisor only, which stops them in order
            )
        except OSError as launch_error:
            if state.command == ChildCommand.COLLECT:
                self._record_collect_failure(state, f"could not start: {launch_error}")
            else:
                self._record_failure(state, f"could not start: {launch_error}")
            return
        output_thread = threading.Thread(
            target=copy_stream_into_log,
            args=(process.stdout, self._log_for(state.command), self._terminal_view_of(state.command)),
            name=f"paperwatch-run-{state.command}-output",
            daemon=True,
        )
        output_thread.start()
        state.process, state.output_thread = process, output_thread
        state.started_at, state.stop_requested_at = self.hooks.monotonic(), None
        state.time_limit, state.is_out_of_time = time_limit, False
        self._process_event(state.command, f"started {state.command} (process {process.pid})")

    def _reap_exited_children(self) -> None:
        for state in self._children.values():
            if state.process is None:
                continue
            exit_status = state.process.poll()
            if exit_status is not None:
                self._handle_exit(state, exit_status)

    def _handle_exit(self, state: _ChildState, exit_status: int) -> None:
        ran_seconds = self.hooks.monotonic() - state.started_at
        was_asked_to_stop = state.stop_requested_at is not None
        self._forget_process(state)
        exit_description = _describe_exit(exit_status)
        if state.is_out_of_time and not self._stop_requests:
            # However it exited, what it had to do may not be done: a second run that finds it done costs little.
            if state.command == ChildCommand.COLLECT:
                self._record_collect_failure(state, "was stopped at its time limit")
            else:
                self._record_failure(state, "was stopped at its time limit")
            return
        if was_asked_to_stop:
            self.hooks.emit(f"{state.command} stopped ({exit_description})")
            return
        if state.command == ChildCommand.COLLECT and exit_status in STOPPED_BY_SIGNAL_EXIT_STATUSES:
            # Not a failure: somebody stopped it on purpose. It runs again at the next collect time (or when the
            # scheduler starts again: a stopped collect does not count as the day's collect).
            self.hooks.emit(f"collect was stopped ({exit_description}); it runs again at the next collect time")
            return
        if state.command == ChildCommand.COLLECT and exit_status != 0:
            self._record_collect_failure(state, exit_description)
            return
        if state.command not in CONTINUOUS_COMMANDS and exit_status == 0:
            self.hooks.emit(f"{state.command} finished")
            if state.command == ChildCommand.REPORT:
                self._finished_report_dates |= self._report_started_for_dates
            if state.command == ChildCommand.COLLECT:
                self._collect_failures = (None, 0)
            state.consecutive_failures, state.reported_failing = 0, False
            return
        if state.command in CONTINUOUS_COMMANDS and ran_seconds >= self.timing.stable_run_seconds:
            state.consecutive_failures, state.reported_failing = 0, False
        self._record_failure(state, exit_description)

    def _record_collect_failure(self, state: _ChildState, exit_description: str) -> None:
        """A failed collect does not count as the scheduled collect: it is tried again after the usual delay, up to
        COLLECT_ATTEMPTS_PER_SCHEDULED_TIME times for one scheduled collect time."""
        self._collect_started_at = None
        failed_moment, failed_attempts = self._collect_failures
        scheduled_moment = self._collect_started_for_moment
        failed_attempts = failed_attempts + 1 if failed_moment == scheduled_moment else 1
        self._collect_failures = (scheduled_moment, failed_attempts)
        if failed_attempts < COLLECT_ATTEMPTS_PER_SCHEDULED_TIME:
            self._record_failure(state, exit_description)
            return
        described_moment = (
            f"the {scheduled_moment.astimezone(ZoneInfo(self.settings.report.timezone)):%H:%M} collect"
            if scheduled_moment is not None
            else "the first collect"
        )
        self._record_failure(
            state,
            exit_description,
            next_start=f"{described_moment} failed {failed_attempts} times; the next attempt is at the next collect "
            "time",
        )

    def _record_failure(self, state: _ChildState, exit_description: str, *, next_start: str | None = None) -> None:
        state.consecutive_failures += 1
        delay_seconds = min(
            self.timing.restart_maximum_delay_seconds,
            self.timing.restart_initial_delay_seconds * 2 ** (state.consecutive_failures - 1),
        )
        state.not_before = self.hooks.monotonic() + delay_seconds
        self.hooks.emit(f"{state.command} {exit_description}; {next_start or f'next start in {delay_seconds:g} s'}")
        if state.consecutive_failures >= FAILING_CHILD_THRESHOLD and not state.reported_failing:
            state.reported_failing = True
            self.hooks.emit(
                f"{state.command} failed {state.consecutive_failures} times in a row; see "
                f"{self._log_for(state.command).log_path} (the other commands keep running)"
            )
            try:
                self.hooks.record_failing_child(str(state.command), state.consecutive_failures, exit_description)
            except Exception as record_error:  # noqa: BLE001  # reporting must never stop the supervisor
                self.hooks.emit(f"could not record the failure in the activity log ({type(record_error).__name__})")

    def _request_child_stop(self, state: _ChildState) -> None:
        if state.process is None or state.stop_requested_at is not None:
            return
        state.stop_requested_at = self.hooks.monotonic()
        try:
            state.process.send_signal(signal.SIGTERM)
        except ProcessLookupError:
            pass

    def _stop_when_out_of_time(self, state: _ChildState) -> None:
        if state.process is None or state.time_limit is None or state.stop_requested_at is not None:
            return
        if self.hooks.monotonic() - state.started_at >= state.time_limit.total_seconds():
            limit_minutes = state.time_limit.total_seconds() / 60
            self._process_event(
                state.command, f"{state.command} runs longer than {limit_minutes:g} minutes; stopping it", failure=True
            )
            state.is_out_of_time = True
            self._request_child_stop(state)

    def _kill_after_grace(self, state: _ChildState) -> None:
        if (
            state.process is not None
            and state.stop_requested_at is not None
            and self.hooks.monotonic() - state.stop_requested_at >= self.timing.stop_grace_seconds
        ):
            self.hooks.emit(
                f"{state.command} ignored the stop request for {self.timing.stop_grace_seconds:g} s; killed"
            )
            _kill_process_group(state.process)

    def _stop_all_children(self) -> None:
        for command in STOP_ORDER:
            state = self._children[command]
            if state.process is None:
                continue
            self._request_child_stop(state)
            while state.process is not None:
                if self._stop_requests >= 2:
                    break
                exit_status = state.process.poll()
                if exit_status is not None:
                    self._handle_exit(state, exit_status)
                    break
                self._kill_after_grace(state)
                time.sleep(min(self.timing.tick_seconds, 0.1))
        if self._stop_requests >= 2:
            for state in self._children.values():
                if state.process is not None:
                    self.hooks.emit(f"{state.command} killed (second stop request)")
                    _kill_process_group(state.process)
                    state.process.wait()
                    self._forget_process(state)

    def _run_to_completion(
        self, command: ChildCommand, arguments: tuple[str, ...], time_limit: timedelta | None = None
    ) -> int:
        """`run --once`: start one child and wait for it; a stop request or its time limit stops it as in the normal
        mode. Returns its exit status, which is never 0 for a child that was stopped."""
        state = self._children[command]
        self._start_child(state, arguments, time_limit)
        if state.process is None:
            return 1
        while state.process is not None:
            exit_status = state.process.poll()
            if exit_status is not None:
                self._forget_process(state)
                self._process_event(command, f"{command} {_describe_exit(exit_status)}", failure=exit_status != 0)
                return exit_status or int(state.is_out_of_time)
            if self._stop_requests:
                self._stop_all_children()
                return 130
            self._stop_when_out_of_time(state)
            self._kill_after_grace(state)
            time.sleep(min(self.timing.tick_seconds, 0.1))
        return 1  # pragma: no cover

    def _forget_process(self, state: _ChildState) -> None:
        if state.output_thread is not None:
            state.output_thread.join(timeout=5)
        if state.process is not None and state.process.stdout is not None:
            state.process.stdout.close()
        state.process, state.output_thread, state.stop_requested_at = None, None, None

    # ---- output ----------------------------------------------------------------------------------------------------

    def _process_event(self, command: ChildCommand, event_text: str, *, failure: bool = False) -> None:
        """A child started or exited: always in the child's log; on the supervisor's output too, except in once mode,
        where the terminal shows only failures."""
        self._log_for(command).write_line(f"paperwatch run: {event_text}")
        if not self._once_mode or failure:
            self.hooks.emit(event_text)

    def _terminal_view_of(self, command: ChildCommand) -> Callable[[str], None] | None:
        show_child_output = self.hooks.show_child_output
        if not self._once_mode or show_child_output is None:
            return None
        return lambda redacted_line: show_child_output(command, redacted_line)

    # ---- files -----------------------------------------------------------------------------------------------------

    def _log_for(self, command: ChildCommand) -> RotatingRedactedLog:
        if command not in self._logs:
            self._logs[command] = RotatingRedactedLog(
                self.settings.logs_dir / f"{command}.log",
                maximum_bytes=self.timing.log_maximum_bytes,
                kept_old_files=self.timing.log_kept_old_files,
            )
        return self._logs[command]

    def _close_logs(self) -> None:
        for log in self._logs.values():
            log.close()

    @contextmanager
    def _single_instance_lock(self) -> Iterator[None]:
        lock_path = self.settings.lock_path
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = open_regular_file(lock_path, os.O_RDWR | os.O_CREAT, 0o640)
        try:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                holder = os.pread(descriptor, 32, 0).decode("ascii", errors="replace").strip()
                raise SchedulerAlreadyRunning(
                    f"another `paperwatch run` already supervises this home (process {holder or 'unknown'})",
                    operator_hint="stop that one first, or leave it running; one scheduler per home",
                ) from None
            os.ftruncate(descriptor, 0)
            os.pwrite(descriptor, f"{os.getpid()}\n".encode("ascii"), 0)
            yield
        finally:
            os.close(descriptor)


def _kill_process_group(process: subprocess.Popen[bytes]) -> None:
    """SIGKILL the child and anything it started (its own session), e.g. a container runtime client."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        try:
            process.kill()
        except ProcessLookupError:
            pass


def _describe_exit(exit_status: int) -> str:
    if exit_status < 0:
        try:
            return f"was killed by {signal.Signals(-exit_status).name}"
        except ValueError:
            return f"was killed by signal {-exit_status}"
    return f"exited with status {exit_status}"
