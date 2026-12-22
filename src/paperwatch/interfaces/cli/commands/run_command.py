"""`paperwatch run [--once] [--dashboard ...]`: keep the daily schedule running, without systemd.

    paperwatch --home ~/paperwatch run                 # collect at the collect times, work all day, report daily
    paperwatch --home ~/paperwatch run --dashboard     # ... and serve the dashboard
    paperwatch --home ~/paperwatch run --once          # collect, read what is due, publish today's report, exit

Each command runs as its own child process with its own egress policy; this process opens no connection. Their
output goes to <state>/logs/<command>.log, line by line as it is printed. `run` prints one line per event. `run
--once` prints a heading per step and a short form of what the steps say (paperwatch.app.scheduler.
once_terminal_view), then a summary of the run (paperwatch.app.scheduler.once_run_summary), also when it is stopped.
Ctrl+C, SIGTERM or closing the terminal stops the children in order (a second Ctrl+C or SIGTERM at once). The scheduling
and the process handling are described in paperwatch.app.scheduler.
"""

from __future__ import annotations

import argparse
import contextlib
import threading

from paperwatch.app.context import supervisor_settings
from paperwatch.app.operator_requests import operator_request_settings_from_config
from paperwatch.app.scheduler.once_run_summary import summarize_once_run
from paperwatch.app.scheduler.once_terminal_view import condense_child_line
from paperwatch.app.scheduler.scheduler_run import build_supervisor
from paperwatch.app.scheduler.supervisor import ChildCommand
from paperwatch.config import AppConfig
from paperwatch.config.dashboard_defaults import validate_listen_address
from paperwatch.core.clock import utc_now
from paperwatch.storage.database import open_initialized_database
from paperwatch.storage.process_liveness import claim_process_token
from paperwatch.storage.schedule_history import load_published_report_date_set

_terminal_lock = threading.Lock()  # child lines arrive on their own threads; one whole line at a time


def dashboard_arguments_from(arguments: argparse.Namespace) -> tuple[str, ...] | None:
    """The `dashboard` arguments `run --dashboard` passes on, checked before anything starts."""
    if not arguments.dashboard:
        return None
    dashboard_arguments: list[str] = []
    if arguments.port is not None:
        dashboard_arguments += ["--port", str(arguments.port)]
    if arguments.listen_address is not None:
        validate_listen_address(arguments.listen_address)
        dashboard_arguments += ["--listen-address", arguments.listen_address]
    for host_name in arguments.extra_host_names:
        dashboard_arguments += ["--allow-host", host_name]
    return tuple(dashboard_arguments)


def run_scheduler_command(app_config: AppConfig, arguments: argparse.Namespace) -> int:
    settings = supervisor_settings(app_config, dashboard_arguments=dashboard_arguments_from(arguments))
    connection = open_initialized_database(app_config.database_path)
    claim_process_token(app_config.process_run_dir)
    try:
        supervisor = build_supervisor(
            settings,
            connection,
            home_dir=app_config.home_dir,
            emit=_print_once_step if arguments.once else _print_event,
            operator_request_settings=operator_request_settings_from_config(app_config),
            show_child_output=_print_child_line,
        )
        with supervisor.signals_handled():
            if arguments.once:
                _print_line(f"paperwatch run --once: {app_config.home_dir}; full logs in {settings.logs_dir}")
                reports_published_before = load_published_report_date_set(connection)
                exit_status = supervisor.run_once()
                if supervisor.once_outcome is not None:
                    for line in summarize_once_run(
                        connection,
                        app_config,
                        supervisor.once_outcome,
                        utc_now(),
                        reports_published_before=reports_published_before,
                    ):
                        _print_line(line)
                return exit_status
            _print_line(f"paperwatch run: {app_config.home_dir}; logs in {settings.logs_dir}; Ctrl+C stops it")
            return supervisor.run_forever()
    finally:
        connection.close()


def _print_event(event_text: str) -> None:
    _print_line(f"{utc_now().astimezone():%Y-%m-%d %H:%M:%S} {event_text}")


def _print_once_step(event_text: str) -> None:
    _print_line(f"{utc_now().astimezone():%H:%M:%S} {event_text}")


def _print_child_line(command: ChildCommand, redacted_line: str) -> None:
    condensed_line = condense_child_line(str(command), redacted_line)
    if condensed_line is not None:
        _print_line(f"{utc_now().astimezone():%H:%M:%S}   {condensed_line}")


def _print_line(text: str) -> None:
    """A line that cannot be written is dropped: after the terminal was closed, the commands must still be stopped."""
    with _terminal_lock, contextlib.suppress(OSError):
        print(text, flush=True)
