"""`paperwatch run --once` as a person sees it the first time: the report holds what the run just read, the terminal
shows what is happening, and the run ends with a summary that says where everything is.

The end-to-end tests run the real commands as child processes on a home with the fake model and a recorded fixture
in place of the live searches (the supervisor's command line is wrapped so the first collect replays the fixture).
"""

from __future__ import annotations

import dataclasses
import sqlite3
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

from conftest import RECORDED_PAPER_FIXTURE, REPORT_TIMEZONE_INITIALIZED_LINE, PaperwatchHome

from paperwatch.app.context import supervisor_settings
from paperwatch.app.scheduler.due_runs import RunHistory
from paperwatch.app.scheduler.once_run_summary import summarize_once_run
from paperwatch.app.scheduler.scheduler_run import build_supervisor
from paperwatch.app.scheduler.supervisor import (
    ChildCommand,
    Supervisor,
    SupervisorHooks,
    SupervisorSettings,
    SupervisorTiming,
)
from paperwatch.config import ReportSettings, ScheduleSettings, load_app_config
from paperwatch.core.clock import parse_utc_timestamp
from paperwatch.storage.database import open_initialized_database
from paperwatch.storage.schedule_history import load_published_report_date_set

RECORDED_PAPER_TITLE = "Runtime Monitoring of Joint Multi-Robot Plans"


def zone_where_the_publish_time_has_passed() -> str:
    """A fixed-offset zone in which it is about noon now: the 07:00 publish time has passed by hours, and the day
    does not end for hours (a subprocess test cannot move the clock)."""
    hours_ahead_of_utc = 12 - datetime.now(UTC).hour  # -11 .. 12
    return "UTC" if hours_ahead_of_utc == 0 else f"Etc/GMT{-hours_ahead_of_utc:+d}"  # Etc/GMT signs are inverted


def prepare_home_created_after_the_publish_time(home: PaperwatchHome) -> None:
    home.use_fake_model()
    home.add_example_topic()
    home.replace_in_config(REPORT_TIMEZONE_INITIALIZED_LINE, f'timezone = "{zone_where_the_publish_time_has_passed()}"')
    home.replace_in_config("minimum_reading_priority = 65", "minimum_reading_priority = 0")


def once_mode_supervisor(home: PaperwatchHome, connection: sqlite3.Connection, emitted: list[str]) -> Supervisor:
    """The supervisor `run --once` builds, except that a collect with searches replays the recorded fixture."""
    app_config = load_app_config(home.home_dir)
    supervisor = build_supervisor(
        supervisor_settings(app_config, dashboard_arguments=None),
        connection,
        home_dir=home.home_dir,
        emit=emitted.append,
    )
    real_command_line = supervisor.hooks.command_line

    def command_line_with_fixture(command: ChildCommand, arguments: tuple[str, ...]) -> list[str]:
        if command == ChildCommand.COLLECT and "--skip-searches" not in arguments:
            arguments = ("--fixture", str(RECORDED_PAPER_FIXTURE), *arguments)  # keeps --await-ratings
        return real_command_line(command, arguments)

    supervisor.hooks = dataclasses.replace(supervisor.hooks, command_line=command_line_with_fixture)
    return supervisor


def run_once_on(home: PaperwatchHome) -> tuple[int, list[str]]:
    emitted: list[str] = []
    connection = open_initialized_database(home.home_dir / "state" / "paperwatch.sqlite3")
    try:
        exit_status = once_mode_supervisor(home, connection, emitted).run_once()
    finally:
        connection.close()
    return exit_status, emitted


def todays_report_path(home: PaperwatchHome) -> Path:
    [report_row] = home.query("SELECT report_date FROM reports")
    return home.home_dir / "output" / "daily" / f"{report_row['report_date']}.md"


def test_a_first_once_run_after_the_publish_time_publishes_todays_report_with_what_it_just_read(
    initialized_home: PaperwatchHome,
) -> None:
    prepare_home_created_after_the_publish_time(initialized_home)
    exit_status, emitted = run_once_on(initialized_home)
    assert exit_status == 0, emitted
    report_text = todays_report_path(initialized_home).read_text()
    assert RECORDED_PAPER_TITLE in report_text, report_text
    assert "Quiet day" not in report_text


SLOW_CHILD_SCRIPT = r"""
import sys, time
from pathlib import Path

print(f"{sys.argv[2]}: stage one finished, now the long step")  # no flush: the supervisor must not depend on it
Path(sys.argv[1]).write_text("printed")
time.sleep(1.5)
print(f"{sys.argv[2]}: long step finished")
"""


def stub_supervisor(tmp_path: Path, script: str, emitted: list[str], shown: list[tuple[str, str]]) -> Supervisor:
    script_path = tmp_path / "child.py"
    script_path.write_text(script)
    marker_path = tmp_path / "printed.marker"
    settings = SupervisorSettings(
        schedule=ScheduleSettings(collect_times=("06:30",)),
        report=ReportSettings(timezone="UTC", publish_time="07:00"),
        pause_worker_for_report=False,
        dashboard_arguments=None,
        logs_dir=tmp_path / "state" / "logs",
        lock_path=tmp_path / "state" / "scheduler.lock",
    )
    hooks = SupervisorHooks(
        command_line=lambda command, arguments: [sys.executable, str(script_path), str(marker_path), str(command)],
        read_run_history=lambda: RunHistory(None, None, frozenset()),
        count_jobs_due_now=lambda: 0,
        record_failing_child=lambda *failure: None,
        emit=emitted.append,
        show_child_output=lambda command, line: shown.append((str(command), line)),
    )
    return Supervisor(settings=settings, hooks=hooks, timing=SupervisorTiming(tick_seconds=0.02))


def test_a_childs_line_reaches_its_log_with_its_own_time_while_the_child_is_still_working(tmp_path):
    emitted: list[str] = []
    shown: list[tuple[str, str]] = []
    supervisor = stub_supervisor(tmp_path, SLOW_CHILD_SCRIPT, emitted, shown)
    once_thread = threading.Thread(target=supervisor.run_once, daemon=True)
    once_thread.start()
    collect_log = tmp_path / "state" / "logs" / "collect.log"
    deadline = time.monotonic() + 10
    while not (collect_log.exists() and "stage one finished" in collect_log.read_text()):
        assert time.monotonic() < deadline, "the first line never reached the log while the child ran"
        time.sleep(0.02)
    assert "long step finished" not in collect_log.read_text()  # the child is still in its long step
    assert ("collect", "collect: stage one finished, now the long step") in shown  # and the terminal saw it too
    once_thread.join(15)
    assert not once_thread.is_alive()
    stamps = {
        text.split(": ", 1)[1].split(",")[0]: parse_utc_timestamp(stamp)
        for stamp, text in (line.split(" ", 1) for line in collect_log.read_text().splitlines())
        if text.startswith("collect: ")
    }
    assert (stamps["long step finished"] - stamps["stage one finished"]).total_seconds() >= 1


def test_once_mode_keeps_process_events_in_the_logs_and_off_the_terminal_unless_a_step_failed(tmp_path):
    emitted: list[str] = []
    supervisor = stub_supervisor(tmp_path, "import sys; sys.exit(0 if sys.argv[2] != 'report' else 4)", emitted, [])
    assert supervisor.run_once() == 1
    assert not any(event.startswith("started ") for event in emitted)
    assert "collect exited with status 0" not in emitted
    assert "report exited with status 4" in emitted  # a failure is shown
    collect_log = (tmp_path / "state" / "logs" / "collect.log").read_text()
    assert "paperwatch run: started collect (process " in collect_log
    assert "paperwatch run: collect exited with status 0" in collect_log
    assert supervisor.once_outcome is not None and supervisor.once_outcome.report_status == 4


def summary_of_once_run(home: PaperwatchHome) -> tuple[int, list[str]]:
    connection = open_initialized_database(home.home_dir / "state" / "paperwatch.sqlite3")
    try:
        supervisor = once_mode_supervisor(home, connection, [])
        published_before = load_published_report_date_set(connection)
        exit_status = supervisor.run_once()
        assert supervisor.once_outcome is not None
        return exit_status, summarize_once_run(
            connection,
            load_app_config(home.home_dir),
            supervisor.once_outcome,
            datetime.now(UTC),
            reports_published_before=published_before,
        )
    finally:
        connection.close()


def test_the_closing_summary_counts_what_the_database_holds_and_names_the_real_report(
    initialized_home: PaperwatchHome,
) -> None:
    prepare_home_created_after_the_publish_time(initialized_home)
    exit_status, summary = summary_of_once_run(initialized_home)
    assert exit_status == 0
    [papers] = initialized_home.query("SELECT COUNT(*) AS n FROM papers")
    [readings] = initialized_home.query("SELECT COUNT(*) AS n FROM reviews")
    [abstract_only] = initialized_home.query("SELECT COUNT(*) AS n FROM reviews WHERE coverage = 'abstract_only'")
    assert summary[0].startswith("Done in ")
    assert f"{papers['n']} paper found" in summary[0] or f"{papers['n']} papers found" in summary[0]
    assert f"{readings['n']} read ({abstract_only['n']} from the abstract only" in summary[0]
    assert summary[0].endswith(", 0 failed.")
    report_path = todays_report_path(initialized_home)
    [report_line] = [line for line in summary if line.startswith("Report: ")]
    assert report_line == f"Report: {report_path} (1 paper)" and report_path.is_file()
    assert any(line.startswith("Next: `paperwatch --home ") and "run --dashboard" in line for line in summary)
    assert any(f"logs are in {initialized_home.home_dir / 'state' / 'logs'}" in line for line in summary)


def test_a_second_once_run_the_same_day_republishes_nothing_and_says_where_new_readings_wait(
    initialized_home: PaperwatchHome,
) -> None:
    prepare_home_created_after_the_publish_time(initialized_home)
    run_once_on(initialized_home)
    report_path = todays_report_path(initialized_home)
    published_bytes = report_path.read_bytes()
    exit_status, summary = summary_of_once_run(initialized_home)
    assert exit_status == 0
    assert report_path.read_bytes() == published_bytes
    [report_line, held_line] = [
        line
        for number, line in enumerate(summary)
        if line.startswith("Report: ") or summary[number - 1].startswith("Report: ")
    ]
    assert "was published before this run and never changes" in report_line and str(report_path) in report_line
    assert held_line.strip().startswith("0 finished readings held for the report of ")
    assert "dashboard's Papers view" in held_line


def test_a_stopped_once_run_says_what_was_finished_and_what_was_not(initialized_home: PaperwatchHome, tmp_path):
    emitted: list[str] = []
    supervisor = stub_supervisor(tmp_path, SLOW_CHILD_SCRIPT, emitted, [])
    once_thread = threading.Thread(target=supervisor.run_once, daemon=True)
    once_thread.start()
    deadline = time.monotonic() + 10
    while not (tmp_path / "printed.marker").exists():
        assert time.monotonic() < deadline
        time.sleep(0.02)
    supervisor.request_stop()  # Ctrl+C while the collect is in its long step
    once_thread.join(15)
    assert not once_thread.is_alive()
    outcome = supervisor.once_outcome
    assert outcome is not None and outcome.interrupted and outcome.report_status is None
    assert "Publishing today's report" not in emitted
    connection = open_initialized_database(initialized_home.home_dir / "state" / "paperwatch.sqlite3")
    try:
        summary = summarize_once_run(
            connection,
            load_app_config(initialized_home.home_dir),
            outcome,
            datetime.now(UTC),
            reports_published_before=frozenset(),
        )
    finally:
        connection.close()
    assert summary[0].startswith("Stopped after ") and "Finished before the stop: 0 papers found" in summary[0]
    assert summary[1].startswith("Not finished: 0 jobs still queued") and "report --now` publishes it" in summary[1]
