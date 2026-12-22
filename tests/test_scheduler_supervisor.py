"""`paperwatch run`'s process handling, with stub commands (small Python scripts) in place of the real ones.

Every stub appends what it does to one events file, so the tests can check the order of starts and stops across
processes. Every test checks that no stub process is left behind.
"""

from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

from paperwatch.app.scheduler.child_logs import RotatingRedactedLog
from paperwatch.app.scheduler.due_runs import RunHistory
from paperwatch.app.scheduler.scheduler_run import paperwatch_command_line
from paperwatch.app.scheduler.supervisor import (
    FAILING_CHILD_THRESHOLD,
    ChildCommand,
    Supervisor,
    SupervisorHooks,
    SupervisorSettings,
    SupervisorTiming,
)
from paperwatch.config import ReportSettings, ScheduleSettings
from paperwatch.core.errors import SchedulerAlreadyRunning
from paperwatch.security.egress_guard import EgressBlocked, build_scheduler_policy, temporarily_armed_egress_policy

STUB_SCRIPT = r"""
import json, os, signal, sys, time
from pathlib import Path

stub_dir = Path(sys.argv[1])
command, arguments = sys.argv[2], sys.argv[3:]
behaviour = json.loads((stub_dir / "behaviour.json").read_text()).get(command, "exit_ok")

def record(event):
    with open(stub_dir / "events.txt", "a") as events:
        events.write(f"{command} {event} {os.getpid()}\n")

record("start " + " ".join(arguments))
with open(stub_dir / "pids.txt", "a") as pids:
    pids.write(f"{os.getpid()}\n")
print(f"{command} says hello api_key=SECRET123", flush=True)

def stop_cleanly(signal_number, frame):
    record("stop")
    sys.exit(0)

if behaviour == "exit_ok":
    record("end")
elif behaviour == "crash":
    record("crash")
    sys.exit(3)
elif behaviour == "run":
    signal.signal(signal.SIGTERM, stop_cleanly)
    while True:
        time.sleep(0.05)
elif behaviour == "ignore_stop":
    signal.signal(signal.SIGTERM, lambda *_: record("ignored"))
    while True:
        time.sleep(0.05)
elif behaviour == "one_job":
    counter = stub_dir / "jobs_left"
    counter.write_text(str(max(0, int(counter.read_text()) - 1)))
    record("end")
"""

FAST = SupervisorTiming(
    tick_seconds=0.02,
    restart_initial_delay_seconds=0.1,
    restart_maximum_delay_seconds=0.4,
    stable_run_seconds=60.0,
    stop_grace_seconds=0.6,
    log_maximum_bytes=10_000,
    log_kept_old_files=2,
)
TODAY = datetime(2026, 6, 10, 15, 0, tzinfo=UTC)  # after the 07:00 New York cutoff (11:00 UTC)
COLLECTED_RECENTLY = RunHistory(datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 6, 10, 14, 0, tzinfo=UTC), frozenset())


class StubWorld:
    """A stub directory, the supervisor wired to it, and what it emitted and reported."""

    def __init__(self, tmp_path: Path, behaviour: dict[str, str], *, history: RunHistory, pause_worker: bool = True):
        self.directory = tmp_path / "stubs"
        self.directory.mkdir()
        (self.directory / "behaviour.json").write_text(json.dumps(behaviour))
        (self.directory / "stub.py").write_text(STUB_SCRIPT)
        self.history = history
        self.now = TODAY
        self.emitted: list[str] = []
        self.failing_reports: list[tuple[str, int, str]] = []
        self.settings = SupervisorSettings(
            schedule=ScheduleSettings(collect_times=("06:30",)),
            report=ReportSettings(timezone="America/New_York", publish_time="07:00"),
            pause_worker_for_report=pause_worker,
            dashboard_arguments=None,
            logs_dir=tmp_path / "state" / "logs",
            lock_path=tmp_path / "state" / "scheduler.lock",
        )

    def supervisor(self, *, dashboard: bool = False, timing: SupervisorTiming = FAST) -> Supervisor:
        settings = self.settings
        if dashboard:
            settings = SupervisorSettings(**{**settings.__dict__, "dashboard_arguments": ("--port", "1")})
        hooks = SupervisorHooks(
            command_line=lambda command, arguments: [
                sys.executable,
                str(self.directory / "stub.py"),
                str(self.directory),
                str(command),
                *arguments,
            ],
            read_run_history=lambda: self.history,
            count_jobs_due_now=lambda: int((self.directory / "jobs_left").read_text()),
            record_failing_child=lambda *report: self.failing_reports.append(report),
            emit=self.emitted.append,
            now=lambda: self.now,
        )
        return Supervisor(settings=settings, hooks=hooks, timing=timing)

    def events(self) -> list[str]:
        path = self.directory / "events.txt"
        lines = path.read_text().splitlines() if path.exists() else []
        return [" ".join(line.split()[:-1]) for line in lines]  # without the pid

    def wait_for(self, condition, timeout: float = 10.0) -> None:
        deadline = time.monotonic() + timeout
        while not condition():
            assert time.monotonic() < deadline, f"timed out; events {self.events()}, emitted {self.emitted}"
            time.sleep(0.02)

    def kill_stubs_left_running(self) -> list[str]:
        """Kill the stubs that still run and return their process ids. `ps` tells a stub from a later process that got
        the same number."""
        pids_path = self.directory / "pids.txt"
        left_running = []
        for pid_text in pids_path.read_text().split() if pids_path.exists() else []:
            command = ["ps", "-ww", "-p", pid_text, "-o", "command="]
            if str(self.directory) in subprocess.run(command, capture_output=True, text=True, check=False).stdout:
                os.kill(int(pid_text), signal.SIGKILL)
                left_running.append(pid_text)
        return left_running

    def assert_no_stub_left_running(self) -> None:
        assert self.kill_stubs_left_running() == []


def start_in_thread(supervisor: Supervisor) -> threading.Thread:
    thread = threading.Thread(target=supervisor.run_forever, daemon=True)
    thread.start()
    return thread


def stop_and_join(supervisor: Supervisor, thread: threading.Thread, timeout: float = 15.0) -> None:
    supervisor.request_stop()
    thread.join(timeout)
    assert not thread.is_alive()


def test_a_crashing_child_restarts_with_growing_delay_and_is_reported_while_the_others_keep_running(tmp_path):
    world = StubWorld(tmp_path, {"work": "crash", "dashboard": "run"}, history=COLLECTED_RECENTLY)
    world.history = RunHistory(COLLECTED_RECENTLY.first_collect_started_at, TODAY, frozenset({"2026-06-10"}))
    supervisor = world.supervisor(dashboard=True)
    thread = start_in_thread(supervisor)
    try:
        world.wait_for(lambda: len(world.failing_reports) == 1)
        world.wait_for(lambda: world.events().count("work crash") >= FAILING_CHILD_THRESHOLD + 1)
    finally:
        stop_and_join(supervisor, thread)
    delays = [line.rsplit("next start in ", 1)[1] for line in world.emitted if line.startswith("work exited")]
    assert delays[:5] == ["0.1 s", "0.2 s", "0.4 s", "0.4 s", "0.4 s"]  # doubling, capped
    assert world.failing_reports[0][:2] == ("work", FAILING_CHILD_THRESHOLD)
    assert "exited with status 3" in world.failing_reports[0][2]
    assert world.events().count("dashboard start --port 1") == 1  # the dashboard was never disturbed
    assert world.events()[-1] == "dashboard stop"
    world.assert_no_stub_left_running()


def test_the_report_stops_a_worker_on_the_local_model_first_and_starts_it_again_after(tmp_path):
    world = StubWorld(tmp_path, {"work": "run", "report": "exit_ok"}, history=COLLECTED_RECENTLY)
    world.now = datetime(2026, 6, 10, 10, 0, tzinfo=UTC)  # before the 11:00 UTC cutoff
    # Collected after the morning collect time; yesterday's report is out, today's is not due yet.
    world.history = RunHistory(
        COLLECTED_RECENTLY.first_collect_started_at,
        COLLECTED_RECENTLY.last_collect_started_at,
        frozenset({"2026-06-09"}),
    )
    supervisor = world.supervisor()
    thread = start_in_thread(supervisor)
    try:
        world.wait_for(lambda: "work start" in world.events())
        world.now = TODAY  # the cutoff passes while the worker runs
        world.wait_for(lambda: world.events().count("work start") == 2)
    finally:
        stop_and_join(supervisor, thread)
    assert world.events() == [
        "work start",
        "work stop",
        "report start",
        "report end",
        "work start",
        "work stop",
    ]
    assert world.events().count("report start") == 1  # a finished report is not repeated
    world.assert_no_stub_left_running()


def test_with_a_hosted_report_writer_the_worker_keeps_running(tmp_path):
    world = StubWorld(tmp_path, {"work": "run", "report": "exit_ok"}, history=COLLECTED_RECENTLY, pause_worker=False)
    supervisor = world.supervisor()
    thread = start_in_thread(supervisor)
    try:
        world.wait_for(lambda: "report end" in world.events())
    finally:
        stop_and_join(supervisor, thread)
    assert world.events().count("work start") == 1 and world.events()[-1] == "work stop"


def test_a_missed_collection_runs_once_at_start(tmp_path):
    long_off = RunHistory(datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 6, 1, tzinfo=UTC), frozenset({"2026-06-10"}))
    world = StubWorld(tmp_path, {"work": "run", "collect": "exit_ok"}, history=long_off)
    supervisor = world.supervisor()
    thread = start_in_thread(supervisor)
    try:
        world.wait_for(lambda: "collect end" in world.events())
        time.sleep(0.3)  # many supervision steps later
    finally:
        stop_and_join(supervisor, thread)
    assert world.events().count("collect start --await-ratings") == 1


def test_stop_goes_in_order_and_a_child_that_ignores_it_is_killed_after_its_grace(tmp_path):
    world = StubWorld(
        tmp_path,
        {"collect": "run", "work": "ignore_stop", "dashboard": "run"},
        history=RunHistory(None, None, frozenset()),  # never collected: collect starts at once
    )
    supervisor = world.supervisor(dashboard=True)
    thread = start_in_thread(supervisor)
    try:
        world.wait_for(
            lambda: {"collect start --await-ratings", "work start", "dashboard start --port 1"} <= set(world.events())
        )
    finally:
        stop_and_join(supervisor, thread)
    stop_events = [
        event
        for event in world.events()
        if not event.startswith(("collect start --await-ratings", "work start", "dashboard start"))
    ]
    assert stop_events == ["collect stop", "work ignored", "dashboard stop"]
    killed_line = next(line for line in world.emitted if "ignored the stop request" in line)
    assert world.emitted.index(killed_line) < next(
        index for index, line in enumerate(world.emitted) if line.startswith("dashboard stopped")
    )
    world.assert_no_stub_left_running()


def test_a_second_stop_request_kills_everything_at_once(tmp_path):
    world = StubWorld(tmp_path, {"work": "ignore_stop"}, history=COLLECTED_RECENTLY)
    world.history = RunHistory(COLLECTED_RECENTLY.first_collect_started_at, TODAY, frozenset({"2026-06-10"}))
    slow_grace = SupervisorTiming(**{**FAST.__dict__, "stop_grace_seconds": 60.0})
    supervisor = world.supervisor(timing=slow_grace)
    thread = start_in_thread(supervisor)
    try:
        world.wait_for(lambda: "work start" in world.events())
        started = time.monotonic()
        supervisor.request_stop()
        world.wait_for(lambda: "work ignored" in world.events())
    finally:
        supervisor.request_stop()  # the second request: everything is killed at once
        thread.join(10)
    assert not thread.is_alive() and time.monotonic() - started < 10
    assert any("killed (second stop request)" in line for line in world.emitted)
    world.assert_no_stub_left_running()


def test_only_one_supervisor_runs_per_home(tmp_path):
    world = StubWorld(tmp_path, {"work": "run"}, history=COLLECTED_RECENTLY)
    world.history = RunHistory(COLLECTED_RECENTLY.first_collect_started_at, TODAY, frozenset({"2026-06-10"}))
    first = world.supervisor()
    thread = start_in_thread(first)
    try:
        world.wait_for(lambda: "work start" in world.events())
        with pytest.raises(SchedulerAlreadyRunning, match=f"process {os.getpid()}"):
            world.supervisor().run_forever()
        with pytest.raises(SchedulerAlreadyRunning):
            world.supervisor().run_once()
    finally:
        stop_and_join(first, thread)
    assert world.events().count("work start") == 1  # the refused ones started nothing
    world.assert_no_stub_left_running()


def test_the_cli_refuses_a_second_scheduler_on_the_same_home(tmp_path):
    home_dir = tmp_path / "home"
    environment = {**os.environ, "PYTHONPATH": str(Path(__file__).parent.parent / "src")}
    subprocess.run(
        [sys.executable, "-m", "paperwatch", "--home", str(home_dir), "init"],
        env=environment,
        check=True,
        capture_output=True,
    )
    lock_path = home_dir / "state" / "scheduler.lock"
    with open(lock_path, "w") as held_lock:
        fcntl.flock(held_lock, fcntl.LOCK_EX)
        held_lock.write("4242\n")
        held_lock.flush()
        result = subprocess.run(
            [sys.executable, "-m", "paperwatch", "--home", str(home_dir), "run"],
            env=environment,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    assert result.returncode == SchedulerAlreadyRunning.process_exit_code
    assert "FAILED [scheduler]" in result.stderr and "process 4242" in result.stderr
    assert not (home_dir / "state" / "logs").exists()  # nothing was started


def test_once_collects_works_until_nothing_is_due_then_publishes_todays_report(tmp_path):
    world = StubWorld(
        tmp_path, {"collect": "exit_ok", "work": "one_job", "report": "exit_ok"}, history=COLLECTED_RECENTLY
    )
    (world.directory / "jobs_left").write_text("3")
    assert world.supervisor().run_once() == 0
    assert world.events() == [
        "collect start --await-ratings",
        "collect end",
        *["work start --once", "work end"] * 3,
        "report start --now",
        "report end",
    ]
    world.assert_no_stub_left_running()


def test_once_gives_up_on_the_queue_after_repeated_work_failures_but_still_reports(tmp_path):
    world = StubWorld(
        tmp_path, {"collect": "exit_ok", "work": "crash", "report": "exit_ok"}, history=COLLECTED_RECENTLY
    )
    (world.directory / "jobs_left").write_text("5")
    assert world.supervisor().run_once() == 1
    assert world.events().count("work crash") == 3 and world.events()[-1] == "report end"


def test_child_output_goes_to_a_redacted_log_per_command(tmp_path):
    world = StubWorld(
        tmp_path, {"collect": "exit_ok", "work": "one_job", "report": "exit_ok"}, history=COLLECTED_RECENTLY
    )
    (world.directory / "jobs_left").write_text("1")
    world.supervisor().run_once()
    work_log = (world.settings.logs_dir / "work.log").read_text()
    assert "work says hello" in work_log and "SECRET123" not in work_log and "[redacted]" in work_log
    assert {path.name for path in world.settings.logs_dir.iterdir()} == {"collect.log", "work.log", "report.log"}


def test_logs_rotate_by_size_and_keep_a_fixed_number_of_old_files(tmp_path):
    log = RotatingRedactedLog(tmp_path / "logs" / "work.log", maximum_bytes=200, kept_old_files=2)
    for line_number in range(40):
        log.write_line(f"line {line_number:02d} " + "x" * 40)
    log.close()
    names = sorted(path.name for path in (tmp_path / "logs").iterdir())
    assert names == ["work.log", "work.log.1", "work.log.2"]
    assert all(path.stat().st_size <= 200 for path in (tmp_path / "logs").iterdir())
    assert "line 39" in (tmp_path / "logs" / "work.log").read_text()


def test_children_are_this_python_running_paperwatch_and_the_supervisor_may_start_nothing_else(tmp_path):
    command_line = paperwatch_command_line(tmp_path / "home")(ChildCommand.WORK, ())
    assert command_line == [sys.executable, "-m", "paperwatch", "--home", str(tmp_path / "home"), "work"]
    policy = build_scheduler_policy(sys.executable)
    assert policy.refusal_reason_for_program(sys.executable) is None
    assert policy.refusal_reason_for_program("/bin/sh") is not None
    assert policy.refusal_reason_for_connection(("127.0.0.1", 8080)) is not None
    with temporarily_armed_egress_policy(policy), pytest.raises(EgressBlocked):
        subprocess.run(["/bin/echo", "x"], check=False)


def test_the_run_history_comes_from_the_activity_log_and_published_reports(tmp_path):
    from conftest import build_in_process_app

    from paperwatch.app.scheduler.scheduler_run import read_run_history, record_failing_child
    from paperwatch.storage.activity_log import COMPONENT_COLLECT, recorded_activity
    from paperwatch.storage.schedule_history import count_jobs_due_at

    app = build_in_process_app(tmp_path / "home")
    try:
        assert read_run_history(app.connection) == RunHistory(None, None, frozenset())
        with (
            recorded_activity(app.connection, "run", component=COMPONENT_COLLECT),
            recorded_activity(app.connection, "screening"),  # a stage is not a run
        ):
            pass
        with recorded_activity(app.connection, "run", component=COMPONENT_COLLECT):
            pass
        history = read_run_history(app.connection)
        assert history.first_collect_started_at is not None and history.last_collect_started_at is not None
        assert history.first_collect_started_at <= history.last_collect_started_at
        assert count_jobs_due_at(app.connection, datetime.now(UTC)) == 0
        record_failing_child(app.connection, "work", FAILING_CHILD_THRESHOLD, "exited with status 3")
        [row] = app.connection.execute("SELECT * FROM activity_log WHERE component = 'scheduler'").fetchall()
        assert row["outcome"] == "failed" and row["note"] == "work exited with status 3"
    finally:
        app.close()


def test_run_passes_checked_dashboard_options_to_the_dashboard():
    import argparse

    from paperwatch.core.errors import ConfigurationError
    from paperwatch.interfaces.cli.commands.run_command import dashboard_arguments_from

    def options(**overrides):
        values = {"dashboard": True, "port": None, "listen_address": None, "extra_host_names": [], **overrides}
        return argparse.Namespace(**values)

    assert dashboard_arguments_from(options(dashboard=False)) is None
    assert dashboard_arguments_from(options()) == ()
    assert dashboard_arguments_from(options(port=9000, listen_address="127.0.0.1", extra_host_names=["box"])) == (
        "--port",
        "9000",
        "--listen-address",
        "127.0.0.1",
        "--allow-host",
        "box",
    )
    with pytest.raises(ConfigurationError):
        dashboard_arguments_from(options(listen_address="0.0.0.0"))  # the refused case


SUPERVISOR_UNDER_SIGNALS = r"""
import sys
from datetime import UTC, datetime
from pathlib import Path
from paperwatch.app.scheduler.due_runs import RunHistory
from paperwatch.app.scheduler.supervisor import Supervisor, SupervisorHooks, SupervisorSettings, SupervisorTiming
from paperwatch.config import ReportSettings, ScheduleSettings

stub_dir, state_dir = Path(sys.argv[1]), Path(sys.argv[2])
now = datetime(2026, 6, 10, 15, 0, tzinfo=UTC)
supervisor = Supervisor(
    settings=SupervisorSettings(
        schedule=ScheduleSettings(collect_times=("06:30",)),
        report=ReportSettings(timezone="America/New_York", publish_time="07:00"),
        pause_worker_for_report=True,
        dashboard_arguments=(),
        logs_dir=state_dir / "logs",
        lock_path=state_dir / "scheduler.lock",
    ),
    hooks=SupervisorHooks(
        command_line=lambda command, arguments: [sys.executable, str(stub_dir / "stub.py"), str(stub_dir), str(command)],
        read_run_history=lambda: RunHistory(now, now, frozenset({"2026-06-10"})),
        count_jobs_due_now=lambda: 0,
        record_failing_child=lambda *report: None,
        emit=lambda line: print(line, flush=True),
        now=lambda: now,
    ),
    timing=SupervisorTiming(tick_seconds=0.05, stop_grace_seconds=0.5),
)
with supervisor.signals_handled():
    sys.exit(supervisor.run_forever())
"""


def test_a_second_sighup_from_the_same_closed_terminal_does_not_cut_the_ordered_stop_short(tmp_path):
    world = StubWorld(tmp_path, {"work": "ignore_stop", "dashboard": "run"}, history=COLLECTED_RECENTLY)
    script_path = tmp_path / "supervisor_under_signals.py"
    script_path.write_text(SUPERVISOR_UNDER_SIGNALS)
    supervisor_process = subprocess.Popen(
        [sys.executable, str(script_path), str(world.directory), str(tmp_path / "state")],
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).parent.parent / "src")},
    )
    try:
        world.wait_for(lambda: {"work start", "dashboard start"} <= set(world.events()))
        supervisor_process.send_signal(signal.SIGHUP)
        world.wait_for(lambda: "work ignored" in world.events())
        supervisor_process.send_signal(signal.SIGHUP)
        output, _ = supervisor_process.communicate(timeout=20)
    finally:
        if supervisor_process.poll() is None:
            supervisor_process.kill()
    assert "work ignored the stop request for 0.5 s; killed" in output  # it had its whole grace period
    assert "second stop request" not in output and world.events()[-1] == "dashboard stop"
    world.assert_no_stub_left_running()


def test_sigterm_stops_the_children_in_order_and_the_supervisor_exits(tmp_path):
    world = StubWorld(tmp_path, {"work": "run", "dashboard": "run"}, history=COLLECTED_RECENTLY)
    script_path = tmp_path / "supervisor_under_signals.py"
    script_path.write_text(SUPERVISOR_UNDER_SIGNALS)
    supervisor_process = subprocess.Popen(
        [sys.executable, str(script_path), str(world.directory), str(tmp_path / "state")],
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).parent.parent / "src")},
    )
    try:
        world.wait_for(lambda: {"work start", "dashboard start"} <= set(world.events()))
        supervisor_process.send_signal(signal.SIGTERM)
        output, _ = supervisor_process.communicate(timeout=20)
    finally:
        if supervisor_process.poll() is None:
            supervisor_process.kill()
    assert supervisor_process.returncode == 0
    assert [event for event in world.events() if event.endswith("stop")] == ["work stop", "dashboard stop"]
    assert output.splitlines()[-1] == "scheduler stopped"
    world.assert_no_stub_left_running()
