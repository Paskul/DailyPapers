"""`paperwatch run` and the terminal it was started in: closing the terminal stops the commands, unless `nohup` started it.

The real `run` command runs in a process of its own, on a real pseudo-terminal, with stub commands as its children.
"""

from __future__ import annotations

import os
import pty
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from conftest import build_in_process_app
from test_scheduler_supervisor import COLLECTED_RECENTLY, StubWorld

from paperwatch.storage.activity_log import OUTCOME_STOPPED, STEP_DAILY_RUN

RUN_COMMAND_WITH_STUBS = """
import sys
from paperwatch.app.scheduler import scheduler_run
from paperwatch.interfaces.cli.main import main

home_dir, stub_dir = sys.argv[1:3]
scheduler_run.paperwatch_command_line = lambda _home_dir: (
    lambda command, arguments: [sys.executable, f"{stub_dir}/stub.py", stub_dir, str(command)]
)
sys.exit(main(["--home", home_dir, "run", "--dashboard"]))
"""
# Makes the terminal whose descriptor it gets the terminal of a new session, as a terminal window does for its shell.
ON_THE_TERMINAL = (
    "import os, sys; os.login_tty(int(sys.argv[1])); os.execv(sys.executable, [sys.executable, *sys.argv[2:]])"
)


@pytest.fixture
def world(tmp_path):
    stub_world = StubWorld(tmp_path, {"work": "run", "dashboard": "run"}, history=COLLECTED_RECENTLY)
    yield stub_world
    stub_world.assert_no_stub_left_running()


@pytest.fixture
def app(tmp_path):
    test_app = build_in_process_app(tmp_path / "home")
    yield test_app
    test_app.close()


def run_arguments(tmp_path: Path, home_dir: Path, world: StubWorld) -> list[str]:
    script_path = tmp_path / "run_command_with_stubs.py"
    script_path.write_text(RUN_COMMAND_WITH_STUBS)
    return [str(script_path), str(home_dir), str(world.directory)]


def environment() -> dict[str, str]:
    return {**os.environ, "PYTHONPATH": str(Path(__file__).parent.parent / "src")}


def both_commands_run(world: StubWorld) -> bool:
    return {"work start", "dashboard start"} <= set(world.events())


def stop_events(world: StubWorld) -> list[str]:
    return [event for event in world.events() if event.endswith("stop")]


def test_closing_the_terminal_stops_the_commands_in_order(tmp_path, app, world):
    our_end, terminal = pty.openpty()
    run_process = subprocess.Popen(
        [sys.executable, "-c", ON_THE_TERMINAL, str(terminal), *run_arguments(tmp_path, app.config.home_dir, world)],
        pass_fds=(terminal,),
        env=environment(),
    )
    os.close(terminal)
    try:
        world.wait_for(lambda: both_commands_run(world))
        os.close(our_end)  # the window is closed: the terminal is gone, and nothing can be printed any more
        run_process.wait(20)
    finally:
        if run_process.poll() is None:
            run_process.terminate()
            run_process.wait(20)
    assert stop_events(world) == ["work stop", "dashboard stop"]
    [row] = app.connection.execute("SELECT outcome FROM activity_log WHERE step = ?", (STEP_DAILY_RUN,)).fetchall()
    assert row["outcome"] == OUTCOME_STOPPED


def test_a_run_started_with_nohup_goes_on_when_the_terminal_closes(tmp_path, app, world):
    run_process = subprocess.Popen(
        ["nohup", sys.executable, *run_arguments(tmp_path, app.config.home_dir, world)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=environment(),
    )
    try:
        world.wait_for(lambda: both_commands_run(world))
        run_process.send_signal(signal.SIGHUP)
        time.sleep(0.5)
        assert run_process.poll() is None and stop_events(world) == []
    finally:
        run_process.terminate()
        run_process.wait(20)
    assert stop_events(world) == ["work stop", "dashboard stop"]
