"""`paperwatch run` does not wait for ever for a collect or a report that hangs: it is stopped at its time limit, and the
usual retry follows. Real child processes; the supervisor's stopwatch jumps ahead, so no test waits for a limit."""

from __future__ import annotations

import dataclasses
import threading
import time
from datetime import timedelta

from test_scheduler_supervisor import COLLECTED_RECENTLY, TODAY, StubWorld, start_in_thread, stop_and_join

from paperwatch.app.scheduler.due_runs import RunHistory
from paperwatch.app.scheduler.supervisor import Supervisor
from paperwatch.app.scheduler.time_limits import COLLECT_TIME_LIMIT, report_time_limit
from paperwatch.config import ReportSettings

MANY_TICKS_SECONDS = 0.3


class Stopwatch:
    """time.monotonic() plus the time a test skipped."""

    def __init__(self) -> None:
        self.skipped = timedelta()

    def seconds(self) -> float:
        return time.monotonic() + self.skipped.total_seconds()


def supervisor_with_stopwatch(world: StubWorld) -> tuple[Supervisor, Stopwatch]:
    supervisor, stopwatch = world.supervisor(), Stopwatch()
    supervisor.hooks = dataclasses.replace(supervisor.hooks, monotonic=stopwatch.seconds)
    return supervisor, stopwatch


def test_a_collect_that_hangs_is_stopped_at_its_limit_and_tried_again_while_the_worker_goes_on(tmp_path):
    world = StubWorld(tmp_path, {"collect": "run", "work": "run"}, history=RunHistory(None, None, frozenset()))
    supervisor, stopwatch = supervisor_with_stopwatch(world)
    thread = start_in_thread(supervisor)
    try:
        world.wait_for(lambda: {"collect start --await-ratings", "work start"} <= set(world.events()))
        stopwatch.skipped = COLLECT_TIME_LIMIT - timedelta(minutes=1)
        time.sleep(MANY_TICKS_SECONDS)
        assert "collect stop" not in world.events()
        stopwatch.skipped = COLLECT_TIME_LIMIT
        world.wait_for(lambda: world.events().count("collect start --await-ratings") == 2)
        assert "work stop" not in world.events()
    finally:
        stop_and_join(supervisor, thread)
    assert "collect was stopped at its time limit; next start in 0.1 s" in world.emitted
    assert "collect runs longer than 120 minutes; stopping it" in (world.settings.logs_dir / "collect.log").read_text()
    world.assert_no_stub_left_running()


def test_a_report_may_use_the_writers_whole_deadline_for_each_report_it_has_to_write(tmp_path):
    world = StubWorld(tmp_path, {"work": "run", "report": "ignore_stop"}, history=COLLECTED_RECENTLY)
    world.history = dataclasses.replace(
        COLLECTED_RECENTLY, last_collect_started_at=TODAY, unfinished_report_dates=frozenset({"2026-06-08"})
    )
    supervisor, stopwatch = supervisor_with_stopwatch(world)
    thread = start_in_thread(supervisor)
    try:
        world.wait_for(lambda: "report start" in world.events())
        stopwatch.skipped = timedelta(minutes=79)  # an older report and today's: 30 minutes each for the writer
        time.sleep(MANY_TICKS_SECONDS)
        assert "report ignored" not in world.events()
        stopwatch.skipped = timedelta(minutes=80)
        world.wait_for(lambda: world.events().count("report start") == 2)  # killed after the grace period
    finally:
        stop_and_join(supervisor, thread)
    assert any(line.startswith("report was stopped at its time limit; next start in") for line in world.emitted)
    world.assert_no_stub_left_running()


def test_once_goes_on_after_a_collect_that_hangs_and_ends_as_failed(tmp_path):
    world = StubWorld(tmp_path, {"collect": "run", "report": "exit_ok"}, history=COLLECTED_RECENTLY)
    (world.directory / "jobs_left").write_text("0")
    supervisor, stopwatch = supervisor_with_stopwatch(world)
    statuses: list[int] = []
    thread = threading.Thread(target=lambda: statuses.append(supervisor.run_once()), daemon=True)
    thread.start()
    try:
        world.wait_for(lambda: "collect start --await-ratings" in world.events())
        stopwatch.skipped = COLLECT_TIME_LIMIT
        world.wait_for(lambda: "report end" in world.events())
    finally:
        thread.join(1)
        supervisor.request_stop()
        thread.join(15)
    assert statuses == [1]  # although the collect exited with status 0 when it was stopped
    assert world.events()[-2:] == ["report start --now", "report end"]
    world.assert_no_stub_left_running()


def test_the_limit_of_a_report_follows_the_writers_deadline():
    assert report_time_limit(ReportSettings()) == timedelta(minutes=50)
    assert report_time_limit(ReportSettings(writer_deadline_minutes=90)) > timedelta(minutes=90)
    assert report_time_limit(ReportSettings(), 3) == timedelta(minutes=110)
