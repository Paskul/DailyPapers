"""What needs the operator: `paperwatch status` and the dashboard name the same things, a home whose schedule somebody keeps
is told when a collection, a report or the worker is missing, and a home that is run by hand is told only when it last ran.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest
from conftest import EXAMPLE_TOPIC_TOML, apply_test_topics, build_in_process_app
from test_collection import test_clock  # noqa: F401  (pytest fixture)
from test_daily_report import add_reviewed_papers, app, publish  # noqa: F401  (pytest fixtures)
from test_dashboard_reports_pauses_and_alerts import api_request, pause, snapshot_at
from test_scheduler_supervisor import COLLECTED_RECENTLY, StubWorld

from paperwatch.app.context import supervisor_settings
from paperwatch.app.operator_alerts import find_operator_alerts
from paperwatch.app.scheduler import schedule_keeper
from paperwatch.app.scheduler.schedule_keeper import ScheduleKeeper, load_schedule_keeping
from paperwatch.app.scheduler.scheduler_run import build_supervisor, recorded_scheduler_run
from paperwatch.config.unit_names import DAILY_COLLECT_SERVICE
from paperwatch.core.clock import format_utc_timestamp, utc_now
from paperwatch.deployment.daily_schedule import SCOPE_USER, render_daily_units
from paperwatch.interfaces.cli.commands.status_command import run_status_command
from paperwatch.interfaces.dashboard.api_overview import build_overview
from paperwatch.interfaces.dashboard.api_status import build_status
from paperwatch.storage.activity_log import (
    COMPONENT_COLLECT,
    COMPONENT_WORKER,
    OUTCOME_STOPPED,
    STEP_DAILY_RUN,
    STEP_RUN_ONCE,
    prune_old_activity,
    recorded_activity,
)
from paperwatch.storage.database import write_transaction
from paperwatch.storage.process_liveness import claim_process_token

SECRET_ERROR = "HTTP 503 from https://api.example.org/works?search=private+phrase"
TOPIC_WITHOUT_SEEDS = """
[[topics]]
id = "empty-library"
zotero_collections = ["ABCD2345"]
"""
SCHEDULE_ALERTS = {"collect_overdue", "report_overdue", "readings_waiting"}


@pytest.fixture(autouse=True)
def no_timers_of_this_machine(monkeypatch, tmp_path):
    monkeypatch.setattr(schedule_keeper, "daily_unit_dirs", lambda: (tmp_path / "units",))


def collect(app) -> None:  # noqa: F811
    """What a collect run that worked leaves in the activity log."""
    with recorded_activity(app.connection, "run", component=COMPONENT_COLLECT):
        pass


def run_until_stopped(app, step: str = STEP_DAILY_RUN) -> None:  # noqa: F811
    """`paperwatch run` (or `run --once`) that collected once and was stopped."""
    with recorded_scheduler_run(app.connection, step) as run_record:
        collect(app)
        run_record.end_as(OUTCOME_STOPPED)


def alerts_by_kind(app, moment) -> dict:  # noqa: F811
    return {alert.kind: alert for alert in find_operator_alerts(app.connection, app.config, moment)}


def status_text(app, capsys) -> str:  # noqa: F811
    capsys.readouterr()
    assert run_status_command(app, argparse.Namespace(sections=[], show_everything=False)) == 0
    return capsys.readouterr().out


def queue_the_readings_again(app) -> None:  # noqa: F811
    with write_transaction(app.connection):
        app.connection.execute("UPDATE jobs SET status = 'queued' WHERE kind = 'review_paper'")


def test_status_and_the_dashboard_name_the_same_things(app, test_clock, capsys):  # noqa: F811
    add_reviewed_papers(app, 2, strong=True)
    run_until_stopped(app)
    queue_the_readings_again(app)
    test_clock.advance(days=21)
    now = test_clock()
    apply_test_topics(app.connection, EXAMPLE_TOPIC_TOML + TOPIC_WITHOUT_SEEDS)
    pause(app, "provider:arxiv", now + timedelta(minutes=30), 3, SECRET_ERROR)
    pause(app, "model:second", now + timedelta(minutes=30), 2, "connection refused")
    with write_transaction(app.connection):
        app.connection.execute(
            "UPDATE jobs SET status = 'failed', updated_at = ? WHERE rowid = (SELECT MIN(rowid) FROM jobs)",
            (format_utc_timestamp(now),),
        )

    alerts = build_overview(api_request(app, now), snapshot_at(app, now))["alerts"]
    assert {alert["kind"] for alert in alerts} == SCHEDULE_ALERTS | {
        "failed_jobs",
        "provider_paused",
        "model_paused",
        "topic_input_missing",
        "extractor_missing",
    }
    printed = status_text(app, capsys)
    for alert in alerts:
        if alert["kind"] == "extractor_missing":  # a working mode: `status` says it on a line of its own
            assert "Reading: in full only what arXiv has as HTML" in printed
        else:
            assert alert["message"] in printed
    assert "topic empty-library: " in printed and "connection refused" in printed
    severities = [alert["severity"] for alert in alerts]
    assert severities == sorted(severities)  # errors before warnings

    visitors_answer = repr(build_status(api_request(app, now), snapshot_at(app, now)))
    assert all(alert["message"] in visitors_answer for alert in alerts)
    assert "empty-library" not in visitors_answer and "connection refused" not in visitors_answer


def test_a_home_kept_by_run_is_told_what_is_missing_since_run_stopped(app, test_clock):  # noqa: F811
    add_reviewed_papers(app, 1, strong=True)
    run_until_stopped(app)
    publish(app, "2026-11-16", early=True)
    queue_the_readings_again(app)
    assert not SCHEDULE_ALERTS & set(alerts_by_kind(app, test_clock()))

    test_clock.advance(days=21)
    alerts = alerts_by_kind(app, test_clock())
    assert alerts["collect_overdue"].message == (
        "no papers were collected at 2026-12-07T05:30:00Z as planned; the last collection that worked started at "
        "2026-11-16T11:00:00Z"
    )
    assert alerts["report_overdue"].message == (
        "the report for 2026-12-06 was not published; the last one is for 2026-11-16"
    )
    assert alerts["readings_waiting"].message == (
        "1 job waits and no worker runs; the last job ended at 2026-11-16T11:00:00Z"
    )
    assert all(alerts[kind].severity == "error" for kind in SCHEDULE_ALERTS)
    next_steps = [alert.next_step for kind, alert in alerts.items() if kind in SCHEDULE_ALERTS and alert.next_step]
    assert len(next_steps) == 1, "one cure for all of them, said once"
    assert next_steps[0].startswith("start `paperwatch run` again (nothing keeps the schedule now)")


@pytest.mark.parametrize("last_use", ["never used", "by hand", "run --once", "run --once after run was stopped"])
def test_a_home_that_nothing_keeps_is_never_late_and_says_when_it_last_ran(
    app,  # noqa: F811
    test_clock,  # noqa: F811
    capsys,
    last_use,
):
    if last_use == "run --once after run was stopped":
        run_until_stopped(app)
    if last_use == "by hand":
        collect(app)
    elif last_use != "never used":
        run_until_stopped(app, STEP_RUN_ONCE)
    if last_use != "never used":
        add_reviewed_papers(app, 1, strong=True)
        queue_the_readings_again(app)
    test_clock.advance(days=21)
    assert not SCHEDULE_ALERTS & set(alerts_by_kind(app, test_clock()))
    last_run = snapshot_at(app, test_clock())["now"]["collector"]["last_run"]
    nobody_keeps_it = "Schedule: neither `paperwatch run` nor the daily timers keep it; "
    if last_use == "never used":
        assert nobody_keeps_it + "nothing was collected yet" in status_text(app, capsys)
        assert last_run is None
    else:
        assert nobody_keeps_it + "last collection 2026-11-16T11:00:00Z (21.0 d ago)" in status_text(app, capsys)
        assert last_run["start"] == "2026-11-16T11:00:00Z" and last_run["outcome"] == "ok"


def test_waiting_readings_are_told_only_when_no_worker_lives_and_the_report_does_not_explain_it(
    app,  # noqa: F811
    test_clock,  # noqa: F811
):
    claim_process_token(app.config.process_run_dir)
    with recorded_scheduler_run(app.connection, STEP_DAILY_RUN):
        collect(app)
        add_reviewed_papers(app, 1, strong=True)
        queue_the_readings_again(app)
        test_clock.advance(minutes=45)  # the worker may be stopped this long while the report is written
        assert "readings_waiting" not in alerts_by_kind(app, test_clock())
        test_clock.advance(minutes=10)
        with recorded_activity(app.connection, "run", component=COMPONENT_WORKER):  # a worker of this live process
            assert "readings_waiting" not in alerts_by_kind(app, test_clock())
        alert = alerts_by_kind(app, test_clock())["readings_waiting"]
        assert alert.count == 1 and alert.next_step == "`state/logs/work.log` in the home says why"


def test_the_timers_of_this_home_are_a_promise_and_those_of_another_home_are_not(
    app,  # noqa: F811
    test_clock,  # noqa: F811
    tmp_path,
):
    unit_dir = tmp_path / "units"
    unit_dir.mkdir()
    units = render_daily_units(app.config, scope=SCOPE_USER, paperwatch_executable=Path("/opt/paperwatch"))
    for name, text in units.items():
        (unit_dir / name).write_text(text)
    collect(app)
    test_clock.advance(days=2)
    assert load_schedule_keeping(app.connection, app.config).keeper == ScheduleKeeper.TIMERS
    alert = alerts_by_kind(app, test_clock())["collect_overdue"]
    assert alert.next_step == "`journalctl --user -u paperwatch-collect.service` says why"

    service_path = unit_dir / DAILY_COLLECT_SERVICE
    service_path.write_text(service_path.read_text().replace(str(app.config.home_dir), "/srv/another-home"))
    assert load_schedule_keeping(app.connection, app.config).keeper == ScheduleKeeper.NOBODY
    assert not SCHEDULE_ALERTS & set(alerts_by_kind(app, test_clock()))


def test_run_keeps_one_row_open_while_it_lives_and_pruning_never_takes_the_last_one(app, test_clock):  # noqa: F811
    claim_process_token(app.config.process_run_dir)
    while_it_ran = []

    def look_and_stop(_event: str) -> None:
        while_it_ran.append(load_schedule_keeping(app.connection, app.config))
        supervisor.request_stop()

    supervisor = build_supervisor(
        supervisor_settings(app.config, dashboard_arguments=None),
        app.connection,
        home_dir=app.config.home_dir,
        emit=look_and_stop,
    )
    supervisor.run_forever()
    assert while_it_ran[0].keeper == ScheduleKeeper.RUN
    assert while_it_ran[0].describe() == "kept by `paperwatch run` since 2026-11-16T11:00:00Z"
    after = load_schedule_keeping(app.connection, app.config)
    assert after.keeper == ScheduleKeeper.NOBODY and after.owner_counts_on_it
    assert after.describe() == "nothing runs on its own since `paperwatch run` ended at 2026-11-16T11:00:00Z"

    collect(app)
    test_clock.advance(days=40)
    assert prune_old_activity(app.connection) > 0
    assert load_schedule_keeping(app.connection, app.config).owner_counts_on_it


RUN_WITH_STUB_COMMANDS = """
import dataclasses, sys
from pathlib import Path
from paperwatch.app.context import supervisor_settings
from paperwatch.app.scheduler.scheduler_run import build_supervisor
from paperwatch.config import load_app_config
from paperwatch.storage.database import open_initialized_database
from paperwatch.storage.process_liveness import claim_process_token

home_dir, stub_dir = Path(sys.argv[1]), Path(sys.argv[2])
app_config = load_app_config(home_dir)
claim_process_token(app_config.process_run_dir)
supervisor = build_supervisor(
    supervisor_settings(app_config, dashboard_arguments=None),
    open_initialized_database(app_config.database_path),
    home_dir=home_dir,
    emit=lambda line: None,
)
supervisor.hooks = dataclasses.replace(
    supervisor.hooks,
    command_line=lambda command, arguments: [sys.executable, str(stub_dir / "stub.py"), str(stub_dir), str(command)],
)
supervisor.run_forever()
"""


def test_the_plan_says_that_run_keeps_the_schedule_until_run_is_killed_and_then_an_alert_does(tmp_path, capsys):
    app = build_in_process_app(tmp_path / "home")  # noqa: F811
    world = StubWorld(tmp_path, {"work": "run"}, history=COLLECTED_RECENTLY)
    script_path = tmp_path / "run_with_stub_commands.py"
    script_path.write_text(RUN_WITH_STUB_COMMANDS)
    run_process = subprocess.Popen(
        [sys.executable, str(script_path), str(app.config.home_dir), str(world.directory)],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).parent.parent / "src")},
    )
    try:
        world.wait_for(lambda: "work start" in world.events())
        plan = snapshot_at(app, utc_now())["plan"]
        assert plan["schedule_source"] == "run" and plan["moments"]
        assert all(moment["installed"] and moment["source"] == "run" for moment in plan["moments"])
        assert "Schedule: kept by `paperwatch run` since " in status_text(app, capsys)
        assert "run_gone" not in alerts_by_kind(app, utc_now())

        run_process.send_signal(signal.SIGKILL)  # nothing of it can say goodbye
        run_process.wait(10)
        plan = snapshot_at(app, utc_now())["plan"]
        assert plan["schedule_source"] == "none" and not any(moment["installed"] for moment in plan["moments"])
        alert = alerts_by_kind(app, utc_now())["run_gone"]
        assert alert.severity == "error" and "ended without being stopped" in alert.message
        assert alert.message in status_text(app, capsys)
    finally:
        run_process.kill()
        run_process.wait(10)
        world.kill_stubs_left_running()  # its commands outlived it
        app.close()


def test_a_run_that_failed_is_told_with_its_error_until_the_schedule_runs_again(app, test_clock):  # noqa: F811
    with pytest.raises(OSError), recorded_scheduler_run(app.connection, STEP_DAILY_RUN):
        raise OSError("No space left on device")
    alert = alerts_by_kind(app, test_clock())["run_gone"]
    assert alert.message == "paperwatch run, started at 2026-11-16T11:00:00Z, failed at 2026-11-16T11:00:00Z"
    assert alert.last_error == "OSError: No space left on device"  # for the operator only: not in the message
    test_clock.advance(minutes=1)
    run_until_stopped(app)
    assert "run_gone" not in alerts_by_kind(app, test_clock())
