"""What needs the operator: `paperwatch status` and the dashboard name the same things, a home whose schedule somebody keeps
is told when a collection, a report or the worker is missing, and a home that is run by hand is told only when it last ran.
"""

from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path

import pytest
from conftest import EXAMPLE_TOPIC_TOML, apply_test_topics
from test_collection import test_clock  # noqa: F401  (pytest fixture)
from test_daily_report import add_reviewed_papers, app, publish  # noqa: F401  (pytest fixtures)
from test_dashboard_reports_pauses_and_alerts import api_request, pause, snapshot_at

from paperwatch.app.context import supervisor_settings
from paperwatch.app.operator_alerts import find_operator_alerts
from paperwatch.app.scheduler import schedule_keeper
from paperwatch.app.scheduler.schedule_keeper import ScheduleKeeper, load_schedule_keeping
from paperwatch.app.scheduler.scheduler_run import build_supervisor, recorded_scheduler_run
from paperwatch.config.unit_names import DAILY_COLLECT_SERVICE
from paperwatch.core.clock import format_utc_timestamp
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
            assert "Reading: from abstracts only" in printed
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
    for kind in SCHEDULE_ALERTS:
        assert alerts[kind].severity == "error"
        assert alerts[kind].next_step == "nothing keeps the schedule any more: start `paperwatch run` again"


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
    if last_use == "never used":
        assert "Schedule: nothing runs on its own; nothing was collected yet" in status_text(app, capsys)
        assert last_run is None
    else:
        assert "Schedule: nothing runs on its own; last collection 2026-11-16T11:00:00Z (21.0 d ago)" in status_text(
            app, capsys
        )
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
