"""A report that was started and never published (a crash, a full disk, a power cut) is finished before a newer one.

Its papers are chosen when it starts, so a newer report that ran first would leave them out and nobody would ever see
them. Only a published report recommends. A report that fails every time is set aside after a few tries: the later
reports go on, and its papers may appear in them.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from datetime import UTC, datetime

import pytest
from test_collection import test_clock  # noqa: F401  (pytest fixture)
from test_daily_report import (
    FIRST_REPORT_DATE,
    HOURS_TO_PASS_THE_FIRST_CUTOFF,
    add_reviewed_papers,
    app,  # noqa: F401  (pytest fixture)
    count_ranked_entries,
    publish,
    reported_paper_ids,
)
from test_scheduler_supervisor import TODAY, StubWorld, start_in_thread, stop_and_join

from paperwatch.app import report_run
from paperwatch.app.scheduler.due_runs import RunHistory, find_due_runs
from paperwatch.app.scheduler.scheduler_run import read_run_history
from paperwatch.app.unfinished_reports import CATCH_UP_TRIES
from paperwatch.config import ReportSettings, ScheduleSettings
from paperwatch.core.clock import utc_now
from paperwatch.interfaces.cli.commands.report_command import run_report_command
from paperwatch.interfaces.cli.commands.status_command import run_status_command
from paperwatch.pipeline.reporting.report_schedule import resolve_report_timing
from paperwatch.pipeline.reporting.report_snapshot import load_frozen_report_snapshot
from paperwatch.pipeline.reporting.report_synthesis import write_report_synthesis
from paperwatch.storage.process_liveness import claim_process_token

SECOND_REPORT_DATE = "2026-11-17"


def report(app) -> int:  # noqa: F811
    """`paperwatch report`, as the schedule runs it: the latest due date."""
    return run_report_command(app, argparse.Namespace(report_date=None, publish_early=False))


def die_while_writing(*_arguments, **_options):
    raise KeyboardInterrupt("killed during the synthesis")


def crash_while_writing(app, monkeypatch) -> None:  # noqa: F811
    """Start the due report and die while its overview is written, as a killed process does."""
    with monkeypatch.context() as patched:
        patched.setattr(report_run, "write_report_synthesis", die_while_writing)
        with pytest.raises(KeyboardInterrupt):
            report(app)


def fail_to_write(monkeypatch, report_date: str) -> None:
    """From now on the report of this date fails every time; every other date works."""

    def write_unless_broken(app, report_settings, topics, snapshot, *arguments):  # noqa: F811
        if snapshot.report_date == report_date:
            raise OSError("no space left on device (test)")
        return write_report_synthesis(app, report_settings, topics, snapshot, *arguments)

    monkeypatch.setattr(report_run, "write_report_synthesis", write_unless_broken)


def report_statuses(app) -> dict[str, str]:  # noqa: F811
    return dict(app.connection.execute("SELECT report_date, status FROM reports").fetchall())


def test_an_unfinished_report_is_finished_before_the_next_one(app, test_clock, monkeypatch, capsys):  # noqa: F811
    paper_ids = add_reviewed_papers(app, 20, strong=True)
    test_clock.advance(hours=HOURS_TO_PASS_THE_FIRST_CUTOFF)
    crash_while_writing(app, monkeypatch)
    assert report_statuses(app) == {FIRST_REPORT_DATE: "writing"}

    test_clock.advance(days=1)
    capsys.readouterr()
    second_report = publish(app)  # `paperwatch report`, as the schedule runs it: the latest due date
    assert report_statuses(app) == {FIRST_REPORT_DATE: "published", SECOND_REPORT_DATE: "published"}
    first_report = (app.config.daily_reports_dir / f"{FIRST_REPORT_DATE}.md").read_text()
    assert count_ranked_entries(first_report) == 15 and count_ranked_entries(second_report) == 5
    reported = reported_paper_ids(app, FIRST_REPORT_DATE) + reported_paper_ids(app, SECOND_REPORT_DATE)
    assert sorted(reported) == sorted(paper_ids)
    assert f"Previous report: {FIRST_REPORT_DATE}, 24 h earlier" in second_report
    printed = capsys.readouterr().out
    assert (
        f"the report for {FIRST_REPORT_DATE} was started and never published (15 papers); finishing it first" in printed
    )
    assert printed.index(f"published report for {FIRST_REPORT_DATE} with 15 papers") < printed.index(
        f"published report for {SECOND_REPORT_DATE} with 5 papers"
    )


def test_several_unfinished_reports_are_finished_in_date_order(app, test_clock, monkeypatch, capsys):  # noqa: F811
    add_reviewed_papers(app, 1, strong=True)
    test_clock.advance(days=2, hours=HOURS_TO_PASS_THE_FIRST_CUTOFF)
    with monkeypatch.context() as patched:
        patched.setattr(report_run, "write_report_synthesis", die_while_writing)
        for report_date in (SECOND_REPORT_DATE, FIRST_REPORT_DATE):  # an older version left two behind
            timing = resolve_report_timing(app.config.report, utc_now(), report_date, publish_early=False)
            with pytest.raises(KeyboardInterrupt):
                report_run.publish_daily_report(app, timing)
    capsys.readouterr()
    publish(app)
    published = [line for line in capsys.readouterr().out.splitlines() if line.startswith("published report for")]
    assert [line.split()[3] for line in published] == [FIRST_REPORT_DATE, SECOND_REPORT_DATE, "2026-11-18"]


def test_a_report_that_fails_every_time_is_set_aside_and_its_papers_go_to_the_next_one(
    app,  # noqa: F811
    test_clock,  # noqa: F811
    monkeypatch,
    capsys,
):
    paper_ids = add_reviewed_papers(app, 2, strong=True)
    test_clock.advance(hours=HOURS_TO_PASS_THE_FIRST_CUTOFF)
    with monkeypatch.context() as broken:
        fail_to_write(broken, FIRST_REPORT_DATE)
        for _ in range(CATCH_UP_TRIES + 2):  # the retries of its own day do not count: no later report waits yet
            with pytest.raises(OSError, match="no space left"):
                report(app)
        test_clock.advance(days=1)
        for _ in range(CATCH_UP_TRIES):
            with pytest.raises(OSError, match="no space left"):
                report(app)
        capsys.readouterr()
        second_report = publish(app)  # the next try goes on without it
    assert report_statuses(app) == {FIRST_REPORT_DATE: "writing", SECOND_REPORT_DATE: "published"}
    assert sorted(reported_paper_ids(app, SECOND_REPORT_DATE)) == sorted(paper_ids)
    assert "· update ·" not in second_report and "Recommended on" not in second_report
    statistics = load_frozen_report_snapshot(app.connection, SECOND_REPORT_DATE).statistics
    assert statistics.previous_report_date is None  # nothing was published before: the window starts at the beginning
    assert statistics.reviews_completed_in_window == 2
    printed = capsys.readouterr().out
    assert f"{CATCH_UP_TRIES} more tries failed, so later reports go on without it" in printed
    assert f"`paperwatch report --date {FIRST_REPORT_DATE}` tries it again" in printed

    publish(app, FIRST_REPORT_DATE)  # asked for by name, it is always tried
    assert report_statuses(app)[FIRST_REPORT_DATE] == "published"


def test_a_correction_that_only_an_unpublished_report_carried_is_announced_by_the_next_one(
    app,  # noqa: F811
    test_clock,  # noqa: F811
    monkeypatch,
):
    [paper_id] = add_reviewed_papers(app, 1, strong=True)
    test_clock.advance(hours=HOURS_TO_PASS_THE_FIRST_CUTOFF)
    publish(app, FIRST_REPORT_DATE)
    app.connection.execute(
        "INSERT INTO paper_withdrawals (paper_id, notice_kind, reported_by_route, detected_at) "
        "VALUES (?, 'withdrawn', 'test', '2026-11-16T14:00:00Z')",
        (paper_id,),
    )
    test_clock.advance(days=1)
    fail_to_write(monkeypatch, SECOND_REPORT_DATE)
    with pytest.raises(OSError, match="no space left"):
        report(app)
    test_clock.advance(days=1)
    for _ in range(CATCH_UP_TRIES):
        with pytest.raises(OSError, match="no space left"):
            report(app)
    assert f"recommended on {FIRST_REPORT_DATE}" in publish(app)
    test_clock.advance(days=1)
    assert "## Corrections" not in publish(app)  # only once


def test_the_schedule_starts_the_report_for_an_older_unfinished_one():
    schedule, report_settings = ScheduleSettings(collect_times=("06:30",)), ReportSettings("America/New_York", "07:00")
    collected = datetime(2026, 6, 10, 14, 0, tzinfo=UTC)
    history = RunHistory(datetime(2026, 1, 1, tzinfo=UTC), collected, frozenset({"2026-06-10"}))
    assert not find_due_runs(schedule, report_settings, TODAY, history).report_due
    with_an_older_one = replace(history, unfinished_report_dates=frozenset({"2026-06-08"}))
    due = find_due_runs(schedule, report_settings, TODAY, with_an_older_one)
    assert due.report_due and due.unfinished_report_dates == frozenset({"2026-06-08"})


def test_run_starts_one_report_for_an_older_unfinished_one(tmp_path):
    history = RunHistory(
        datetime(2026, 1, 1, tzinfo=UTC),
        datetime(2026, 6, 10, 14, 0, tzinfo=UTC),
        frozenset({"2026-06-10"}),
        unfinished_report_dates=frozenset({"2026-06-08"}),  # still named by the history after the report has ended
    )
    world = StubWorld(tmp_path, {"work": "run", "report": "exit_ok"}, history=history, pause_worker=False)
    supervisor = world.supervisor()
    thread = start_in_thread(supervisor)
    try:
        world.wait_for(lambda: "report finished" in world.emitted)
        time.sleep(0.3)  # many supervision steps later
    finally:
        stop_and_join(supervisor, thread)
    assert world.events().count("report start") == 1
    world.assert_no_stub_left_running()


def test_the_run_history_names_an_unfinished_report_until_it_is_set_aside_or_written_by_a_live_process(
    app,  # noqa: F811
    test_clock,  # noqa: F811
    monkeypatch,
):
    add_reviewed_papers(app, 1, strong=True)
    test_clock.advance(hours=HOURS_TO_PASS_THE_FIRST_CUTOFF)
    crash_while_writing(app, monkeypatch)
    run_dir = app.config.process_run_dir
    assert read_run_history(app.connection, run_dir).unfinished_report_dates == {FIRST_REPORT_DATE}

    living_writer = claim_process_token(run_dir)
    app.connection.execute(
        "UPDATE activity_log SET finished_at = NULL, outcome = NULL, process_token = ? WHERE component = 'report'",
        (living_writer,),
    )
    assert read_run_history(app.connection, run_dir).unfinished_report_dates == frozenset()
    app.connection.execute("UPDATE activity_log SET process_token = 'ended' WHERE component = 'report'")
    assert read_run_history(app.connection, run_dir).unfinished_report_dates == {FIRST_REPORT_DATE}

    test_clock.advance(days=1)
    fail_to_write(monkeypatch, FIRST_REPORT_DATE)
    for _ in range(CATCH_UP_TRIES):
        with pytest.raises(OSError, match="no space left"):
            report(app)
    assert read_run_history(app.connection, run_dir).unfinished_report_dates == frozenset()


def test_status_names_an_unfinished_report(app, test_clock, monkeypatch, capsys):  # noqa: F811
    add_reviewed_papers(app, 2, strong=True)
    test_clock.advance(hours=HOURS_TO_PASS_THE_FIRST_CUTOFF)
    crash_while_writing(app, monkeypatch)
    capsys.readouterr()
    assert run_status_command(app, argparse.Namespace(sections=["report"], show_everything=False)) == 0
    printed = capsys.readouterr().out
    assert f"the report for {FIRST_REPORT_DATE} was started and never published (2 papers)" in printed
    assert "the next `paperwatch report` finishes it first" in printed
