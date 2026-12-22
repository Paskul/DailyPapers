"""Abstract triage under the scheduler: ratings that arrive after a collect started make a collect without searches
due (at most every FOLLOW_UP_COLLECT_SPACING), and `run --once` runs collect, the rating jobs, collect without
searches, the remaining work, then the report."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

from test_scheduler_due_runs import NEW_YORK_REPORT, history, utc
from test_scheduler_supervisor import COLLECTED_RECENTLY, FAST, StubWorld

from paperwatch.app.scheduler.due_runs import FOLLOW_UP_COLLECT_LONGEST_WAIT, FOLLOW_UP_COLLECT_SPACING, find_due_runs
from paperwatch.app.scheduler.supervisor import ONCE_MODE_WORK_FAILURE_LIMIT, Supervisor
from paperwatch.config import ScheduleSettings

SCHEDULE = ScheduleSettings(collect_times=("06:30",))  # New York summer: 10:30 UTC


def test_ratings_after_the_last_collect_make_a_collect_without_searches_due_once_the_spacing_has_passed():
    collected = utc(2026, 6, 10, 10, 30, 5)
    rated = collected + timedelta(minutes=2)
    after_ratings = replace(history(last_collect=collected, published={"2026-06-10"}), last_triage_finished_at=rated)
    too_soon = collected + FOLLOW_UP_COLLECT_SPACING - timedelta(seconds=1)
    assert not find_due_runs(SCHEDULE, NEW_YORK_REPORT, too_soon, after_ratings).follow_up_collect_due
    due = find_due_runs(SCHEDULE, NEW_YORK_REPORT, collected + FOLLOW_UP_COLLECT_SPACING, after_ratings)
    assert due.follow_up_collect_due and not due.collect_due
    followed_up = replace(after_ratings, last_collect_started_at=collected + FOLLOW_UP_COLLECT_SPACING)
    assert not find_due_runs(SCHEDULE, NEW_YORK_REPORT, utc(2026, 6, 10, 12, 0), followed_up).follow_up_collect_due


def test_ratings_that_arrive_when_the_days_reading_slots_are_used_up_wait_for_the_scheduled_collect():
    collected = utc(2026, 6, 10, 10, 30, 5)
    slots_used_up = replace(
        history(last_collect=collected, published={"2026-06-10"}),
        last_triage_finished_at=collected + timedelta(minutes=2),
        reading_slots_used_up_at=collected + timedelta(minutes=1),
    )
    assert not find_due_runs(SCHEDULE, NEW_YORK_REPORT, utc(2026, 6, 10, 12, 0), slots_used_up).follow_up_collect_due
    assert find_due_runs(SCHEDULE, NEW_YORK_REPORT, utc(2026, 6, 11, 10, 31), slots_used_up).collect_due


def test_ratings_that_arrive_after_midnight_get_the_new_days_slots_at_once():
    late_schedule = ScheduleSettings(collect_times=("23:50",))  # New York summer: 03:50 UTC
    collected = utc(2026, 6, 10, 3, 50, 5)
    rated_past_midnight = replace(
        history(last_collect=collected, published={"2026-06-09"}),
        last_triage_finished_at=utc(2026, 6, 10, 4, 2),
        reading_slots_used_up_at=collected + timedelta(minutes=1),
    )
    now = utc(2026, 6, 10, 4, 3)
    assert find_due_runs(late_schedule, NEW_YORK_REPORT, now, rated_past_midnight).follow_up_collect_due


def test_ratings_from_before_the_last_collect_make_nothing_due_and_a_scheduled_collect_wins():
    collected = utc(2026, 6, 10, 10, 30, 5)
    old_ratings = replace(
        history(last_collect=collected, published={"2026-06-10"}), last_triage_finished_at=collected - timedelta(1)
    )
    assert not find_due_runs(SCHEDULE, NEW_YORK_REPORT, utc(2026, 6, 10, 12, 0), old_ratings).follow_up_collect_due
    yesterday = utc(2026, 6, 9, 10, 30, 5)
    both = replace(history(last_collect=yesterday), last_triage_finished_at=yesterday + timedelta(hours=1))
    due = find_due_runs(SCHEDULE, NEW_YORK_REPORT, utc(2026, 6, 10, 12, 0), both)
    assert due.collect_due and not due.follow_up_collect_due  # the scheduled collect (with searches) covers it


def test_once_rates_then_collects_without_searches_then_works_then_reports(tmp_path):
    world = StubWorld(
        tmp_path, {"collect": "exit_ok", "work": "one_job", "report": "exit_ok"}, history=COLLECTED_RECENTLY
    )
    jobs_left = world.directory / "jobs_left"
    jobs_left.write_text("3")  # two rating jobs, then one reading
    plain = world.supervisor()
    hooks = replace(
        plain.hooks,
        count_triage_jobs_due_now=lambda: max(0, int(jobs_left.read_text()) - 1),
        triage_finished_after=lambda moment: True,
    )
    assert Supervisor(settings=plain.settings, hooks=hooks, timing=FAST).run_once() == 0
    assert world.events() == [
        "collect start --await-ratings",
        "collect end",
        *["work start --once", "work end"] * 2,
        "collect start --skip-searches",
        "collect end",
        "work start --once",
        "work end",
        "report start --now",
        "report end",
    ]
    world.assert_no_stub_left_running()


def test_once_without_ratings_collects_only_once(tmp_path):
    world = StubWorld(
        tmp_path, {"collect": "exit_ok", "work": "one_job", "report": "exit_ok"}, history=COLLECTED_RECENTLY
    )
    (world.directory / "jobs_left").write_text("1")
    assert world.supervisor().run_once() == 0
    assert world.events().count("collect start --await-ratings") == 1


def test_a_collect_that_kept_slots_open_gets_its_follow_up_within_the_longest_wait_even_without_ratings():
    collected = utc(2026, 6, 10, 10, 30, 5)
    kept_open = replace(
        history(last_collect=collected, published={"2026-06-10"}),
        slots_awaiting_ratings_since=collected + timedelta(minutes=3),  # its promotion ran after it started
    )
    too_soon = collected + FOLLOW_UP_COLLECT_LONGEST_WAIT - timedelta(seconds=1)
    assert not find_due_runs(SCHEDULE, NEW_YORK_REPORT, too_soon, kept_open).follow_up_collect_due
    due = find_due_runs(SCHEDULE, NEW_YORK_REPORT, collected + FOLLOW_UP_COLLECT_LONGEST_WAIT, kept_open)
    assert due.follow_up_collect_due and not due.collect_due


def test_slots_kept_open_make_nothing_due_once_a_later_collect_started_or_when_none_are_open():
    collected = utc(2026, 6, 10, 10, 30, 5)
    later = collected + FOLLOW_UP_COLLECT_LONGEST_WAIT * 2
    followed_up = replace(
        history(last_collect=collected + timedelta(minutes=10), published={"2026-06-10"}),
        slots_awaiting_ratings_since=collected + timedelta(minutes=3),  # kept open by the collect before the last
    )
    assert not find_due_runs(SCHEDULE, NEW_YORK_REPORT, later, followed_up).follow_up_collect_due
    none_open = history(last_collect=collected, published={"2026-06-10"})
    assert not find_due_runs(SCHEDULE, NEW_YORK_REPORT, later, none_open).follow_up_collect_due
    yesterday = utc(2026, 6, 9, 10, 30, 5)
    kept_open_yesterday = replace(
        history(last_collect=yesterday), slots_awaiting_ratings_since=yesterday + timedelta(minutes=3)
    )
    due = find_due_runs(SCHEDULE, NEW_YORK_REPORT, utc(2026, 6, 10, 12, 0), kept_open_yesterday)
    assert due.collect_due and not due.follow_up_collect_due  # the scheduled collect (with searches) covers it


def once_with(world: StubWorld, **hook_overrides) -> list[str]:
    plain = world.supervisor()
    Supervisor(settings=plain.settings, hooks=replace(plain.hooks, **hook_overrides), timing=FAST).run_once()
    world.assert_no_stub_left_running()
    return world.events()


def test_once_promotes_from_the_ratings_that_exist_when_the_rating_step_failed(tmp_path):
    world = StubWorld(
        tmp_path, {"collect": "exit_ok", "work": "crash", "report": "exit_ok"}, history=COLLECTED_RECENTLY
    )
    (world.directory / "jobs_left").write_text("0")
    events = once_with(world, count_triage_jobs_due_now=lambda: 1)  # the rating job never succeeds
    assert events.count("work start --once") == ONCE_MODE_WORK_FAILURE_LIMIT
    assert events[-4:] == [
        "collect start --skip-searches",
        "collect end",
        "report start --now",
        "report end",
    ]


def test_once_runs_the_follow_up_when_slots_were_kept_open_though_no_rating_job_was_due(tmp_path):
    world = StubWorld(
        tmp_path, {"collect": "exit_ok", "work": "one_job", "report": "exit_ok"}, history=COLLECTED_RECENTLY
    )
    (world.directory / "jobs_left").write_text("0")
    events = once_with(world, slots_awaiting_ratings=lambda: True)
    assert events == [
        "collect start --await-ratings",
        "collect end",
        "collect start --skip-searches",
        "collect end",
        "report start --now",
        "report end",
    ]


def test_once_runs_no_follow_up_when_no_slot_was_kept_open_and_no_rating_was_due_or_finished(tmp_path):
    world = StubWorld(
        tmp_path, {"collect": "exit_ok", "work": "one_job", "report": "exit_ok"}, history=COLLECTED_RECENTLY
    )
    (world.directory / "jobs_left").write_text("0")
    events = once_with(
        world,
        count_triage_jobs_due_now=lambda: 0,
        slots_awaiting_ratings=lambda: False,
        triage_finished_after=lambda moment: False,
    )
    assert events == ["collect start --await-ratings", "collect end", "report start --now", "report end"]
