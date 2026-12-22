"""The daily schedule as a pure function: what is due given the clock, the settings, and what already ran."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from paperwatch.app.scheduler.due_runs import REPORT_START_DELAY, RunHistory, find_due_runs, find_overdue_runs
from paperwatch.config import ReportSettings, ScheduleSettings

NEW_YORK_REPORT = ReportSettings(timezone="America/New_York", publish_time="07:00")
LONG_AGO = datetime(2026, 1, 1, tzinfo=UTC)


def history(*, last_collect=None, first_collect=LONG_AGO, published=()):
    return RunHistory(
        first_collect_started_at=first_collect if last_collect is not None else None,
        last_collect_started_at=last_collect,
        published_report_dates=frozenset(published),
    )


def utc(year: int, month: int, day: int, hour: int = 0, minute: int = 0, second: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, second, tzinfo=UTC)


def test_a_home_that_never_collected_collects_at_once_and_publishes_no_report_yet():
    schedule = ScheduleSettings(collect_times=("06:30",))
    due = find_due_runs(schedule, NEW_YORK_REPORT, utc(2026, 6, 10, 15, 0), history())
    assert due.collect_due and not due.report_due


def test_collect_is_due_at_each_collect_time_and_only_once():
    schedule = ScheduleSettings(collect_times=("06:30", "18:30"))  # New York summer: 10:30 and 22:30 UTC
    collected_at_morning_time = utc(2026, 6, 10, 10, 30, 5)
    after = history(last_collect=collected_at_morning_time, published={"2026-06-10"})
    assert not find_due_runs(schedule, NEW_YORK_REPORT, utc(2026, 6, 10, 22, 29, 59), after).collect_due
    assert find_due_runs(schedule, NEW_YORK_REPORT, utc(2026, 6, 10, 22, 30), after).collect_due
    after_evening = history(last_collect=utc(2026, 6, 10, 22, 30, 1), published={"2026-06-10"})
    assert not find_due_runs(schedule, NEW_YORK_REPORT, utc(2026, 6, 10, 23, 0), after_evening).collect_due


def test_collect_times_across_local_midnight():
    schedule = ScheduleSettings(collect_times=("23:50", "00:10"))  # New York summer: 03:50 and 04:10 UTC
    last_evening = history(last_collect=utc(2026, 6, 11, 3, 50, 2), published={"2026-06-10"})
    assert not find_due_runs(schedule, NEW_YORK_REPORT, utc(2026, 6, 11, 4, 9), last_evening).collect_due
    due = find_due_runs(schedule, NEW_YORK_REPORT, utc(2026, 6, 11, 4, 10), last_evening)
    assert due.collect_due
    assert find_due_runs(schedule, NEW_YORK_REPORT, utc(2026, 6, 11, 4, 0), last_evening).next_decision_at == utc(
        2026, 6, 11, 4, 10
    )


def test_missed_runs_while_the_machine_was_off_run_once():
    schedule = ScheduleSettings(collect_times=("00:30", "06:30", "12:30", "18:30"))
    three_days_off = history(last_collect=utc(2026, 6, 7, 10, 31), published={"2026-06-07"})
    due = find_due_runs(schedule, NEW_YORK_REPORT, utc(2026, 6, 10, 15, 0), three_days_off)
    assert due.collect_due and due.report_due
    assert due.report_date == "2026-06-10"  # the latest due report, not one per missed day
    caught_up = history(last_collect=utc(2026, 6, 10, 15, 0, 1), published={"2026-06-07", "2026-06-10"})
    assert not find_due_runs(schedule, NEW_YORK_REPORT, utc(2026, 6, 10, 15, 1), caught_up).report_due


def test_the_report_starts_just_after_its_cutoff_and_not_before():
    schedule = ScheduleSettings(collect_times=("06:30",))
    cutoff = utc(2026, 6, 10, 11, 0)  # 07:00 New York (EDT)
    ran = history(last_collect=utc(2026, 6, 10, 10, 30, 1), published={"2026-06-09"})
    before = find_due_runs(schedule, NEW_YORK_REPORT, cutoff + REPORT_START_DELAY - timedelta(seconds=1), ran)
    assert not before.report_due and before.next_decision_at == cutoff + REPORT_START_DELAY
    at_start = find_due_runs(schedule, NEW_YORK_REPORT, cutoff + REPORT_START_DELAY, ran)
    assert at_start.report_due and at_start.report_date == "2026-06-10"
    published = history(last_collect=utc(2026, 6, 10, 10, 30, 1), published={"2026-06-09", "2026-06-10"})
    assert not find_due_runs(schedule, NEW_YORK_REPORT, cutoff + timedelta(hours=1), published).report_due


def test_no_report_for_a_cutoff_before_the_first_collection():
    schedule = ScheduleSettings(collect_times=("06:30",))
    first_ever = utc(2026, 6, 10, 12, 0)  # after today's 11:00 UTC cutoff
    fresh = RunHistory(first_ever, first_ever, frozenset())
    assert not find_due_runs(schedule, NEW_YORK_REPORT, utc(2026, 6, 10, 13, 0), fresh).report_due
    assert find_due_runs(schedule, NEW_YORK_REPORT, utc(2026, 6, 11, 11, 1), fresh).report_due


def test_a_collect_time_skipped_by_spring_forward_happens_once_an_hour_later():
    schedule = ScheduleSettings(collect_times=("02:30",))  # 2026-03-08: New York clocks jump from 02:00 to 03:00
    previous_day = history(last_collect=utc(2026, 3, 7, 7, 30, 1), published={"2026-03-07", "2026-03-08"})
    assert not find_due_runs(schedule, NEW_YORK_REPORT, utc(2026, 3, 8, 7, 29), previous_day).collect_due
    assert find_due_runs(schedule, NEW_YORK_REPORT, utc(2026, 3, 8, 7, 30), previous_day).collect_due  # 03:30 EDT
    after = history(last_collect=utc(2026, 3, 8, 7, 30, 1), published={"2026-03-07", "2026-03-08"})
    assert not find_due_runs(schedule, NEW_YORK_REPORT, utc(2026, 3, 8, 20, 0), after).collect_due


def test_a_collect_time_repeated_by_fall_back_happens_once():
    schedule = ScheduleSettings(collect_times=("01:30",))  # 2026-11-01: New York 01:00-02:00 happens twice
    first_occurrence = utc(2026, 11, 1, 5, 30)  # 01:30 EDT
    collected = history(last_collect=first_occurrence + timedelta(seconds=1), published={"2026-10-31", "2026-11-01"})
    second_occurrence = utc(2026, 11, 1, 6, 30)  # 01:30 EST
    assert not find_due_runs(schedule, NEW_YORK_REPORT, second_occurrence, collected).collect_due
    assert not find_due_runs(schedule, NEW_YORK_REPORT, utc(2026, 11, 2, 6, 29), collected).collect_due
    assert find_due_runs(schedule, NEW_YORK_REPORT, utc(2026, 11, 2, 6, 30), collected).collect_due  # 01:30 EST


def test_the_report_cutoff_follows_the_local_clock_across_a_time_zone_change():
    schedule = ScheduleSettings(collect_times=("06:30",))
    ran = history(last_collect=utc(2026, 11, 2, 11, 31), published={"2026-11-01"})
    # 07:00 New York is 12:00 UTC after the fall-back change (EST), not 11:00 as the day before.
    assert not find_due_runs(schedule, NEW_YORK_REPORT, utc(2026, 11, 2, 11, 30), ran).report_due
    due = find_due_runs(schedule, NEW_YORK_REPORT, utc(2026, 11, 2, 12, 0, 30), ran)
    assert due.report_due and due.report_date == "2026-11-02"


def test_next_decision_is_the_earliest_upcoming_scheduled_moment():
    schedule = ScheduleSettings(collect_times=("06:30", "18:30"))
    ran = history(last_collect=utc(2026, 6, 10, 10, 30, 1), published={"2026-06-09"})
    due = find_due_runs(schedule, NEW_YORK_REPORT, utc(2026, 6, 10, 10, 45), ran)
    assert due.next_decision_at == utc(2026, 6, 10, 11, 0) + REPORT_START_DELAY


def test_a_run_is_overdue_one_time_limit_after_its_time_and_not_before():
    schedule = ScheduleSettings(collect_times=("06:30",))  # New York summer: 10:30 UTC; the report is due at 11:00 UTC
    ran_yesterday = history(last_collect=utc(2026, 6, 9, 10, 30, 2), published={"2026-06-09"})

    def overdue(moment: datetime, runs: RunHistory = ran_yesterday) -> tuple[datetime | None, str | None]:
        found = find_overdue_runs(schedule, NEW_YORK_REPORT, moment, runs)
        return found.missed_collect_time, found.missed_report_date

    assert overdue(utc(2026, 6, 10, 10, 29)) == (None, None)  # a day old, and still in time: one collect a day
    assert overdue(utc(2026, 6, 10, 11, 50)) == (None, None)  # both may still be running
    assert overdue(utc(2026, 6, 10, 11, 51)) == (None, "2026-06-10")  # the writer's 30 minutes and 20 more are over
    assert overdue(utc(2026, 6, 10, 12, 30)) == (utc(2026, 6, 10, 10, 30), "2026-06-10")  # two hours are over
    slow_run = history(last_collect=utc(2026, 6, 10, 10, 30, 1), published={"2026-06-10"})  # it started in time
    assert overdue(utc(2026, 6, 10, 15, 0), slow_run) == (None, None)


def test_a_home_whose_first_collections_all_failed_is_late_only_after_they_had_their_time():
    schedule = ScheduleSettings(collect_times=("06:30", "18:30"))
    first_try = RunHistory(utc(2026, 6, 10, 15, 0), None, frozenset())
    assert find_overdue_runs(schedule, NEW_YORK_REPORT, utc(2026, 6, 10, 16, 59), first_try).missed_collect_time is None
    late = find_overdue_runs(schedule, NEW_YORK_REPORT, utc(2026, 6, 10, 17, 0), first_try)
    assert late.missed_collect_time == utc(2026, 6, 10, 10, 30) and late.missed_report_date is None
    assert find_overdue_runs(schedule, NEW_YORK_REPORT, utc(2026, 6, 20, 17, 0), history()).missed_collect_time is None
