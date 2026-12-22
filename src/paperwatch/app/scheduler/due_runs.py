"""What the daily schedule wants to run now, and what should have run and did not: pure functions of the clock, the
settings, and what already ran.

The schedule is the one the systemd units follow ([setup] daily_schedule = true), every day in report.timezone:
  * `collect` at each [schedule] collect_times;
  * `report` at [report] publish_time plus REPORT_START_DELAY (the latest due report), and at once for an older report
    that was started and never published (the same command finishes it first, paperwatch.app.unfinished_reports);
  * `work` all the time (the supervisor keeps it running; nothing here decides about it);
  * a follow-up `collect --skip-searches --fetch-texts` that promotes from the ratings the scheduled collect asked for,
    and fetches the full text of what it promotes: when ratings finished after the last collect started, unless the
    reading slots of that day are used up (then the next scheduled collect uses them), or, if that collect kept slots
    open for ratings, at the latest FOLLOW_UP_COLLECT_LONGEST_WAIT after it started (a rating job that fails or waits,
    a hosted model out of budget, must not leave the day's slots open until the next scheduled collect).

A run that was missed while the machine was off runs once, at the next decision, and only once however many were
missed: the collector catches up by itself, and `report` publishes the latest due date (whose opening covers the gap).
A home that has never collected is collected at once. A report is due only for a cutoff after the first collection,
so a brand-new home does not publish an empty report for the day before it existed.

A run is overdue when it was due a whole time limit ago (paperwatch.app.scheduler.time_limits) and has not happened
since: one missed collect time or publish time, plus the time that a slow run may take.

Local times are turned into instants with zoneinfo on each calendar day, so a time that a daylight-saving change
skips (02:30 on a spring-forward day) happens once, an hour later on the wall clock, and a time that occurs twice
(01:30 on a fall-back day) happens once, at its first occurrence.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from paperwatch.app.scheduler.time_limits import COLLECT_TIME_LIMIT, report_time_limit
from paperwatch.config import ReportSettings, ScheduleSettings
from paperwatch.pipeline.reporting.report_schedule import (
    latest_due_report_date,
    parse_clock_time,
    scheduled_cutoff_for_report_date,
)

# The report starts a little after its cutoff, as the systemd report timer does, so that reviews completed exactly at
# the cutoff are committed before the report freezes its list.
REPORT_START_DELAY = timedelta(seconds=30)
# At most one follow-up collect (ratings arrived) per this interval: a triage job finishing every minute must not
# start a collect every minute.
FOLLOW_UP_COLLECT_SPACING = timedelta(minutes=5)
# A collect that kept slots open for ratings gets its follow-up at the latest this long after it started.
FOLLOW_UP_COLLECT_LONGEST_WAIT = timedelta(minutes=60)
# How many days around "now" are searched for scheduled moments (a day either side covers every time-zone offset).
SEARCH_DAYS = 2


@dataclass(frozen=True)
class RunHistory:
    """What already ran, read from the database: the activity log's collect runs and the published reports.

    `last_collect_started_at` is the last collect that did not fail and was not stopped (a failed or stopped collect
    does not count as the day's collect); `first_collect_started_at` is when the home first collected at all."""

    first_collect_started_at: datetime | None
    last_collect_started_at: datetime | None
    published_report_dates: frozenset[str]  # YYYY-MM-DD
    last_triage_finished_at: datetime | None = None  # the last abstract-triage job that finished
    # When the last promotion run that kept slots open for a follow-up pass ran (None: the last run kept none).
    slots_awaiting_ratings_since: datetime | None = None
    # When the last promotion run ran, if it left no reading slot of its day (None: it left some, or none ran yet).
    reading_slots_used_up_at: datetime | None = None
    # Reports that were started, never published, and not set aside after too many tries (YYYY-MM-DD).
    unfinished_report_dates: frozenset[str] = frozenset()


@dataclass(frozen=True)
class DueRuns:
    collect_due: bool
    report_due: bool
    report_date: str | None  # the date the due report publishes (`report` without --date picks the same one)
    next_decision_at: datetime  # the next scheduled moment after now: nothing new becomes due before it
    # A collect without searches is due because abstract ratings arrived after the last collect started, or because
    # that collect kept slots open for ratings long enough: it promotes from them now, not at the next scheduled one.
    follow_up_collect_due: bool = False
    # The scheduled collect time the due collect belongs to (None before the first one): the supervisor counts the
    # failed attempts of one scheduled collect against it.
    latest_collect_moment: datetime | None = None
    unfinished_report_dates: frozenset[str] = frozenset()  # older reports that the due `report` run finishes first


def find_due_runs(
    schedule_settings: ScheduleSettings, report_settings: ReportSettings, now: datetime, history: RunHistory
) -> DueRuns:
    """Decide what is due at `now` (timezone-aware). Never reads the clock or the database itself."""
    timezone = ZoneInfo(report_settings.timezone)
    collect_clock_times = sorted({parse_clock_time(clock_text) for clock_text in schedule_settings.collect_times})

    latest_collect_moment = _latest_moment_at_or_before(now, collect_clock_times, timezone)
    collect_due = history.last_collect_started_at is None or (
        latest_collect_moment is not None and history.last_collect_started_at < latest_collect_moment
    )

    due_report_date = latest_due_report_date(now - REPORT_START_DELAY, report_settings)
    due_report_cutoff = scheduled_cutoff_for_report_date(due_report_date, report_settings)
    older_unfinished_dates = frozenset(
        report_date for report_date in history.unfinished_report_dates if report_date < due_report_date.isoformat()
    )
    report_due = bool(older_unfinished_dates) or (
        history.first_collect_started_at is not None
        and history.first_collect_started_at < due_report_cutoff
        and due_report_date.isoformat() not in history.published_report_dates
    )

    last_collect = history.last_collect_started_at
    ratings_arrived = (
        history.last_triage_finished_at is not None
        and last_collect is not None
        and history.last_triage_finished_at > last_collect
        and not _is_same_day(history.last_triage_finished_at, history.reading_slots_used_up_at, timezone)
    )
    # Kept open by the last collect itself (its promotion ran after it started): no collect has started since.
    slots_waited_long_enough = (
        history.slots_awaiting_ratings_since is not None
        and last_collect is not None
        and history.slots_awaiting_ratings_since >= last_collect
        and now - last_collect >= FOLLOW_UP_COLLECT_LONGEST_WAIT
    )
    follow_up_collect_due = (
        not collect_due
        and last_collect is not None
        and now - last_collect >= FOLLOW_UP_COLLECT_SPACING
        and (ratings_arrived or slots_waited_long_enough)
    )

    next_collect_moment = _earliest_moment_after(now, collect_clock_times, timezone)
    next_report_moment = _next_report_start_after(now, report_settings)
    next_decision_at = min(moment for moment in (next_collect_moment, next_report_moment) if moment is not None)
    return DueRuns(
        collect_due=collect_due,
        report_due=report_due,
        report_date=due_report_date.isoformat() if report_due else None,
        next_decision_at=next_decision_at,
        follow_up_collect_due=follow_up_collect_due,
        latest_collect_moment=latest_collect_moment,
        unfinished_report_dates=older_unfinished_dates,
    )


@dataclass(frozen=True)
class OverdueRuns:
    missed_collect_time: datetime | None  # the scheduled collect time that no collection has followed; None: no such
    missed_report_date: str | None  # the date whose report should be published by now (YYYY-MM-DD); None: no such


def find_overdue_runs(
    schedule_settings: ScheduleSettings, report_settings: ReportSettings, now: datetime, history: RunHistory
) -> OverdueRuns:
    """What was due one time limit before `now` and has not happened up to now (`history`). Nothing is overdue in a
    home that has never tried to collect. Whether anything keeps the schedule at all is not decided here."""
    collect_deadline_passed_at = now - COLLECT_TIME_LIMIT
    report_deadline_passed_at = now - report_time_limit(report_settings)
    due_collect = find_due_runs(schedule_settings, report_settings, collect_deadline_passed_at, history)
    due_report = find_due_runs(
        schedule_settings,
        report_settings,
        report_deadline_passed_at,
        replace(history, unfinished_report_dates=frozenset()),  # an older unfinished report is no missed publish time
    )
    first_collect = history.first_collect_started_at
    collect_is_overdue = (
        due_collect.collect_due and first_collect is not None and first_collect <= collect_deadline_passed_at
    )
    return OverdueRuns(
        missed_collect_time=due_collect.latest_collect_moment if collect_is_overdue else None,
        missed_report_date=due_report.report_date,
    )


def _scheduled_moments(now: datetime, clock_times: list[time], timezone: ZoneInfo) -> Iterator[datetime]:
    """Every clock time on the local days around `now`, as UTC instants, in order."""
    local_today = now.astimezone(timezone).date()
    moments = {
        datetime.combine(local_today + timedelta(days=day_offset), clock_time, tzinfo=timezone).astimezone(UTC)
        for day_offset in range(-SEARCH_DAYS, SEARCH_DAYS + 1)
        for clock_time in clock_times
    }
    return iter(sorted(moments))


def _is_same_day(moment: datetime, other_moment: datetime | None, timezone: ZoneInfo) -> bool:
    return other_moment is not None and moment.astimezone(timezone).date() == other_moment.astimezone(timezone).date()


def _latest_moment_at_or_before(now: datetime, clock_times: list[time], timezone: ZoneInfo) -> datetime | None:
    earlier_moments = [moment for moment in _scheduled_moments(now, clock_times, timezone) if moment <= now]
    return earlier_moments[-1] if earlier_moments else None


def _earliest_moment_after(now: datetime, clock_times: list[time], timezone: ZoneInfo) -> datetime | None:
    return next((moment for moment in _scheduled_moments(now, clock_times, timezone) if moment > now), None)


def _next_report_start_after(now: datetime, report_settings: ReportSettings) -> datetime:
    local_today: date = now.astimezone(ZoneInfo(report_settings.timezone)).date()
    for day_offset in range(-1, SEARCH_DAYS + 1):
        start_moment = (
            scheduled_cutoff_for_report_date(local_today + timedelta(days=day_offset), report_settings)
            + REPORT_START_DELAY
        )
        if start_moment > now:
            return start_moment
    raise AssertionError("a report start lies within the next two days")  # pragma: no cover
