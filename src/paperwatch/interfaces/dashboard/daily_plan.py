"""The dashboard's plan panel: what will happen between now and the next report, and what limits the day.

schedule   every collect / report moment: those of the installed timers, or the configured times, which
           `paperwatch run` keeps while it lives; when nothing keeps them they are marked as not installed. A
           report moment whose date's report is already published is left out;
queue      the jobs in the order the worker will claim them (the same ORDER BY as jobs.claim_next_due_job);
estimate   how many of them fit before the next report, from the model minutes measured per completed reading;
budgets    today's counters against their daily limits (the paper providers' requests: per UTC day).
"""

from __future__ import annotations

import sqlite3
import statistics
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from paperwatch.app.scheduler.schedule_keeper import ScheduleKeeper, load_schedule_keeping
from paperwatch.config import AppConfig
from paperwatch.core.clock import day_start_timestamp_at, format_utc_timestamp, parse_utc_timestamp
from paperwatch.interfaces.dashboard.current_activity import JOB_KIND_LABELS, priority_class_label
from paperwatch.interfaces.dashboard.schedule_state import ScheduleState
from paperwatch.pipeline.candidate_budget import CandidateAdmissionBudget
from paperwatch.pipeline.comparisons.comparison_queue import count_comparison_jobs_created_today
from paperwatch.pipeline.discovery.reference_selection import count_reference_admissions_today
from paperwatch.pipeline.reporting.report_schedule import parse_clock_time, scheduled_cutoff_for_report_date
from paperwatch.pipeline.screening.review_promotion import count_screening_promotions_today
from paperwatch.providers.provider_rules import load_provider_access_rules
from paperwatch.storage.dashboard_lookups import load_paper_titles
from paperwatch.storage.dashboard_plan_queries import (
    count_queued_jobs_by_effective_class,
    count_unfinished_review_jobs,
    load_model_seconds_of_reviews_completed_since,
    load_next_queued_jobs_in_claim_order,
    load_provider_request_budget_use,
    load_reading_model_call_durations_since,
)
from paperwatch.storage.status_queries import count_source_text_downloads_since

NEXT_JOBS_SHOWN = 12
ESTIMATE_WINDOW = timedelta(days=7)
MOMENT_LABELS = {
    "collect": "Collect papers",
    "report": "Publish the daily report",
}


def next_report_cutoff_after(
    moment: datetime, app_config: AppConfig, published_report_dates: frozenset[str] = frozenset()
) -> datetime:
    """The scheduled cutoff of the next report that will be published: the first cutoff after `moment` whose date's
    report is not published yet. After `report --now` has published today's report, that is tomorrow's, because the
    report run at today's scheduled time finds today's report published and does nothing."""
    local_date = moment.astimezone(app_config.report_timezone).date()
    while True:
        cutoff = scheduled_cutoff_for_report_date(local_date, app_config.report)
        if cutoff > moment and local_date.isoformat() not in published_report_dates:
            return cutoff
        local_date += timedelta(days=1)


def describe_plan(
    connection: sqlite3.Connection,
    app_config: AppConfig,
    *,
    now: datetime,
    window_start: datetime,
    horizon_end: datetime,
    schedule: ScheduleState,
    next_report_cutoff: datetime,
    published_report_dates: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    keeper = load_schedule_keeping(connection, app_config).keeper
    return {
        "schedule_source": keeper.value,
        "systemd_available": schedule.systemd_available,
        "moments": [
            moment
            for moment in describe_scheduled_moments(
                app_config,
                now=now,
                window_start=window_start,
                horizon_end=horizon_end,
                schedule=schedule,
                keeper=keeper,
            )
            if not _publishes_nothing(moment, app_config, published_report_dates)
        ],
        "queue": describe_queue(connection, now=now),
        "estimate": estimate_until_cutoff(connection, now=now, next_report_cutoff=next_report_cutoff),
        "budgets": describe_daily_budgets(connection, app_config, now=now),
    }


def _publishes_nothing(moment: dict[str, Any], app_config: AppConfig, published_report_dates: frozenset[str]) -> bool:
    """A report moment still ahead whose date's report is already published (by `report --now`): the run at that
    time does nothing, so the plan does not list it."""
    if moment["kind"] != "report" or moment["past"]:
        return False
    local_date = parse_utc_timestamp(moment["at"]).astimezone(app_config.report_timezone).date()
    return local_date.isoformat() in published_report_dates


def describe_scheduled_moments(
    app_config: AppConfig,
    *,
    now: datetime,
    window_start: datetime,
    horizon_end: datetime,
    schedule: ScheduleState,
    keeper: ScheduleKeeper,
) -> list[dict[str, Any]]:
    """The moments in time order. `installed` tells whether something runs them, and `source` what: `daily` (the
    timers), `run` (`paperwatch run`), or `config` (nothing: the operator sees what a schedule would do)."""
    if keeper == ScheduleKeeper.TIMERS:
        planned = [(moment.at, moment.kind) for moment in schedule.moments]
    else:
        planned = _configured_moments(app_config, window_start=window_start, horizon_end=horizon_end)
    moments = [
        {
            "at": format_utc_timestamp(moment),
            "kind": kind,
            "label": MOMENT_LABELS[kind],
            "source": "config" if keeper == ScheduleKeeper.NOBODY else keeper.value,
            "installed": keeper != ScheduleKeeper.NOBODY,
            "past": moment <= now,
        }
        for moment, kind in planned
        if window_start <= moment <= horizon_end
    ]
    return sorted(moments, key=lambda entry: entry["at"])


def _configured_moments(
    app_config: AppConfig, *, window_start: datetime, horizon_end: datetime
) -> list[tuple[datetime, str]]:
    """The times of the settings on every local day that the window touches, in no particular order."""
    configured: list[tuple[datetime, str]] = []
    local_day = window_start.astimezone(app_config.report_timezone).date()
    while True:
        day_moments = [(clock_text, "collect") for clock_text in app_config.schedule.collect_times] + [
            (app_config.report.publish_time, "report")
        ]
        configured += [
            (datetime.combine(local_day, parse_clock_time(clock_text), tzinfo=app_config.report_timezone), kind)
            for clock_text, kind in day_moments
        ]
        if datetime.combine(local_day, datetime.min.time(), tzinfo=app_config.report_timezone) > horizon_end:
            return configured
        local_day += timedelta(days=1)


def describe_queue(connection: sqlite3.Connection, *, now: datetime) -> dict[str, Any]:
    now_text = format_utc_timestamp(now)
    class_counts = count_queued_jobs_by_effective_class(connection, now_text)
    next_jobs = load_next_queued_jobs_in_claim_order(connection, now_text, NEXT_JOBS_SHOWN)
    titles = load_paper_titles(connection, [job.paper_id for job in next_jobs])
    return {
        "total": sum(class_count.job_count for class_count in class_counts),
        "by_class": [
            {
                "label": priority_class_label(class_count.effective_class),
                "count": class_count.job_count,
                "held": class_count.held_count,
                "oldest_hours": round(
                    (now - parse_utc_timestamp(class_count.oldest_created_at)).total_seconds() / 3600, 1
                ),
            }
            for class_count in class_counts
        ],
        "next_jobs": [
            {
                "job_id": job.job_id,
                "kind_label": JOB_KIND_LABELS.get(job.kind, job.kind),
                "paper_id": job.paper_id,
                "title": titles.get(job.paper_id) if job.paper_id else None,
                "class_label": priority_class_label(job.effective_class),
                "due_at": job.due_at,
                "held": job.due_at > now_text,
                "attempts": job.attempts,
                "max_attempts": job.max_attempts,
                "retrying": bool(job.attempts),
            }
            for job in next_jobs
        ],
    }


def estimate_until_cutoff(
    connection: sqlite3.Connection, *, now: datetime, next_report_cutoff: datetime
) -> dict[str, Any]:
    """Readings that fit before the next report = model minutes left / mean model minutes per finished reading
    (all its calls, repairs and rejected answers included), measured over the last ESTIMATE_WINDOW."""
    window_start_text = format_utc_timestamp(now - ESTIMATE_WINDOW)
    review_minutes = [
        model_seconds / 60
        for model_seconds in load_model_seconds_of_reviews_completed_since(connection, window_start_text)
    ]
    call_rows = load_reading_model_call_durations_since(connection, window_start_text)
    minutes_left = max(0.0, (next_report_cutoff - now).total_seconds() / 60)
    queued_reviews = count_unfinished_review_jobs(connection)
    mean_minutes_per_review = statistics.fmean(review_minutes) if review_minutes else None
    estimate = {
        "minutes_until_cutoff": round(minutes_left),
        "cutoff": format_utc_timestamp(next_report_cutoff),
        "queued_readings": queued_reviews,
        "completed_readings_measured": len(review_minutes),
        "mean_minutes_per_reading": round(mean_minutes_per_review, 1) if mean_minutes_per_review else None,
        "reading_calls_measured": len(call_rows),
        "mean_minutes_per_call": round(statistics.fmean(call.duration_seconds for call in call_rows) / 60, 1)
        if call_rows
        else None,
        "rejected_call_share": round(sum(call.outcome != "ok" for call in call_rows) / len(call_rows), 2)
        if call_rows
        else None,
        "readings_before_cutoff": None,
    }
    if mean_minutes_per_review:
        estimate["readings_before_cutoff"] = min(queued_reviews, int(minutes_left // mean_minutes_per_review))
    return estimate


def describe_daily_budgets(
    connection: sqlite3.Connection, app_config: AppConfig, *, now: datetime
) -> list[dict[str, Any]]:
    """Today's counters, each over the day its limit counts: the report timezone's day for paperwatch's own limits,
    the UTC day for the providers' request budgets. A counter that cannot be read is left out."""
    budgets: list[dict[str, Any]] = []
    report_timezone = app_config.report_timezone

    def add(label: str, compute_used: Callable[[], Any], limit: int | None, note: str | None = None) -> None:
        try:
            budgets.append({"label": label, "used": int(compute_used()), "limit": limit, "note": note})
        except (sqlite3.Error, KeyError, TypeError):
            pass

    candidate_budget = None
    try:
        candidate_budget = CandidateAdmissionBudget.load_for_day(
            connection, app_config.collection, now, report_timezone
        )
    except sqlite3.Error:
        pass
    if candidate_budget is not None:
        budgets.append(
            {
                "label": "New candidates",
                "used": candidate_budget.admitted_today,
                "limit": None,  # no daily limit: every provider record is a candidate (a per-run safety bound only)
                "note": f"{candidate_budget.admitted_today_by_current_releases} current, "
                f"{candidate_budget.admitted_today_by_historical_search} historical, "
                f"{candidate_budget.admitted_today_by_expansion} expansion",
            }
        )

    add(
        "Readings promoted",
        lambda: count_screening_promotions_today(connection, now, report_timezone),
        app_config.screening.daily_promotion_limit,
    )
    add(
        "Full-text downloads",
        lambda: count_source_text_downloads_since(connection, day_start_timestamp_at(now, report_timezone)),
        app_config.collection.daily_source_text_budget,
    )
    add(
        "Reference readings",
        lambda: count_reference_admissions_today(connection, now, report_timezone),
        app_config.references.daily_reference_readings,
    )
    add(
        "Comparisons queued",
        lambda: count_comparison_jobs_created_today(connection, now, report_timezone),
        app_config.comparisons.daily_comparison_jobs,
    )
    try:
        provider_rules = load_provider_access_rules()
        utc_date_text = now.astimezone(UTC).date().isoformat()
        for budget_use in load_provider_request_budget_use(connection, utc_date_text):
            rule = provider_rules.provider_rule(budget_use.provider_name)
            budgets.append(
                {
                    "label": f"{budget_use.provider_name} requests",
                    "used": budget_use.requests_reserved,
                    "limit": rule.daily_request_budget,
                    "note": "per UTC day"
                    + (
                        ""
                        if rule.daily_request_budget_without_credential is None
                        else f"; {rule.daily_request_budget_without_credential} without an API key"
                    ),
                }
            )
    except (sqlite3.Error, KeyError, ValueError):
        pass
    return budgets
