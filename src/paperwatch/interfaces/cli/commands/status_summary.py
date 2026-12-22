"""The default `paperwatch status`: what is running, today's funnel, the queue, what needs attention, and where to look
next, in a few short lines. `--all` and the named sections print everything (paperwatch.interfaces.cli.commands.
status_command). Every number here comes from the same queries as the full status."""

from __future__ import annotations

import functools
from datetime import timedelta

from paperwatch.app.context import AppContext
from paperwatch.app.operator_alerts import EXTRACTOR_MISSING, OperatorAlert, find_operator_alerts
from paperwatch.app.scheduler.schedule_keeper import load_schedule_keeping
from paperwatch.core.clock import format_utc_timestamp, utc_now
from paperwatch.core.plurals import count_noun
from paperwatch.pipeline.fulltext.sandboxed_extractor import describe_extractor_readiness
from paperwatch.pipeline.screening.review_promotion import count_screening_promotions_today
from paperwatch.security.terminal_text import render_on_one_line
from paperwatch.storage.dispatch_order import PRIORITY_CLASS_LABELS
from paperwatch.storage.jobs import summarize_queued_jobs_by_class
from paperwatch.storage.outbound_ledger import summarize_outbound_requests_today
from paperwatch.storage.process_liveness import is_process_token_alive
from paperwatch.storage.schedule_history import load_collect_run_times
from paperwatch.storage.status_queries import (
    count_papers_by_status,
    count_papers_with_topic_scores,
    count_reviews_by_coverage,
    count_running_jobs_with_expired_lease,
    load_last_report_summary,
    load_last_successful_model_call,
    summarize_jobs_by_kind_and_status,
    summarize_reading_priorities,
)

NEXT_STEPS_LINE = (
    "More: `paperwatch status --all` (everything), `paperwatch status queue` (or topics, papers, jobs, screening, "
    "reading, models, collection, providers, report), `paperwatch explain PAPER`, `paperwatch doctor`"
)


def print_status_summary(app: AppContext) -> None:
    for line in [
        *_running_lines(app),
        _schedule_line(app),
        *_funnel_lines(app),
        *_queue_lines(app),
        *_reading_mode_lines(app),
    ]:
        print(line)
    # A home without the PDF extractor is a working mode, which the "Reading:" line above has said.
    alerts = find_operator_alerts(app.connection, app.config, utc_now())
    attention = [_format_alert(alert) for alert in alerts if alert.kind != EXTRACTOR_MISSING]
    if attention:
        print("Needs attention:")
        for line in attention:
            print(f"  ! {line}")
    else:
        print("Needs attention: nothing")
    print(NEXT_STEPS_LINE)


def _running_lines(app: AppContext) -> list[str]:
    connection, now = app.connection, utc_now()
    jobs_by_status: dict[str, int] = {}
    for group in summarize_jobs_by_kind_and_status(connection):
        jobs_by_status[group.status] = jobs_by_status.get(group.status, 0) + group.job_count
    expired = count_running_jobs_with_expired_lease(connection, format_utc_timestamp(now))
    working = jobs_by_status.get("running", 0) - expired
    last_call = load_last_successful_model_call(connection)
    return [
        f"Running: {count_noun(working, 'job')} being worked on now, {jobs_by_status.get('queued', 0)} queued, "
        f"{jobs_by_status.get('waiting_for_batch', 0)} waiting for a batch; last model call "
        + (f"{last_call.started_at} ({last_call.role_name})" if last_call else "never")
    ]


def _schedule_line(app: AppContext) -> str:
    """Who keeps the daily schedule, and when papers were last collected: a home that is run by hand is never late,
    so this line is where its owner sees that nothing has run for a while."""
    is_alive = functools.partial(is_process_token_alive, app.config.process_run_dir)
    collect_times = load_collect_run_times(app.connection, is_alive)
    if collect_times.last_started_at is not None:
        last_collection = (
            f"last collection {format_utc_timestamp(collect_times.last_started_at)} "
            f"({_describe_age(utc_now() - collect_times.last_started_at)} ago)"
        )
    elif collect_times.first_started_at is not None:
        last_collection = "no collection has worked yet"
    else:
        last_collection = "nothing was collected yet"
    return f"Schedule: {load_schedule_keeping(app.connection, app.config).describe()}; {last_collection}"


def _funnel_lines(app: AppContext) -> list[str]:
    connection, now = app.connection, utc_now()
    screening_settings = app.config.screening
    papers = sum(count for _status, count in count_papers_by_status(connection))
    promoted_today = count_screening_promotions_today(connection, now, app.config.report_timezone)
    reviews = sum(count for _coverage, count in count_reviews_by_coverage(connection))
    minimum_priority = app.config.report.minimum_reading_priority
    priorities = summarize_reading_priorities(connection, minimum_priority)
    outbound = sum(row.request_count for row in summarize_outbound_requests_today(connection))
    last_report = load_last_report_summary(connection)
    report_text = (
        f"{last_report.report_date} {last_report.status}, {count_noun(last_report.paper_count, 'paper')}"
        if last_report
        else "none yet"
    )
    today_line = (
        f"Today: {promoted_today} of {screening_settings.daily_promotion_limit} promotions for reading; "
        f"{count_noun(outbound, 'request')} to paper providers (UTC day)"
    )
    funnel_line = (
        f"Funnel: {count_noun(papers, 'paper')} known, {count_papers_with_topic_scores(connection)} scored; "
        f"{count_noun(reviews, 'reading')} done, {priorities.at_or_above_minimum_count} at reading priority "
        f"{minimum_priority} or more; last report: {report_text}"
    )
    return [today_line, funnel_line]


def _queue_lines(app: AppContext) -> list[str]:
    now = utc_now()
    summaries = summarize_queued_jobs_by_class(app.connection, now)
    if not summaries:
        return ["Queue: empty"]
    return [
        "Queue: "
        + "; ".join(
            f"{PRIORITY_CLASS_LABELS[summary.priority_class]} {summary.queued_count} "
            f"(oldest {_describe_age(now - summary.oldest_queued_at)})"
            for summary in summaries
        )
    ]


def _reading_mode_lines(app: AppContext) -> list[str]:
    """Said when some or all full texts cannot come, which is a working mode and not a fault."""
    downloads_are_off = app.config.collection.daily_source_text_budget == 0
    if not describe_extractor_readiness(app.config.extractor).ready:
        what_is_read = "from abstracts only" if downloads_are_off else "in full only what arXiv has as HTML"
        return [f"Reading: {what_is_read} (the PDF extractor is not set up; `paperwatch status collection` says how)"]
    if downloads_are_off:
        return ["Reading: no full text is downloaded (daily_source_text_budget = 0); local files are still used"]
    return []


def _describe_age(age: timedelta) -> str:
    hours = age.total_seconds() / 3600
    return f"{hours / 24:.1f} d" if hours >= 48 else f"{hours:.1f} h"


def _format_alert(alert: OperatorAlert) -> str:
    about_topic = f"topic {alert.topic_key}: " if alert.topic_key else ""
    stored_error = [render_on_one_line(alert.last_error)] if alert.last_error else []
    next_step = [alert.next_step] if alert.next_step else []
    return about_topic + ": ".join([alert.message, *stored_error, *next_step])
