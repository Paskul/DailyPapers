"""The default `paperwatch status`: what is running, today's funnel, the queue, what needs attention, and where to look
next, in a few short lines. `--all` and the named sections print everything (paperwatch.interfaces.cli.commands.
status_command). Every number here comes from the same queries as the full status."""

from __future__ import annotations

from datetime import timedelta

from paperwatch.app.context import AppContext
from paperwatch.core.clock import format_utc_timestamp, utc_now
from paperwatch.core.plurals import count_noun
from paperwatch.interfaces.cli.commands.provider_pause_lines import describe_provider_pauses
from paperwatch.interfaces.cli.commands.security_status import describe_possibly_paid_batches
from paperwatch.models.embedding_model_registry import look_up_pinned_embedding_model
from paperwatch.models.text_embedders import EMBEDDING_BACKEND_HASHING
from paperwatch.pipeline.fulltext.sandboxed_extractor import describe_extractor_readiness
from paperwatch.pipeline.screening.review_promotion import count_screening_promotions_today
from paperwatch.storage.dispatch_order import PRIORITY_CLASS_LABELS
from paperwatch.storage.jobs import summarize_queued_jobs_by_class
from paperwatch.storage.outbound_ledger import summarize_outbound_requests_today
from paperwatch.storage.service_health import read_service_health_state
from paperwatch.storage.status_queries import (
    count_papers_by_status,
    count_papers_with_topic_scores,
    count_reviews_by_coverage,
    count_running_jobs_with_expired_lease,
    load_last_report_summary,
    load_last_successful_model_call,
    summarize_jobs_by_kind_and_status,
    summarize_reading_priorities,
    summarize_unused_paid_batch_results,
)
from paperwatch.topics.research_profile import build_research_profiles

UNUSED_BATCH_RESULT_GRACE = timedelta(hours=24)
NEXT_STEPS_LINE = (
    "More: `paperwatch status --all` (everything), `paperwatch status queue` (or topics, papers, jobs, screening, "
    "reading, models, collection, providers, report), `paperwatch explain PAPER`, `paperwatch doctor`"
)


def read_embedding_model_problem(app: AppContext) -> bool:
    """True when the configured embedding model is a real one whose files are not all installed."""
    screening_settings = app.config.screening
    if screening_settings.embedding_backend == EMBEDDING_BACKEND_HASHING:
        return False
    return not all(
        (app.config.embedding_model_dir / pinned_file.file_name).is_file()
        for pinned_file in look_up_pinned_embedding_model(screening_settings.embedding_model).pinned_files
    )


def print_status_summary(app: AppContext) -> None:
    for line in [*_running_lines(app), *_funnel_lines(app), *_queue_lines(app), *_reading_mode_lines(app)]:
        print(line)
    attention = _attention_lines(app)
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


def _funnel_lines(app: AppContext) -> list[str]:
    connection, now = app.connection, utc_now()
    screening_settings = app.config.screening
    papers = sum(count for _status, count in count_papers_by_status(connection))
    promotions = count_screening_promotions_today(connection, now)
    promoted_today = promotions["regular_count"] + promotions["near_cutoff_count"]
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
        f"Today (UTC): {count_noun(outbound, 'request')} to paper providers; {promoted_today} of "
        f"{screening_settings.daily_promotion_limit} promotions for reading"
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


def _attention_lines(app: AppContext) -> list[str]:
    connection, now = app.connection, utc_now()
    lines: list[str] = []
    jobs_by_status: dict[str, int] = {}
    for group in summarize_jobs_by_kind_and_status(connection):
        jobs_by_status[group.status] = jobs_by_status.get(group.status, 0) + group.job_count
    if jobs_by_status.get("failed"):
        lines.append(
            f"{count_noun(jobs_by_status['failed'], 'job')} failed: `paperwatch status jobs` shows why, "
            "`paperwatch retry-failed` queues them again"
        )
    expired = count_running_jobs_with_expired_lease(connection, format_utc_timestamp(now))
    if expired:
        lines.append(f"{count_noun(expired, 'running job')} lost its worker; the next worker reclaims it")
    for model in app.model_registry.models:
        paused_until = read_service_health_state(connection, model.service_name).pause_end_at(now)
        if paused_until is not None:
            lines.append(f"model {model.name} is paused until {format_utc_timestamp(paused_until)}")
    lines.extend(describe_provider_pauses(connection))
    if read_embedding_model_problem(app):
        lines.append("the screening embedding model is not installed: run `paperwatch embedder install`")
    unused = summarize_unused_paid_batch_results(
        connection, waited_since_timestamp=format_utc_timestamp(now - UNUSED_BATCH_RESULT_GRACE)
    )
    if unused.request_count:
        lines.append(
            f"{count_noun(unused.request_count, 'paid batch result')} (${unused.cost_usd:.2f}) never used by a "
            "reading: `paperwatch status jobs` shows the jobs that asked for them; `paperwatch retry-failed` queues "
            "failed ones again, and a job that runs again reuses a stored result; `paperwatch work` runs the rest"
        )
    lines.extend(describe_possibly_paid_batches(app)[:1])
    topics = app.load_active_topics()
    for profile in build_research_profiles(connection, topics):
        for explanation in profile.explain_missing_inputs():
            lines.append(f"topic {profile.topic_key}: {explanation}")
    if not topics:
        lines.append("no active topic: add one with `paperwatch topic add`")
    return lines
