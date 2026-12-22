"""The dashboard's history: timeline lanes, a feed of notable events, and per-day totals for the recent window.

Lanes (bars with a start and an end):
  collect  collect runs: from the activity log (with their stages), else reconstructed from what a run leaves behind
           (outbound requests, promotions, acquired full texts) by grouping moments closer than COLLECT_GAP;
  jobs     one bar per worker job: from the activity log, else the span of the job's model calls;
  model    one bar per model call (the log of every inference request), plus the call in progress;
  report   report runs: from the activity log, else each report's creation (freeze) to its publication.
The window usually reaches back into the previous day, so the overnight work stays visible in the morning.
"""

from __future__ import annotations

import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from typing import Any

from paperwatch.config import AppConfig
from paperwatch.core.clock import format_utc_timestamp, parse_utc_timestamp
from paperwatch.core.plurals import count_noun
from paperwatch.interfaces.dashboard.activity_rows import ActivityStep, ActivityTree
from paperwatch.interfaces.dashboard.current_activity import JOB_KIND_LABELS, describe_activity_step
from paperwatch.storage.dashboard_history_queries import (
    count_outbound_requests_between,
    count_outbound_requests_by_provider_and_outcome,
    count_papers_discovered_between,
    count_promotions_between,
    count_reviews_completed_between,
    count_source_texts_acquired_between,
    load_job_kind_and_status,
    load_jobs_failed_since,
    load_last_finished_collect_run,
    load_model_calls_started_since,
    load_outbound_request_spans_since,
    load_promotion_times_since,
    load_reports_published_since,
    load_reports_touched_since,
    load_reviews_completed_since,
    load_service_failures_since,
    load_source_text_acquisition_times_since,
    summarize_model_calls_by_outcome_between,
)
from paperwatch.storage.dashboard_lookups import load_job_paper_references, load_paper_titles

COLLECT_GAP = timedelta(minutes=20)
MAXIMUM_EVENTS = 150
MAXIMUM_ERROR_CHARACTERS = 240
QUIET_OUTCOMES = ("ok", "redirect", "not_modified", "not_found")


def describe_history(
    connection: sqlite3.Connection,
    app_config: AppConfig,
    *,
    now: datetime,
    window_start: datetime,
    activity: ActivityTree,
    running_job_ids: list[str],
) -> dict[str, Any]:
    window_text = format_utc_timestamp(window_start)
    model_lane = _model_call_lane(
        connection, now=now, window_text=window_text, activity=activity, running_job_ids=running_job_ids
    )
    collect_lane = _collect_lane(connection, now=now, window_text=window_text, activity=activity)
    job_lane = _job_lane(connection, now=now, activity=activity, model_lane=model_lane)
    report_lane = _report_lane(connection, now=now, window_text=window_text, activity=activity)
    events = _events(
        connection,
        app_config,
        now=now,
        window_text=window_text,
        activity=activity,
        collect_lane=collect_lane,
        model_lane=model_lane,
    )
    return {
        "lanes": {"collect": collect_lane, "jobs": job_lane, "model": model_lane, "report": report_lane},
        "events": events,
        "days": _day_totals(connection, app_config, window_start=window_start, now=now),
    }


def latest_collect_run(connection: sqlite3.Connection, collect_lane: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The last collect run that has ended. When the window shows none, the last one of the activity log, so that a
    home where nothing ran for weeks says when it last ran."""
    finished_runs = [run for run in collect_lane if not run.get("running")]
    if finished_runs:
        return finished_runs[-1]
    last_run = load_last_finished_collect_run(connection)
    if last_run is None:
        return None
    return {
        "start": last_run.started_at,
        "end": last_run.finished_at,
        "outcome": last_run.outcome,
        **_collect_run_counts(connection, last_run.started_at, last_run.finished_at),
    }


# --------------------------------------------------------------------------------------------------------------------
# Lanes
# --------------------------------------------------------------------------------------------------------------------


def _model_call_lane(
    connection: sqlite3.Connection,
    *,
    now: datetime,
    window_text: str,
    activity: ActivityTree,
    running_job_ids: list[str],
) -> list[dict[str, Any]]:
    model_calls = load_model_calls_started_since(connection, window_text)
    job_references = load_job_paper_references(connection, [*(call.job_id for call in model_calls), *running_job_ids])
    titles = load_paper_titles(connection, [reference.paper_id for reference in job_references.values()])

    def title_of(job_id: str | None) -> str | None:
        job_reference = job_references.get(job_id) if job_id else None
        return titles.get(job_reference.paper_id) if job_reference and job_reference.paper_id else None

    lane: list[dict[str, Any]] = []
    for call in model_calls:
        started = parse_utc_timestamp(call.started_at)
        lane.append(
            {
                "start": call.started_at,
                "end": format_utc_timestamp(started + timedelta(seconds=call.duration_seconds)),
                "role": call.role_name,
                "repair": call.prompt_version.endswith("+repair"),
                "outcome": call.outcome,
                "job_id": call.job_id,
                "title": title_of(call.job_id),
                "minutes": round(call.duration_seconds / 60, 1),
                "tokens": call.completion_tokens,
                "error": _shorten(call.error_message),
                "running": False,
            }
        )
    running_calls = [step for step in (activity.all_steps("model_call")) if step.is_running]
    for step in running_calls:
        lane.append(
            {
                "start": format_utc_timestamp(step.started_at),
                "end": format_utc_timestamp(now),
                "role": step.detail.get("role"),
                "repair": bool(step.detail.get("repair")),
                "outcome": "running",
                "job_id": step.detail.get("job_id"),
                "title": title_of(step.detail.get("job_id")),
                "running": True,
                "inferred": False,
                "minutes": round((now - step.started_at).total_seconds() / 60, 1),
            }
        )
    if not running_calls and running_job_ids:
        # One inference at a time: the call in progress began when the previous call ended.
        last_end = max((parse_utc_timestamp(call["end"]) for call in lane), default=None)
        if last_end is not None and last_end <= now:
            lane.append(
                {
                    "start": format_utc_timestamp(last_end),
                    "end": format_utc_timestamp(now),
                    "role": None,
                    "repair": False,
                    "outcome": "running",
                    "job_id": running_job_ids[0],
                    "title": title_of(running_job_ids[0]),
                    "running": True,
                    "inferred": True,
                    "minutes": round((now - last_end).total_seconds() / 60, 1),
                }
            )
    return lane


def _collect_lane(
    connection: sqlite3.Connection, *, now: datetime, window_text: str, activity: ActivityTree
) -> list[dict[str, Any]]:
    activity_runs = [run for run in (activity.roots_of("collect", "run"))]
    if activity_runs:
        return [_collect_run_from_activity(connection, run, now) for run in activity_runs]
    return _collect_runs_inferred(connection, now=now, window_text=window_text)


def _collect_run_from_activity(connection: sqlite3.Connection, run: ActivityStep, now: datetime) -> dict[str, Any]:
    entry = run.as_json(now=now)
    entry.update(_collect_run_counts(connection, entry["start"], entry["end"]))
    entry["stages"] = [{**stage.as_json(now=now), "label": describe_activity_step(stage)} for stage in run.children]
    entry["inferred"] = False
    return entry


def _collect_runs_inferred(connection: sqlite3.Connection, *, now: datetime, window_text: str) -> list[dict[str, Any]]:
    """Group the traces a collect run leaves (requests, promotions, acquired text) into runs."""
    moments: list[tuple[datetime, datetime]] = []
    for request_span in load_outbound_request_spans_since(connection, window_text):
        started = parse_utc_timestamp(request_span.started_at)
        moments.append((started, started + timedelta(seconds=request_span.duration_seconds)))
    for moment_text in (
        *load_promotion_times_since(connection, window_text),
        *load_source_text_acquisition_times_since(connection, window_text),
    ):
        if moment_text:
            moment = parse_utc_timestamp(moment_text)
            moments.append((moment, moment))
    moments.sort()
    groups: list[list[datetime]] = []
    for started, ended in moments:
        if groups and started - groups[-1][1] <= COLLECT_GAP:
            groups[-1][1] = max(groups[-1][1], ended)
        else:
            groups.append([started, ended])
    runs = []
    for started, ended in groups:
        start_text, end_text = format_utc_timestamp(started), format_utc_timestamp(ended)
        entry = {
            "start": start_text,
            "end": end_text,
            "step": "run",
            "component": "collect",
            "inferred": True,
            "running": now - ended < timedelta(minutes=3),
            "outcome": "ok",
            "stages": [],
            "note": None,
        }
        entry.update(_collect_run_counts(connection, start_text, end_text))
        if entry["failed_requests"]:
            entry["outcome"] = "partial"
        runs.append(entry)
    return runs


def _collect_run_counts(connection: sqlite3.Connection, start_text: str, end_text: str) -> dict[str, Any]:
    requests = count_outbound_requests_by_provider_and_outcome(connection, start_text, end_text)
    by_provider: Counter[str] = Counter()
    failed = 0
    for request_group in requests:
        by_provider[request_group.provider_name] += request_group.request_count
        if request_group.outcome not in QUIET_OUTCOMES:
            failed += request_group.request_count
    return {
        "requests": dict(by_provider),
        "failed_requests": failed,
        "new_papers": count_papers_discovered_between(connection, start_text, end_text, end_is_inclusive=True),
        "promoted": count_promotions_between(connection, start_text, end_text, end_is_inclusive=True),
        "full_texts": count_source_texts_acquired_between(connection, start_text, end_text),
    }


def _job_lane(
    connection: sqlite3.Connection, *, now: datetime, activity: ActivityTree, model_lane: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    job_steps = activity.all_steps("job")
    if job_steps:
        job_references = load_job_paper_references(connection, [step.detail.get("job_id") for step in job_steps])
        titles = load_paper_titles(connection, [reference.paper_id for reference in job_references.values()])
        lane = []
        for step in sorted(job_steps, key=lambda step: step.started_at):
            entry = step.as_json(now=now)
            job_reference = job_references.get(str(step.detail.get("job_id")))
            entry.update(
                {
                    "job_id": step.detail.get("job_id"),
                    "kind_label": JOB_KIND_LABELS.get(str(step.detail.get("kind")), step.detail.get("kind")),
                    "title": titles.get(job_reference.paper_id) if job_reference and job_reference.paper_id else None,
                    "inferred": False,
                }
            )
            lane.append(entry)
        return lane
    # Older databases: a job's bar spans its model calls (claim and commit take seconds, not minutes).
    spans: dict[str, dict[str, Any]] = {}
    for call in model_lane:
        if not call.get("job_id"):
            continue
        span = spans.setdefault(
            call["job_id"],
            {
                "job_id": call["job_id"],
                "start": call["start"],
                "end": call["end"],
                "title": call["title"],
                "calls": 0,
                "running": False,
                "inferred": True,
            },
        )
        span["start"], span["end"] = min(span["start"], call["start"]), max(span["end"], call["end"])
        span["calls"] += 1
        span["running"] = span["running"] or call["running"]
    for job_id, span in spans.items():
        job_state = load_job_kind_and_status(connection, job_id)
        span["kind_label"] = JOB_KIND_LABELS.get(job_state.kind, job_state.kind) if job_state else None
        span["outcome"] = (
            "running"
            if span["running"]
            else {"done": "ok", "failed": "failed"}.get(job_state.status if job_state else "", "retry")
        )
    return sorted(spans.values(), key=lambda span: span["start"])


def _report_lane(
    connection: sqlite3.Connection, *, now: datetime, window_text: str, activity: ActivityTree
) -> list[dict[str, Any]]:
    activity_runs = activity.roots_of("report", "run")
    if activity_runs:
        return [
            {
                **run.as_json(now=now),
                "label": f"Report {run.detail.get('report_date', '')}",
                "inferred": False,
                "stages": [
                    {**stage.as_json(now=now), "label": describe_activity_step(stage)} for stage in run.children
                ],
            }
            for run in activity_runs
        ]
    lane = []
    for report in load_reports_touched_since(connection, window_text):
        lane.append(
            {
                "start": report.created_at,
                "end": report.published_at or format_utc_timestamp(now),
                "label": f"Report {report.report_date}",
                "outcome": "ok" if report.status == "published" else report.status,
                "running": report.status != "published",
                "inferred": True,
                "stages": [],
            }
        )
    return lane


# --------------------------------------------------------------------------------------------------------------------
# Events and day totals
# --------------------------------------------------------------------------------------------------------------------


def _events(
    connection: sqlite3.Connection,
    app_config: AppConfig,
    *,
    now: datetime,
    window_text: str,
    activity: ActivityTree,
    collect_lane: list[dict[str, Any]],
    model_lane: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []

    def add(at: str, kind: str, severity: str, text: str, **extra: Any) -> None:
        events.append({"at": at, "kind": kind, "severity": severity, "text": text, **extra})

    floor = app_config.report.minimum_reading_priority
    for review in load_reviews_completed_since(connection, window_text):
        score = review.best_priority_score
        recommended = score is not None and score >= floor
        add(
            review.completed_at,
            "review",
            "good" if recommended else "info",
            f"Read ({review.coverage.replace('_', ' ')})"
            + (f", priority {score:.0f}/100" if score is not None else "")
            + (" — recommended" if recommended else ""),
            title=review.paper_title,
            paper_id=review.paper_id,
        )
    for failed_job in load_jobs_failed_since(connection, window_text):
        add(
            failed_job.updated_at,
            "job_failed",
            "bad",
            f"{JOB_KIND_LABELS.get(failed_job.kind, failed_job.kind)} failed for good "
            f"[{failed_job.last_error_component}]: {_shorten(failed_job.last_error)}",
            title=failed_job.paper_title,
        )
    for call in model_lane:
        if call["outcome"] not in ("ok", "running"):
            add(
                call["end"],
                "model_rejected",
                "warn",
                f"{call['role']} answer rejected ({call['outcome'].replace('_', ' ')}) after {call['minutes']} min"
                + (" (repair attempt)" if call["repair"] else " — one repair follows"),
                title=call["title"],
                detail=call.get("error"),
            )
    for run in collect_lane:
        if run.get("running"):
            continue
        requests = ", ".join(f"{provider} {count}" for provider, count in sorted(run["requests"].items()))
        minutes = (parse_utc_timestamp(run["end"]) - parse_utc_timestamp(run["start"])).total_seconds() / 60
        add(
            run["end"],
            "collect",
            "bad" if run["outcome"] in ("failed", "interrupted") else ("warn" if run["failed_requests"] else "info"),
            f"Collect {'finished' if run['outcome'] in ('ok', 'partial') else run['outcome']} ({minutes:.0f} min): "
            f"{count_noun(run['new_papers'], 'new paper')}, {run['promoted']} promoted, "
            f"{count_noun(run['full_texts'], 'full text')}"
            + (f"; requests: {requests}" if requests else "")
            + (f"; {count_noun(run['failed_requests'], 'failed request')}" if run["failed_requests"] else ""),
            detail=run.get("note"),
        )
    for published_report in load_reports_published_since(connection, window_text):
        add(
            published_report.published_at,
            "report",
            "good" if published_report.synthesis_status != "fallback" else "warn",
            f"Report {published_report.report_date} published: {count_noun(published_report.paper_count, 'paper')}, overview "
            f"{published_report.synthesis_status or 'none'}",
            detail=_shorten(published_report.fallback_reason),
        )
    for service_failure in load_service_failures_since(connection, window_text):
        add(
            service_failure.last_failure_at,
            "outage",
            "bad",
            f"{service_failure.service} unavailable: {_shorten(service_failure.last_error)}",
        )
    for step in activity.steps_by_id.values():
        if step.step == "job" and step.outcome in ("retry", "released", "paused") and step.finished_at:
            add(
                format_utc_timestamp(step.finished_at),
                "job_retry",
                "warn",
                f"Job {step.detail.get('job_id')} ended with '{step.outcome}'",
                detail=step.note,
            )
        if step.is_interrupted and step.parent_activity_id is None:
            add(
                format_utc_timestamp(step.latest_moment()),
                "interrupted",
                "bad",
                f"{step.component} run (process {step.process_id}) stopped without finishing (killed or "
                "crashed); its work resumes on the next run",
            )
        if step.step == "run" and step.component == "work":
            add(
                format_utc_timestamp(step.started_at),
                "worker",
                "info",
                f"Worker started (process {step.process_id})",
            )
            if step.finished_at:
                add(
                    format_utc_timestamp(step.finished_at),
                    "worker",
                    "info",
                    f"Worker stopped after {_completed_jobs(step.detail.get('completed_jobs', 0))}",
                )
    events.sort(key=lambda event: event["at"], reverse=True)
    return events[:MAXIMUM_EVENTS]


def _day_totals(
    connection: sqlite3.Connection, app_config: AppConfig, *, window_start: datetime, now: datetime
) -> list[dict[str, Any]]:
    """Totals per local day (report timezone) for every day the window touches, newest first."""
    report_timezone = app_config.report_timezone
    first_day, last_day = window_start.astimezone(report_timezone).date(), now.astimezone(report_timezone).date()
    days = []
    day = last_day
    while day >= first_day:
        day_start = datetime.combine(day, datetime.min.time(), tzinfo=report_timezone)
        start_text = format_utc_timestamp(day_start)
        end_text = format_utc_timestamp(day_start + timedelta(days=1))
        call_counts: defaultdict[str, int] = defaultdict(int)
        model_seconds = 0.0
        for outcome_totals in summarize_model_calls_by_outcome_between(connection, start_text, end_text):
            call_counts[outcome_totals.outcome] += outcome_totals.call_count
            model_seconds += outcome_totals.total_seconds
        days.append(
            {
                "date": day.isoformat(),
                "readings": count_reviews_completed_between(connection, start_text, end_text),
                "model_hours": round(model_seconds / 3600, 1),
                "model_calls": sum(call_counts.values()),
                "rejected_calls": sum(count for outcome, count in call_counts.items() if outcome != "ok"),
                "new_papers": count_papers_discovered_between(connection, start_text, end_text, end_is_inclusive=False),
                "promoted": count_promotions_between(connection, start_text, end_text, end_is_inclusive=False),
                "requests": count_outbound_requests_between(connection, start_text, end_text),
            }
        )
        day -= timedelta(days=1)
    return days


def _shorten(text: str | None) -> str | None:
    if not text:
        return None
    return text if len(text) <= MAXIMUM_ERROR_CHARACTERS else text[: MAXIMUM_ERROR_CHARACTERS - 1] + "…"


def _completed_jobs(count: object) -> str:
    return (
        count_noun(count, "completed job")
        if isinstance(count, int) and not isinstance(count, bool)
        else "? completed jobs"
    )
