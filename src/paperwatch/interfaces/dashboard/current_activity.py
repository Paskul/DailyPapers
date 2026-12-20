"""The dashboard's "now" panel: what the worker, the collector, the report, and the model server are doing.

Each part prefers the activity log (exact steps) and falls back to what other tables record when the log does not
show the work (for example a job claimed by a process that has not logged a step yet):
  worker     a running job with a fresh lease, the reading stages it has saved, and the end of the last model call
             (one inference at a time, so the current call started when the previous one ended);
  collector  systemd's state of the collect service, else outbound requests in the last few minutes;
  report     the report row and the inference reservation the writer takes;
  model      the outage bookkeeping (service_state) and the model-call log.
Every part has a `source` ("activity", "inferred", or "systemd") so the page can say how sure it is.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta
from typing import Any

from paperwatch.config import AppConfig
from paperwatch.config.unit_names import (
    DAILY_COLLECT_SERVICE,
    DAILY_REPORT_SERVICE,
    DAILY_WORKER_SERVICE,
)
from paperwatch.core.clock import format_utc_timestamp, parse_utc_timestamp
from paperwatch.core.plurals import count_noun
from paperwatch.interfaces.dashboard.activity_rows import ActivityStep, ActivityTree
from paperwatch.interfaces.dashboard.schedule_state import ScheduleState, ServiceState
from paperwatch.models.service_guard import MODEL_SERVICE_NAME
from paperwatch.storage.dashboard_current_queries import (
    RunningJob,
    count_model_calls_by_outcome_since,
    find_earliest_queued_job_due_time,
    find_latest_outbound_request_start,
    load_last_successful_model_call_with_duration,
    load_latest_model_call_timing,
    load_latest_report_summary,
    load_model_calls_of_job,
    load_running_jobs,
    load_saved_reading_stage_keys,
)
from paperwatch.storage.dashboard_lookups import load_paper_titles
from paperwatch.storage.dispatch_order import PRIORITY_CLASS_LABELS, JobPriorityClass
from paperwatch.storage.inference_reservations import find_active_inference_reservation
from paperwatch.storage.service_health import read_service_health_state

RECENT_REQUEST_WINDOW = timedelta(minutes=3)  # requests this recent mean a collect is probably running
JOB_KIND_LABELS = {
    "review_paper": "Reading",
    "select_references": "Choosing references",
    "compare_reviews": "Comparing two reviews",
    "reassess_topic": "Re-assessing a saved reading for a new or changed topic",
    "suggest_phrases": "Suggesting search phrases for a topic",
}
COLLECT_STAGE_LABELS = {
    "seeds": "Syncing seed papers (Zotero / CSL JSON)",
    "fixtures": "Importing recorded papers",
    "current_releases": "Polling arXiv feeds and recent OpenAlex",
    "historical_search": "Historical search",
    "gap_searches": "Gap searches requested by the research role",
    "references": "Fetching references",
    "expansion": "Citing, similar and recommended papers",
    "screening": "Screening and promoting candidates (CPU)",
    "retention": "Deleting old candidates that never mattered",
    "follow_up": "Queueing follow-up work",
    "source_text": "Downloading and extracting full text",
}
REPORT_STAGE_LABELS = {
    "freeze": "Freezing the report's selection",
    "synthesize": "Writing the overview",
    "publish": "Publishing the report file",
}


def describe_now(
    connection: sqlite3.Connection,
    app_config: AppConfig,
    *,
    now: datetime,
    activity: ActivityTree,
    schedule: ScheduleState,
    next_report_cutoff: datetime,
    last_collect_run: dict[str, Any] | None,
) -> dict[str, Any]:
    model_part = describe_model_server(connection, now=now)
    worker_part = describe_worker(
        connection, now=now, activity=activity, schedule=schedule, model_paused=model_part["state"] == "paused"
    )
    model_part["state"] = (
        "busy" if worker_part["state"] == "working" or _report_is_writing(activity) else model_part["state"]
    )
    return {
        "worker": worker_part,
        "collector": describe_collector(
            connection, now=now, activity=activity, schedule=schedule, last_collect_run=last_collect_run
        ),
        "report": describe_report(
            connection, app_config, now=now, activity=activity, schedule=schedule, next_report_cutoff=next_report_cutoff
        ),
        "model": model_part,
    }


# --------------------------------------------------------------------------------------------------------------------
# Worker
# --------------------------------------------------------------------------------------------------------------------


def describe_worker(
    connection: sqlite3.Connection,
    *,
    now: datetime,
    activity: ActivityTree,
    schedule: ScheduleState,
    model_paused: bool,
) -> dict[str, Any]:
    now_text = format_utc_timestamp(now)
    running_jobs = load_running_jobs(connection, now_text)
    titles = load_paper_titles(connection, [job.paper_id for job in running_jobs])
    service_state = schedule.service(DAILY_WORKER_SERVICE)
    worker_runs = activity.running_roots("work")
    jobs_in_activity: dict[str, list[ActivityStep]] = {}
    for worker_run in worker_runs:
        chain = worker_run.running_chain()
        job_steps = [step for step in chain if step.step == "job"]
        if job_steps:
            jobs_in_activity[job_steps[0].detail.get("job_id", "")] = chain
    # A `work --once` job has no run row: its job row is a root of its own.
    for job_root in activity.roots_of("work", "job"):
        if job_root.is_running:
            jobs_in_activity.setdefault(job_root.detail.get("job_id", ""), job_root.running_chain())

    current_jobs = []
    for running_job in running_jobs:
        job_chain = jobs_in_activity.get(running_job.job_id)
        current_jobs.append(
            _describe_job_from_activity(running_job, job_chain, titles, now)
            if job_chain
            else _describe_job_inferred(connection, running_job, titles, now)
        )

    if current_jobs:
        state = "working"
    elif model_paused:
        state = "paused"
    elif worker_runs or (service_state is not None and service_state.is_running):
        state = "idle"
    elif service_state is not None:
        state = "stopped"
    else:
        state = "not_running"
    return {
        "state": state,
        "jobs": current_jobs,
        "processes": [
            {"process_id": run.process_id, "since": format_utc_timestamp(run.started_at)} for run in worker_runs
        ],
        "service": _describe_service(service_state),
        "next_due_at": find_earliest_queued_job_due_time(connection),
        "source": "activity" if jobs_in_activity or worker_runs else ("inferred" if current_jobs else "systemd"),
    }


def _describe_job_from_activity(
    running_job: RunningJob, chain: list[ActivityStep], titles: dict[str, str], now: datetime
) -> dict[str, Any]:
    steps = []
    progress = None
    for activity_step in chain:
        if activity_step.step == "run":
            continue
        label = describe_activity_step(activity_step)
        step_entry = {"label": label, "since": format_utc_timestamp(activity_step.started_at)}
        if activity_step.step == "model_call" and activity_step.detail.get("timeout_seconds"):
            step_entry["deadline"] = format_utc_timestamp(
                activity_step.started_at + timedelta(seconds=activity_step.detail["timeout_seconds"])
            )
        if activity_step.step == "reading_stage" and activity_step.detail.get("stage") == "section":
            progress = {
                "done": activity_step.detail.get("position", 1) - 1,
                "total": activity_step.detail.get("sections_to_read", 0) + 2,  # + synthesis + assessment
                "label": "sections, then synthesis and topic assessment",
            }
        elif activity_step.step == "reading_stage" and activity_step.detail.get("stage") == "synthesis":
            notes = activity_step.detail.get("section_notes", 0)
            progress = {"done": notes, "total": notes + 2, "label": "synthesis, then topic assessment"}
        elif activity_step.step == "reading_stage" and activity_step.detail.get("stage") == "topic_assessment":
            progress = {"done": 1, "total": 2, "label": "topic assessment (last step)"}
        steps.append(step_entry)
    job_step = next((step for step in chain if step.step == "job"), None)
    return _job_summary(
        running_job,
        titles,
        steps=steps,
        progress=progress,
        source="activity",
        since=format_utc_timestamp(job_step.started_at) if job_step else None,
    )


def _describe_job_inferred(
    connection: sqlite3.Connection, running_job: RunningJob, titles: dict[str, str], now: datetime
) -> dict[str, Any]:
    """Without the activity log: saved stages tell how far the reading got; the last model call's end tells
    when the current call began (one inference at a time)."""
    saved_stage_keys = (
        load_saved_reading_stage_keys(connection, running_job.paper_id, running_job.input_version)
        if running_job.paper_id
        else []
    )
    saved_section_count = sum(key.startswith("section:") for key in saved_stage_keys)
    synthesis_saved = "synthesis" in saved_stage_keys
    job_calls = load_model_calls_of_job(connection, running_job.job_id)
    last_call_overall = load_latest_model_call_timing(connection)
    call_since = None
    if last_call_overall is not None:
        call_since = parse_utc_timestamp(last_call_overall.started_at) + timedelta(
            seconds=last_call_overall.duration_seconds
        )
    if running_job.kind != "review_paper":
        stage_label = "Model call in progress"
    elif synthesis_saved:
        stage_label = "Topic assessment (the synthesis is saved)"
    elif saved_section_count:
        stage_label = f"{count_noun(saved_section_count, 'section note')} saved; now the next section or the synthesis"
    elif str(running_job.input_version).startswith("abstract_only"):
        stage_label = "Review from the abstract"
    else:
        stage_label = "First reading stage"
    last_job_call = job_calls[-1] if job_calls else None
    if last_job_call is not None and last_job_call.outcome != "ok":
        stage_label += f" — repair after a rejected answer ({last_job_call.outcome.replace('_', ' ')})"
    steps = [{"label": stage_label, "since": format_utc_timestamp(call_since) if call_since else None}]
    ok_calls = sum(call.outcome == "ok" for call in job_calls)
    return _job_summary(
        running_job,
        titles,
        steps=steps,
        source="inferred",
        progress={
            "done": saved_section_count + synthesis_saved,
            "total": None,
            "label": f"{count_noun(len(job_calls), 'model call')} so far, {ok_calls} accepted",
        },
        since=job_calls[0].started_at if job_calls else None,
    )


def _counted(count: object, noun: str) -> str:
    """A count from an activity step's detail with its noun; the detail is written by paperwatch, but an older or
    damaged row may lack the number."""
    return count_noun(count, noun) if isinstance(count, int) and not isinstance(count, bool) else f"? {noun}s"


def _job_summary(
    running_job: RunningJob,
    titles: dict[str, str],
    *,
    steps: list[dict[str, Any]],
    progress: dict[str, Any] | None,
    source: str,
    since: str | None,
) -> dict[str, Any]:
    return {
        "job_id": running_job.job_id,
        "kind": running_job.kind,
        "kind_label": JOB_KIND_LABELS.get(running_job.kind, running_job.kind),
        "paper_id": running_job.paper_id,
        "title": titles.get(running_job.paper_id) if running_job.paper_id else None,
        "class_label": priority_class_label(running_job.priority),
        "attempt": running_job.attempts,
        "max_attempts": running_job.max_attempts,
        "since": since,
        "steps": steps,
        "progress": progress,
        "source": source,
    }


def describe_activity_step(activity_step: ActivityStep) -> str:
    """One line for a step, e.g. 'Section 3 of 7' or 'Model call: section_reader (repair)'."""
    detail = activity_step.detail
    if activity_step.step == "job":
        return (
            f"{JOB_KIND_LABELS.get(str(detail.get('kind')), detail.get('kind', 'job'))} — attempt "
            f"{detail.get('attempt', '?')}/{detail.get('max_attempts', '?')}"
        )
    if activity_step.step == "reading_stage":
        stage = detail.get("stage")
        if stage == "section":
            label = f"Section {detail.get('position', '?')} of {detail.get('sections_to_read', '?')}"
            if detail.get("section_count") and detail.get("section_count") != detail.get("sections_to_read"):
                label += f" (paper has {detail['section_count']} sections)"
            return label
        if stage == "synthesis":
            notes = detail.get("section_notes", 0)
            return (
                f"Synthesis from {_counted(notes, 'section note')}"
                if notes
                else f"Review ({str(detail.get('coverage', 'text')).replace('_', ' ')})"
            )
        if stage == "topic_assessment":
            return f"Topic assessment ({_counted(detail.get('topic_count'), 'topic')})"
        return f"Reading stage {stage}"
    if activity_step.step == "model_call":
        return f"Model call: {detail.get('role', '?')}" + (" (repair)" if detail.get("repair") else "")
    if activity_step.component == "collect":
        return COLLECT_STAGE_LABELS.get(activity_step.step, activity_step.step.replace("_", " "))
    if activity_step.component == "report":
        return REPORT_STAGE_LABELS.get(activity_step.step, activity_step.step.replace("_", " "))
    return activity_step.step.replace("_", " ")


# --------------------------------------------------------------------------------------------------------------------
# Collector, report, model server
# --------------------------------------------------------------------------------------------------------------------


def describe_collector(
    connection: sqlite3.Connection,
    *,
    now: datetime,
    activity: ActivityTree,
    schedule: ScheduleState,
    last_collect_run: dict[str, Any] | None,
) -> dict[str, Any]:
    service_state = schedule.service(DAILY_COLLECT_SERVICE)
    running_runs = activity.running_roots("collect")
    if running_runs:
        chain = running_runs[-1].running_chain()
        return {
            "state": "running",
            "since": format_utc_timestamp(chain[0].started_at),
            "source": "activity",
            "steps": [
                {"label": describe_activity_step(step), "since": format_utc_timestamp(step.started_at)}
                for step in chain[1:]
            ],
            "service": _describe_service(service_state),
            "last_run": last_collect_run,
        }
    recent_request = find_latest_outbound_request_start(connection, format_utc_timestamp(now - RECENT_REQUEST_WINDOW))
    if service_state is not None and service_state.active_state == "activating":
        state, source = "running", "systemd"
    elif recent_request:
        state, source = "running", "inferred"
    else:
        state, source = "idle", "activity"
    return {
        "state": state,
        "since": service_state.main_started_at if service_state and state == "running" else None,
        "source": source,
        "steps": [{"label": f"Requests in progress (latest {recent_request})", "since": None}]
        if recent_request and state == "running"
        else [],
        "service": _describe_service(service_state),
        "last_run": last_collect_run,
    }


def describe_report(
    connection: sqlite3.Connection,
    app_config: AppConfig,
    *,
    now: datetime,
    activity: ActivityTree,
    schedule: ScheduleState,
    next_report_cutoff: datetime,
) -> dict[str, Any]:
    latest_report = load_latest_report_summary(connection)
    reservation = find_active_inference_reservation(connection, now)
    running_runs = activity.running_roots("report")
    service_state = schedule.service(DAILY_REPORT_SERVICE)
    steps = []
    if running_runs:
        steps = [
            {"label": describe_activity_step(step), "since": format_utc_timestamp(step.started_at)}
            for step in running_runs[-1].running_chain()[1:]
        ]
    if running_runs or (service_state is not None and service_state.active_state == "activating"):
        state = "publishing"
    elif latest_report is not None and latest_report.status != "published":
        state = "unfinished"  # a crash left it writing/pending; the next `report` run resumes it
    else:
        state = "waiting"
    return {
        "state": state,
        "steps": steps,
        "next_cutoff": format_utc_timestamp(next_report_cutoff),
        "next_report_date": next_report_cutoff.astimezone(app_config.report_timezone).date().isoformat(),
        "writer_reservation_until": format_utc_timestamp(reservation.reserved_until) if reservation else None,
        "latest": {
            "report_date": latest_report.report_date,
            "status": latest_report.status,
            "synthesis_status": latest_report.synthesis_status,
            "published_at": latest_report.published_at,
            "output_path": latest_report.output_path,
            "papers": latest_report.paper_count,
        }
        if latest_report
        else None,
        "service": _describe_service(service_state),
    }


def describe_model_server(connection: sqlite3.Connection, *, now: datetime) -> dict[str, Any]:
    health = read_service_health_state(connection, MODEL_SERVICE_NAME)
    paused_until = health.pause_end_at(now)
    last_ok = load_last_successful_model_call_with_duration(connection)
    return {
        "state": "paused" if paused_until else "idle",
        "paused_until": format_utc_timestamp(paused_until) if paused_until else None,
        "consecutive_failures": health.consecutive_failures,
        "last_error": health.last_error if paused_until else None,
        "last_ok_call": {
            "at": last_ok.started_at,
            "role": last_ok.role_name,
            "minutes": round(last_ok.duration_seconds / 60, 1),
        }
        if last_ok
        else None,
        "calls_last_24h": count_model_calls_by_outcome_since(
            connection, format_utc_timestamp(now - timedelta(hours=24))
        ),
    }


def _report_is_writing(activity: ActivityTree) -> bool:
    return any(step.step == "synthesize" for run in activity.running_roots("report") for step in run.running_chain())


def _describe_service(service_state: ServiceState | None) -> dict[str, Any] | None:
    if service_state is None:
        return None
    return {
        "unit": service_state.unit_name,
        "scope": service_state.scope,
        "active_state": service_state.active_state,
        "sub_state": service_state.sub_state,
        "since": service_state.main_started_at,
    }


def priority_class_label(priority: int) -> str:
    try:
        return PRIORITY_CLASS_LABELS[JobPriorityClass(priority)]
    except ValueError:
        return f"class {priority}"
