"""GET /api/v1/status: what the pipeline is doing, for a visitor at `viewer_access = "status"` (docs/DASHBOARD_API.md).

Built by picking named fields out of the overview, never by removing fields from it, so a field added to the
overview later never reaches this answer by itself. It holds counts, times, states, configured names (models,
providers, job kinds) and messages the code composes from those: no paper title or id, no report text, no topic key
or question, nothing a model wrote, and no error text (which could quote a request).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from paperwatch.interfaces.dashboard.api_overview import build_overview
from paperwatch.interfaces.dashboard.api_values import ApiRequest

TRIAGE_SUM_FIELDS = (
    "marked_at",
    "listed",
    "rated",
    "waiting",
    "given_up",
    "empty_slots",
    "topics_fell_back",
    "jobs_open",
)
ALERT_FIELDS = ("kind", "severity", "subject", "message", "count", "paused_until")
MODEL_FIELDS = ("name", "backend", "hosted", "state", "paused_until", "consecutive_failures", "last_success_at")


def build_status(request: ApiRequest, snapshot: Mapping[str, Any]) -> dict[str, Any]:
    overview = build_overview(request, snapshot)
    now = overview.get("now") or {}
    latest_report = overview.get("latest_report")
    triage = overview.get("triage")
    return {
        "generated_at": overview["generated_at"],
        "version": overview["version"],
        "timezone": overview["timezone"],
        "local_date": overview["local_date"],
        "parts": _parts(now),
        "next_events": [_pick(moment, ("at", "kind")) for moment in overview.get("next_events", [])],
        "queue": [
            _pick(open_jobs, ("kind", "status", "job_count", "earliest_due_at")) for open_jobs in overview["queue"]
        ],
        "funnel": {
            name: value
            for name, value in overview["funnel"].items()
            if isinstance(value, int) and not isinstance(value, bool)
        },
        "triage": None if triage is None else _pick(triage, TRIAGE_SUM_FIELDS),
        "models": [_pick(model, MODEL_FIELDS) for model in overview["models"]],
        "spend": overview["spend"],
        "alerts": [_pick(alert, ALERT_FIELDS) for alert in overview["alerts"]],
        "latest_report": None if latest_report is None else {"report_date": latest_report["report_date"]},
    }


def _pick(source: Mapping[str, Any], names: tuple[str, ...]) -> dict[str, Any]:
    return {name: source.get(name) for name in names}


def _parts(now: Mapping[str, Any]) -> dict[str, Any]:
    worker = now.get("worker") or {}
    collector = now.get("collector") or {}
    last_run = collector.get("last_run") or None
    report = now.get("report") or {}
    latest = report.get("latest") or None
    model = now.get("model") or {}
    return {
        "worker": {
            "state": worker.get("state"),
            "running_jobs": len(worker.get("jobs") or []),
            "next_due_at": worker.get("next_due_at"),
        },
        "collector": {
            "state": collector.get("state"),
            "since": collector.get("since"),
            "last_run": None
            if last_run is None
            else _pick(last_run, ("start", "end", "outcome", "new_papers", "promoted", "failed_requests")),
        },
        "report": {
            "state": report.get("state"),
            "next_cutoff": report.get("next_cutoff"),
            "next_report_date": report.get("next_report_date"),
            "latest": None if latest is None else _pick(latest, ("report_date", "status", "published_at", "papers")),
        },
        "model": _pick(model, ("state", "paused_until", "consecutive_failures", "calls_last_24h")),
    }
