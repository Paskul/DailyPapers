"""GET /api/v1/overview: is it healthy, what is it doing, what did it find today (docs/DASHBOARD_API.md).

The current activity, the next scheduled events and the estimate come from the dashboard snapshot (the same objects
the timeline shows), so the overview never computes a second version of them.
"""

from __future__ import annotations

import functools
import sqlite3
from collections.abc import Mapping
from dataclasses import asdict, replace
from datetime import datetime, timedelta
from typing import Any

from paperwatch import __version__
from paperwatch.config import AppConfig
from paperwatch.core.clock import format_utc_timestamp
from paperwatch.core.plurals import count_noun
from paperwatch.interfaces.dashboard.api_triage import load_triage_overview
from paperwatch.interfaces.dashboard.api_values import ApiRequest
from paperwatch.interfaces.dashboard.batch_work import describe_batch_work
from paperwatch.models.registry import MODEL_SERVICE_NAME_PREFIX, model_service_name
from paperwatch.models.spend_limits import read_hosted_spend, spend_periods_at
from paperwatch.providers.provider_pauses import (
    PROVIDER_SERVICE_NAME_PREFIX,
    parse_provider_service_name,
    pause_from_health_state,
    route_display_name,
)
from paperwatch.providers.provider_rules import load_provider_access_rules
from paperwatch.storage.dashboard_overview_queries import (
    OK_REQUEST_OUTCOMES,
    ServiceStateRecord,
    count_day_funnel,
    count_jobs_failed_since,
    count_open_jobs,
    count_promotions_by_reason,
    count_provider_requests_since,
    count_report_items,
    find_latest_report_date,
    load_jobs_failed_since,
    load_provider_cost_spent,
    load_provider_requests_reserved,
    load_report_headline_items,
    load_service_states,
)
from paperwatch.storage.dashboard_triage_queries import count_notes_by_topic_key_between, count_ratings_made_between
from paperwatch.storage.hosted_call_reservations import ReservedSpend
from paperwatch.storage.process_liveness import is_process_token_alive
from paperwatch.storage.promotion_exclusions import count_stored_exclusions_by_kind
from paperwatch.storage.service_health import read_service_health_state
from paperwatch.storage.unwritable_notes import UnwritableNoteCounts, count_rows_with_unwritable_notes

ALERT_WINDOW = timedelta(hours=24)
HEADLINE_ITEM_COUNT = 5
NEXT_EVENT_COUNT = 6
FAILED_JOB_SAMPLE = 5


def build_overview(request: ApiRequest, snapshot: Mapping[str, Any]) -> dict[str, Any]:
    connection, app_config, now = request.connection, request.app_config, request.now
    periods = spend_periods_at(now, app_config.report_timezone)
    local_today = now.astimezone(app_config.report_timezone).date().isoformat()
    day_start, next_day_start = format_utc_timestamp(periods.day_start), format_utc_timestamp(periods.next_day_start)
    funnel = count_day_funnel(connection, day_start, next_day_start)
    triage = load_triage_overview(connection)
    noted_by_topic = count_notes_by_topic_key_between(connection, day_start, next_day_start)
    service_states = {state.service: state for state in load_service_states(connection)}
    plan = snapshot.get("plan", {})
    latest_report_date = find_latest_report_date(connection)
    return {
        "generated_at": format_utc_timestamp(now),
        "version": __version__,
        "timezone": app_config.report.timezone,
        "banner": app_config.display.banner,
        "local_date": local_today,
        "now": snapshot.get("now", {}),
        "next_events": [moment for moment in plan.get("moments", []) if not moment.get("past")][:NEXT_EVENT_COUNT],
        "estimate": plan.get("estimate"),
        "budgets": plan.get("budgets", []),
        "queue": [asdict(open_jobs) for open_jobs in count_open_jobs(connection)],
        "batch_work": describe_batch_work(connection, now=now),
        "funnel": {
            **asdict(funnel),
            # on the short lists now (as of the last promotion run), and abstracts rated today; None with triage off
            "shortlisted": None if triage is None else triage["listed"],
            "triaged": None if triage is None else count_ratings_made_between(connection, day_start, next_day_start),
            # noted, not read today: relevant by title, but no abstract and no text to read
            "noted": sum(noted_by_topic.values()),
            "noted_by_topic": noted_by_topic,
            "in_report": count_report_items(connection, local_today),
            # today's promotions per reason; "new_release" is the new-release share of the reading slots
            "promoted_by_reason": count_promotions_by_reason(connection, day_start, next_day_start),
            # papers kept out of the ranking pools at the last promotion, per rule (not per day)
            "excluded_by_kind": count_stored_exclusions_by_kind(connection),
        },
        "triage": triage,
        "models": describe_models(app_config, service_states, now),
        "spend": describe_spend(request),
        "alerts": describe_alerts(request, service_states),
        "latest_report": None
        if latest_report_date is None
        else {
            "report_date": latest_report_date,
            "items": [
                asdict(item) for item in load_report_headline_items(connection, latest_report_date, HEADLINE_ITEM_COUNT)
            ],
        },
    }


def _is_paused(state: ServiceStateRecord | None, now: datetime) -> bool:
    return state is not None and state.paused_until is not None and state.paused_until > format_utc_timestamp(now)


def describe_models(
    app_config: AppConfig, service_states: Mapping[str, ServiceStateRecord], now: datetime
) -> list[dict[str, Any]]:
    """Each configured model: where it runs, which roles it runs, and whether it is paused after failures."""
    described = []
    for model_name, model_settings in sorted(app_config.models_by_name.items()):
        state = service_states.get(model_service_name(model_name))
        paused = _is_paused(state, now)
        described.append(
            {
                "name": model_name,
                "backend": model_settings.backend,
                "model": model_settings.model or model_settings.model_alias,
                "hosted": model_settings.is_hosted,
                "roles": sorted(
                    role_name for role_name, limits in app_config.role_limits.items() if limits.model == model_name
                ),
                "state": "paused" if paused else "available",
                "paused_until": state.paused_until if paused and state else None,
                "consecutive_failures": state.consecutive_failures if state else 0,
                "last_error": state.last_error if state else None,
                "last_failure_at": state.last_failure_at if state else None,
                "last_success_at": state.last_success_at if state else None,
            }
        )
    return described


def _spend_parts(total_usd: float, reserved: ReservedSpend) -> dict[str, float]:
    """What a period's counted spend is made of: answered calls (their cost is known), and the worst cases reserved
    for calls running now and for calls whose outcome is unknown."""
    return {
        "answered_usd": round(max(0.0, total_usd - reserved.total_usd), 4),
        "running_usd": round(reserved.running_usd, 4),
        "unknown_usd": round(reserved.unknown_usd, 4),
    }


def describe_spend(request: ApiRequest) -> dict[str, Any]:
    app_config = request.app_config
    # The same liveness check as `paperwatch status`: a reservation whose process died counts as unknown, not running.
    spend = read_hosted_spend(
        request.connection,
        request.now,
        app_config.report_timezone,
        functools.partial(is_process_token_alive, app_config.process_run_dir),
    )
    return {
        "hosted_models_enabled": app_config.hosted_models_enabled,
        "today_usd": round(spend.today_usd, 4),
        "this_month_usd": round(spend.this_month_usd, 4),
        "today_parts": _spend_parts(spend.today_usd, spend.reserved_today),
        "this_month_parts": _spend_parts(spend.this_month_usd, spend.reserved_this_month),
        # submitted batch requests without a result yet, at most: counted against the limits, not yet spent
        "may_still_arrive_usd": round(spend.unanswered_batch_usd, 4),
        "daily_limit_usd": app_config.spend.daily_limit_usd,
        "monthly_limit_usd": app_config.spend.monthly_limit_usd,
        "day_starts_at": format_utc_timestamp(spend.periods.day_start),
        "month_starts_at": format_utc_timestamp(spend.periods.month_start),
    }


def describe_alerts(request: ApiRequest, service_states: Mapping[str, ServiceStateRecord]) -> list[dict[str, Any]]:
    """What needs the operator: each alert has a kind, a severity (warning | error), a subject and a message."""
    connection, app_config, now = request.connection, request.app_config, request.now
    since = format_utc_timestamp(now - ALERT_WINDOW)
    triage = load_triage_overview(connection)
    alerts: list[dict[str, Any]] = []
    failed_job_count = count_jobs_failed_since(connection, since)
    if failed_job_count:
        alerts.append(
            {
                "kind": "failed_jobs",
                "severity": "error",
                "subject": "jobs",
                "message": f"{count_noun(failed_job_count, 'job')} failed for good in the last 24 hours",
                "count": failed_job_count,
                "latest": [asdict(job) for job in load_jobs_failed_since(connection, since, FAILED_JOB_SAMPLE)],
            }
        )
    for request_count in count_provider_requests_since(connection, since):
        if request_count.outcome in OK_REQUEST_OUTCOMES:
            continue
        alerts.append(
            {
                "kind": "provider_errors",
                "severity": "warning",
                "subject": request_count.provider_name,
                "message": f"{count_noun(request_count.request_count, 'request')} ended '{request_count.outcome}' in the last "
                "24 hours",
                "count": request_count.request_count,
                "last_at": request_count.last_started_at,
                "last_error": request_count.last_error_message,
            }
        )
    for service_name, state in service_states.items():
        if _is_paused(state, now):
            alerts.append(describe_pause_alert(connection, service_name, state, now))
    alerts.extend(_budget_alerts(request))
    unwritable_notes = count_rows_with_unwritable_notes(connection)
    if unwritable_notes.total:
        alerts.append(
            {
                "kind": "notes_never_written",
                "severity": "error",
                "subject": "notes",
                "message": describe_unwritable_notes(unwritable_notes),
                "count": unwritable_notes.total,
            }
        )
    if app_config.hosted_models_enabled:
        spend = describe_spend(request)
        for period, spent, limit in (
            ("today", spend["today_usd"], spend["daily_limit_usd"]),
            ("this month", spend["this_month_usd"], spend["monthly_limit_usd"]),
        ):
            may_still_arrive = spend["may_still_arrive_usd"]
            if spent + may_still_arrive >= limit:  # the same rule that stops hosted calls (models.spend_limits)
                pending_text = f" (plus up to ${may_still_arrive:.2f} from batches)" if may_still_arrive else ""
                alerts.append(
                    {
                        "kind": "spend_limit_reached",
                        "severity": "error",
                        "subject": "hosted models",
                        "message": f"hosted spend {period} ${spent:.2f}{pending_text} reached its limit "
                        f"${limit:.2f}; hosted calls wait for the next period",
                    }
                )
    fallback_count = triage["topics_fell_back"] if triage else 0
    if fallback_count:
        alerts.append(
            {
                "kind": "triage_fell_back",
                "severity": "warning",
                "subject": "abstract triage",
                "message": f"{count_noun(fallback_count, 'topic')} fell back to the fused order at the last collect: "
                f"their abstract ratings waited longer than {app_config.triage.max_wait_hours:g} hours "
                "([screening.triage] max_wait_hours), so papers were promoted without them",
                "count": fallback_count,
            }
        )
    if not app_config.extractor.image:
        alerts.append(
            {
                "kind": "extractor_missing",
                "severity": "warning",
                "subject": "extractor",
                "message": "no PDF extractor image is set up, so papers are read from their abstracts only",
            }
        )
    return alerts


def describe_unwritable_notes(counts: UnwritableNoteCounts) -> str:
    """What `paperwatch status` says of rows whose notes are never written, as one alert message (counts only)."""
    return (
        f"Notes never written: {count_noun(counts.reviews, 'review')} and "
        f"{count_noun(counts.comparisons, 'comparison')} have an id that is not an internal id, so the database was "
        "changed outside paperwatch; the log names each row"
    )


def describe_pause_alert(
    connection: sqlite3.Connection, service_name: str, state: ServiceStateRecord, now: datetime
) -> dict[str, Any]:
    """The alert of a paused model, provider or provider operation. A provider's subject is its route in words
    ("OpenAlex semantic search") and its message the sentence `paperwatch status` prints, without the error text,
    which stays in `last_error` (the status-level answer never carries it)."""
    failures = count_noun(state.consecutive_failures, "failure")
    if service_name.startswith(PROVIDER_SERVICE_NAME_PREFIX):
        pause = pause_from_health_state(read_service_health_state(connection, service_name), now)
        provider_name, operation = parse_provider_service_name(service_name)
        if pause is not None and (operation is not None or pause.consecutive_failures > 0):
            message = replace(pause, last_error=None).describe()
        else:
            message = f"{route_display_name(provider_name, operation)} is paused until {state.paused_until}"
        return {
            "kind": "provider_paused",
            "severity": "warning",
            "subject": route_display_name(provider_name, operation),
            "message": message,
            "provider_name": provider_name,
            "operation": operation,
            "paused_until": state.paused_until,
            "last_error": state.last_error,
        }
    return {
        "kind": "model_paused" if service_name.startswith(MODEL_SERVICE_NAME_PREFIX) else "provider_paused",
        "severity": "warning",
        "subject": service_name,
        "message": f"paused until {state.paused_until} after {failures}",
        "paused_until": state.paused_until,
        "last_error": state.last_error,
    }


def _budget_alerts(request: ApiRequest) -> list[dict[str, Any]]:
    budget_date = request.now.date().isoformat()  # provider budgets count UTC days
    reserved = load_provider_requests_reserved(request.connection, budget_date)
    spent = load_provider_cost_spent(request.connection, budget_date)
    alerts = []
    for provider_name, rule in sorted(load_provider_access_rules().providers.items()):
        if reserved.get(provider_name, 0) >= rule.daily_request_budget:
            alerts.append(
                {
                    "kind": "budget_exhausted",
                    "severity": "warning",
                    "subject": provider_name,
                    "message": f"all {rule.daily_request_budget} requests of today's budget are used",
                }
            )
        if rule.daily_cost_allowance is not None and sum(spent.get(provider_name, {}).values()) >= (
            rule.daily_cost_allowance
        ):
            alerts.append(
                {
                    "kind": "budget_exhausted",
                    "severity": "warning",
                    "subject": provider_name,
                    "message": "today's cost allowance is spent",
                }
            )
    return alerts
