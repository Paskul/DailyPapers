"""GET /api/v1/overview: is it healthy, what is it doing, what did it find today (docs/DASHBOARD_API.md).

The current activity, the next scheduled events and the estimate come from the dashboard snapshot (the same objects
the timeline shows), so the overview never computes a second version of them.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from dataclasses import asdict
from datetime import datetime
from typing import Any

from paperwatch import __version__
from paperwatch.app.operator_alerts import OperatorAlert, find_operator_alerts
from paperwatch.config import AppConfig
from paperwatch.core.clock import format_utc_timestamp
from paperwatch.interfaces.dashboard.api_triage import load_triage_overview
from paperwatch.interfaces.dashboard.api_values import ApiRequest
from paperwatch.interfaces.dashboard.batch_work import describe_batch_work
from paperwatch.models.registry import model_service_name
from paperwatch.models.spend_limits import read_hosted_spend, spend_periods_at
from paperwatch.storage.dashboard_overview_queries import (
    ServiceStateRecord,
    count_day_funnel,
    count_open_jobs,
    count_promotions_by_reason,
    count_report_items,
    find_latest_report_date,
    load_report_headline_items,
    load_service_states,
)
from paperwatch.storage.dashboard_triage_queries import count_abstracts_rated_between, count_notes_by_topic_key_between
from paperwatch.storage.hosted_call_reservations import ReservedSpend
from paperwatch.storage.process_liveness import is_process_token_alive
from paperwatch.storage.promotion_exclusions import count_stored_exclusions_by_kind

HEADLINE_ITEM_COUNT = 5
NEXT_EVENT_COUNT = 6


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
            # on the short lists now (as of the last promotion run), and abstracts rated today; None without a list
            "shortlisted": None if triage is None else triage["listed"],
            "triaged": None if triage is None else count_abstracts_rated_between(connection, day_start, next_day_start),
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
        "alerts": describe_alerts(request),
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


def describe_alerts(request: ApiRequest) -> list[dict[str, Any]]:
    """What needs the operator, as `paperwatch status` lists it (paperwatch.app.operator_alerts)."""
    return [_alert_json(alert) for alert in find_operator_alerts(request.connection, request.app_config, request.now)]


def _alert_json(alert: OperatorAlert) -> dict[str, Any]:
    """The fields every alert has, those of the others that it carries, and the ones of its kind."""
    optional_fields = {
        "next_step": alert.next_step,
        "count": alert.count,
        "paused_until": alert.paused_until,
        "last_error": alert.last_error,
        "topic_key": alert.topic_key,
    }
    return {
        "kind": alert.kind,
        "severity": alert.severity,
        "subject": alert.subject,
        "message": alert.message,
        **{name: value for name, value in optional_fields.items() if value is not None},
        **alert.details,
    }
