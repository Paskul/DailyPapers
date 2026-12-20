"""GET /api/v1/activity, /api/v1/activity/log, /api/v1/activity/jobs and /api/v1/activity/providers
(docs/DASHBOARD_API.md). The timeline itself is the dashboard snapshot, unchanged."""

from __future__ import annotations

from dataclasses import asdict
from datetime import timedelta
from typing import Any

from paperwatch.core.clock import format_utc_timestamp
from paperwatch.interfaces.dashboard.api_values import (
    ApiRequest,
    encode_cursor,
    page_of,
    parsed_json,
    require_table_cursor,
)
from paperwatch.providers.provider_pauses import (
    ProviderPause,
    load_paused_operations_of_provider,
    operation_display_name,
    pause_from_health_state,
    provider_display_name,
    provider_service_name,
)
from paperwatch.providers.provider_rules import load_provider_access_rules
from paperwatch.storage.dashboard_activity_queries import load_activity_log_page, load_job_page
from paperwatch.storage.dashboard_overview_queries import (
    count_provider_requests_since,
    load_provider_cost_spent,
    load_provider_requests_reserved,
    load_service_states,
)
from paperwatch.storage.service_health import read_service_health_state

JOB_STATUSES = ("queued", "running", "waiting_for_batch", "done", "failed")
ACTIVITY_COMPONENTS = ("collect", "work", "report", "scheduler", "other")


def _without(raw_key: str, record: dict[str, Any], **parsed: Any) -> dict[str, Any]:
    """The record with its stored JSON text replaced by the parsed value."""
    return {**{key: value for key, value in record.items() if key != raw_key}, **parsed}


def build_activity_log(request: ApiRequest) -> dict[str, Any]:
    limit = request.page_size()
    cursor = require_table_cursor(request.cursor(), str, str)
    rows, has_more = page_of(
        load_activity_log_page(
            request.connection,
            component=request.choice("component", ACTIVITY_COMPONENTS),
            before_started_at=cursor[0] if cursor else None,
            before_activity_id=cursor[1] if cursor else None,
            limit=limit,
        ),
        limit,
    )
    return {
        "items": [_without("detail_json", asdict(entry), detail=parsed_json(entry.detail_json)) for entry in rows],
        "next_cursor": encode_cursor([rows[-1].started_at, rows[-1].activity_id]) if has_more else None,
        "limit": limit,
    }


def build_job_list(request: ApiRequest) -> dict[str, Any]:
    limit = request.page_size()
    cursor = require_table_cursor(request.cursor(), str, str)
    rows, has_more = page_of(
        load_job_page(
            request.connection,
            status=request.choice("status", JOB_STATUSES),
            kind=request.name("kind"),
            before_updated_at=cursor[0] if cursor else None,
            before_job_id=cursor[1] if cursor else None,
            limit=limit,
        ),
        limit,
    )
    return {
        "items": [asdict(job) for job in rows],
        "next_cursor": encode_cursor([rows[-1].updated_at, rows[-1].job_id]) if has_more else None,
        "limit": limit,
    }


def build_provider_summary(request: ApiRequest) -> dict[str, Any]:
    """Per provider: requests by outcome in the last `hours` (default 24), today's request budget and cost
    allowance (UTC day) and what is used, and whether it is paused: as a whole (`paused_until`, from the row
    `provider:<name>`) or partly (`paused_operations`, from the rows `provider:<name>/<operation>`)."""
    hours = request.integer("hours", default=24, minimum=1, maximum=24 * 14)
    since = format_utc_timestamp(request.now - timedelta(hours=hours))
    budget_date = request.now.date().isoformat()
    reserved = load_provider_requests_reserved(request.connection, budget_date)
    spent = load_provider_cost_spent(request.connection, budget_date)
    states = {state.service: state for state in load_service_states(request.connection)}
    outcomes: dict[str, dict[str, Any]] = {}
    for request_count in count_provider_requests_since(request.connection, since):
        outcomes.setdefault(request_count.provider_name, {})[request_count.outcome] = asdict(request_count)
    rules = load_provider_access_rules().providers
    providers = []
    for provider_name in sorted(set(rules) | set(outcomes) | set(reserved)):
        rule = rules.get(provider_name)
        state = states.get(provider_service_name(provider_name))
        whole_pause = (
            pause_from_health_state(read_service_health_state(request.connection, state.service), request.now)
            if state
            else None
        )
        providers.append(
            {
                "provider_name": provider_name,
                "display_name": provider_display_name(provider_name),
                "requests_by_outcome": {
                    outcome: {key: value for key, value in counts.items() if key not in ("provider_name", "outcome")}
                    for outcome, counts in outcomes.get(provider_name, {}).items()
                },
                "budget_date": budget_date,
                "requests_reserved_today": reserved.get(provider_name, 0),
                "daily_request_budget": rule.daily_request_budget if rule else None,
                "daily_request_budget_without_credential": rule.daily_request_budget_without_credential
                if rule
                else None,
                "cost_spent_today": spent.get(provider_name, {}),
                "daily_cost_allowance": rule.daily_cost_allowance if rule else None,
                "paused_until": format_utc_timestamp(whole_pause.paused_until) if whole_pause else None,
                "consecutive_failures": state.consecutive_failures if state else 0,
                "last_error": state.last_error if state else None,
                "paused_operations": [
                    describe_operation_pause(pause)
                    for pause in load_paused_operations_of_provider(request.connection, provider_name, request.now)
                ],
            }
        )
    return {"since": since, "hours": hours, "providers": providers}


def describe_operation_pause(pause: ProviderPause) -> dict[str, Any]:
    """One paused operation of a provider: the operation, its name in words, until when, after how many refusals,
    and the sentence `paperwatch status` prints for it (no error text: an operation pause is always a refusal)."""
    return {
        "operation": pause.operation,
        "operation_name": operation_display_name(pause.operation or ""),
        "paused_until": format_utc_timestamp(pause.paused_until),
        "consecutive_failures": pause.consecutive_failures,
        "message": pause.describe(),
    }
