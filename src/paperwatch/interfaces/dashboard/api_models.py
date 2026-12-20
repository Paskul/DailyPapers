"""GET /api/v1/models (docs/DASHBOARD_API.md): calls, tokens, cost, outcomes and durations per model and role."""

from __future__ import annotations

from dataclasses import asdict
from datetime import timedelta
from typing import Any

from paperwatch.core.clock import format_utc_timestamp
from paperwatch.interfaces.dashboard.api_overview import describe_models, describe_spend
from paperwatch.interfaces.dashboard.api_values import ApiRequest
from paperwatch.interfaces.dashboard.batch_work import describe_batch_work
from paperwatch.storage.dashboard_model_queries import (
    count_model_outcomes,
    load_model_duration_percentiles,
    load_model_usage_by_day,
)
from paperwatch.storage.dashboard_overview_queries import load_service_states


def build_model_usage(request: ApiRequest) -> dict[str, Any]:
    days = request.integer("days", default=14, minimum=1, maximum=90)
    since = format_utc_timestamp(request.now - timedelta(days=days))
    states = {state.service: state for state in load_service_states(request.connection)}
    return {
        "since": since,
        "days": days,
        "models": describe_models(request.app_config, states, request.now),
        "spend": describe_spend(request),
        "batch_work": describe_batch_work(request.connection, now=request.now),
        "by_day": [asdict(day) for day in load_model_usage_by_day(request.connection, since)],
        "outcomes": [asdict(outcome) for outcome in count_model_outcomes(request.connection, since)],
        "durations": [asdict(duration) for duration in load_model_duration_percentiles(request.connection, since)],
    }
