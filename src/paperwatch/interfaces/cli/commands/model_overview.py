"""How `status` and `doctor` describe the configured models and the hosted spend."""

from __future__ import annotations

import sqlite3
from datetime import timedelta

from paperwatch.app.context import AppContext
from paperwatch.config import REFUSAL_FALLBACK_DEFAULT
from paperwatch.core.clock import utc_now
from paperwatch.core.plurals import count_noun
from paperwatch.models.anthropic_models import PRICE_TABLE_DATE
from paperwatch.models.registry import RegisteredModel
from paperwatch.models.spend_limits import HostedSpend, read_hosted_spend
from paperwatch.storage.hosted_call_reservations import ReservedSpend
from paperwatch.storage.model_calls import count_refusals_since

REFUSAL_WINDOW_DAYS = 30


def describe_model(
    model: RegisteredModel, role_names: tuple[str, ...], *, connection: sqlite3.Connection | None = None
) -> str:
    """One line: backend, model, where it runs, its limits and price, and the roles it runs. For a hosted model
    also whether the provider's refusal fallback is on, and (given the database) its refusals of the last 30
    days."""
    description = model.backend.describe()
    capabilities = model.backend.capabilities()
    where = "HOSTED" if capabilities.hosted else "local"
    price = capabilities.price
    price_text = (
        f"; ${price.input_usd_per_mtok:g} in / ${price.output_usd_per_mtok:g} out / "
        f"${price.cache_read_usd_per_mtok:g} cache read per MTok"
        + ("" if model.settings.has_price_override else f" (price table of {PRICE_TABLE_DATE})")
        if price
        else ""
    )
    return (
        f"{description.backend_name} '{description.model_id}' at {description.endpoint} ({where}); "
        f"context {capabilities.context_window_tokens}, output up to {capabilities.max_output_tokens}, "
        f"{count_noun(capabilities.max_concurrent_requests, 'request')} at a time{price_text}; roles: "
        f"{', '.join(role_names) or 'none'}"
        + (f"; {describe_refusal_handling(model, connection)}" if capabilities.hosted else "")
    )


def describe_refusal_handling(model: RegisteredModel, connection: sqlite3.Connection | None) -> str:
    fallback_text = (
        "refusal fallback on (the provider answers a declined request with the model it recommends)"
        if model.settings.refusal_fallback == REFUSAL_FALLBACK_DEFAULT
        else "refusal fallback off"
    )
    if connection is None:
        return fallback_text
    counts = count_refusals_since(connection, model.name, utc_now() - timedelta(days=REFUSAL_WINDOW_DAYS))
    return (
        f"{fallback_text}; last {REFUSAL_WINDOW_DAYS} days: {count_noun(counts.declined_for_good, 'call')} declined for good, "
        f"{counts.answered_by_fallback} answered by a fallback model"
    )


def roles_run_by_model(app: AppContext, model_name: str) -> tuple[str, ...]:
    return tuple(
        role_name
        for role_name in sorted(app.config.role_limits)
        if app.model_registry.model_for_role(role_name).name == model_name
    )


def hosted_disclosure(role_names: tuple[str, ...]) -> str:
    """What leaves the machine when a hosted model runs these roles."""
    return (
        "each call of "
        + (", ".join(role_names) or "no role")
        + " sends the role's instructions and its input (paper titles, abstracts and passages of full text, notes "
        "and reviews made from them, and the topic questions) to the hosted service, which returns the answer; the "
        "API key is sent with every request"
    )


def any_hosted_model(app: AppContext) -> bool:
    return any(model.backend.capabilities().hosted for model in app.model_registry.models)


def read_current_hosted_spend(app: AppContext) -> HostedSpend:
    settings = app.model_call_settings
    return read_hosted_spend(app.connection, utc_now(), settings.report_timezone, settings.process_is_alive)


def describe_hosted_spend(app: AppContext, spend: HostedSpend) -> str:
    """The counted spend against the limits, and what of it is reserved for calls whose cost is not known yet."""
    limits = app.config.spend
    return (
        f"today ${spend.today_usd:.2f}{_reserved_part(spend.reserved_today)} of ${limits.daily_limit_usd:.2f}, "
        f"this month ${spend.this_month_usd:.2f}{_reserved_part(spend.reserved_this_month)} of "
        f"${limits.monthly_limit_usd:.2f} (days in {app.config.report.timezone})"
        + (
            f"; plus up to ${spend.unanswered_batch_usd:.2f} for batch requests without a result yet"
            if spend.unanswered_batch_usd
            else ""
        )
    )


def _reserved_part(reserved: ReservedSpend) -> str:
    if not reserved.total_usd:
        return ""
    return (
        f" (of which reserved at their worst case: ${reserved.running_usd:.2f} for calls running now, "
        f"${reserved.unknown_usd:.2f} for calls with an unknown outcome)"
    )
