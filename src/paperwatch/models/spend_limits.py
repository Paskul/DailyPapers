"""Hosted spend so far, and the reservation that admits a hosted call only if its worst case fits under `[spend]`.

Days and months are those of the report timezone. What counts as spent in a period:
  * the cost of every answered hosted call (model_calls) and of every stored batch result not used yet;
  * the reservation of every hosted call that is running, and of every call whose outcome is unknown (it timed out,
    its connection broke after the request was sent, its process was stopped or died during it), at the call's
    worst case (models/hosted_call_worst_case.py; storage/hosted_call_reservations.py);
  * the estimated maximum of every submitted batch request without a result, and of the requests of a batch that
    turned out not to be this installation's (counted as possibly paid).

`reserve_hosted_call_within_spend_limits` decides in one write transaction (BEGIN IMMEDIATE, so it holds across
threads and processes): it reads what counts as spent, refuses the call if that plus the call's worst case would
pass a limit, and otherwise records the worst case as a reservation. roles/base.py calls it after the wait for an
inference slot, immediately before the request is sent, and sends one request per reservation (the SDK does not
retry message calls). A failure that certainly cost nothing releases the reservation; otherwise it stays.

The bound: the counted spend of a day or month never passes its limit, and the provider's bill for the hosted calls
of that period passes it only where a request cost more than its worst case. That needs a prompt with more tokens
than UTF-8 bytes plus the framing allowance, a price above the configured one (or, for a fallback attempt, above the
dearest model in the price table), or a provider that bills more than one attempt per request for a model the
table says has no fallback. Batch requests are counted at their estimated maximum (estimated prompt of 3.5
characters per token plus the whole output limit, at the batch price), so a batch adds to the bill beyond the limit
only where its prompts were larger than estimated.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from paperwatch.config import BACKEND_ANTHROPIC, ModelSettings, SpendSettings
from paperwatch.core.clock import format_utc_timestamp
from paperwatch.core.errors import SpendLimitReached
from paperwatch.models.anthropic_models import refusal_fallback_price_bound
from paperwatch.models.types import ModelPrice
from paperwatch.storage.batch_requests import sum_estimated_cost_of_unanswered_requests
from paperwatch.storage.database import write_transaction
from paperwatch.storage.hosted_call_reservations import (
    ReservedSpend,
    insert_hosted_call_reservation,
    sum_reserved_spend,
)
from paperwatch.storage.model_calls import sum_hosted_cost_usd

# Held while a hosted call or a batch submission is checked against the limits. The write transaction is what makes
# the decision hold across processes; the lock only keeps the threads of one process from queueing on SQLite.
HOSTED_SPEND_LOCK = threading.Lock()
# A call refused only because other calls are running is tried again this soon: their reservations are released
# when they end, usually far below their worst case.
RECHECK_AFTER_RUNNING_CALLS = timedelta(minutes=5)


@dataclass(frozen=True)
class SpendPeriods:
    day_start: datetime
    next_day_start: datetime
    month_start: datetime
    next_month_start: datetime


@dataclass(frozen=True)
class HostedSpend:
    """What counts as spent. `today_usd` and `this_month_usd` include the reservations shown apart below."""

    today_usd: float
    this_month_usd: float
    periods: SpendPeriods
    unanswered_batch_usd: float = 0.0  # estimated maximum of submitted batch requests without a result yet
    reserved_today: ReservedSpend = field(default_factory=ReservedSpend)
    reserved_this_month: ReservedSpend = field(default_factory=ReservedSpend)


def spend_periods_at(moment: datetime, report_timezone: ZoneInfo) -> SpendPeriods:
    """The day and month around `moment` in the report timezone, as timezone-aware datetimes."""
    local_date = moment.astimezone(report_timezone).date()
    first_of_month = local_date.replace(day=1)
    first_of_next_month = (first_of_month + timedelta(days=32)).replace(day=1)

    def local_midnight(day: date) -> datetime:
        return datetime.combine(day, time(0, 0), tzinfo=report_timezone)

    return SpendPeriods(
        day_start=local_midnight(local_date),
        next_day_start=local_midnight(local_date + timedelta(days=1)),
        month_start=local_midnight(first_of_month),
        next_month_start=local_midnight(first_of_next_month),
    )


def read_hosted_spend(
    connection: sqlite3.Connection,
    moment: datetime,
    report_timezone: ZoneInfo,
    process_is_alive: Callable[[str | None], bool] | None = None,
) -> HostedSpend:
    """What counts as spent today and this month. `process_is_alive` (storage.process_liveness) tells a running
    reservation from one whose process died; without it the stored state decides."""
    periods = spend_periods_at(moment, report_timezone)
    reserved_today = sum_reserved_spend(connection, periods.day_start, periods.next_day_start, process_is_alive)
    reserved_this_month = sum_reserved_spend(
        connection, periods.month_start, periods.next_month_start, process_is_alive
    )
    return HostedSpend(
        today_usd=sum_hosted_cost_usd(connection, periods.day_start, periods.next_day_start) + reserved_today.total_usd,
        this_month_usd=sum_hosted_cost_usd(connection, periods.month_start, periods.next_month_start)
        + reserved_this_month.total_usd,
        periods=periods,
        unanswered_batch_usd=sum_estimated_cost_of_unanswered_requests(connection),
        reserved_today=reserved_today,
        reserved_this_month=reserved_this_month,
    )


def hosted_spend_room_usd(
    connection: sqlite3.Connection, spend_settings: SpendSettings, report_timezone: ZoneInfo, moment: datetime
) -> float:
    """What may still be committed today and this month. Call it inside a write transaction that also records what
    it commits (see app/worker/batch_steps.py), so no other thread or process commits the same room."""
    spend = read_hosted_spend(connection, moment, report_timezone)
    return min(
        spend_settings.daily_limit_usd - spend.today_usd - spend.unanswered_batch_usd,
        spend_settings.monthly_limit_usd - spend.this_month_usd - spend.unanswered_batch_usd,
    )


def refusal_fallback_price(model_settings: ModelSettings) -> ModelPrice | None:
    """The price that bounds the refusal fallback's attempt on this model, or None when no fallback can answer."""
    if model_settings.backend != BACKEND_ANTHROPIC:
        return None
    return refusal_fallback_price_bound(model_settings)


@dataclass(frozen=True)
class HostedCallToReserve:
    model_name: str
    role_name: str
    job_id: str | None
    worst_case_usd: float
    process_token: str | None


def reserve_hosted_call_within_spend_limits(
    connection: sqlite3.Connection,
    spend_settings: SpendSettings,
    report_timezone: ZoneInfo,
    moment: datetime,
    call: HostedCallToReserve,
    process_is_alive: Callable[[str | None], bool] | None = None,
) -> str:
    """Record `call` at its worst case and return the reservation id, or raise SpendLimitReached (nothing written)
    when the counted spend plus that worst case would pass a limit. One write transaction."""
    with HOSTED_SPEND_LOCK, write_transaction(connection):
        spend = read_hosted_spend(connection, moment, report_timezone, process_is_alive)
        _raise_if_call_does_not_fit(spend_settings, spend, call.role_name, call.worst_case_usd, moment)
        return insert_hosted_call_reservation(
            connection,
            model_name=call.model_name,
            role_name=call.role_name,
            job_id=call.job_id,
            reserved_usd=call.worst_case_usd,
            process_token=call.process_token,
            reserved_at=moment,
        )


def refuse_hosted_call_over_spend_limit(
    connection: sqlite3.Connection,
    spend_settings: SpendSettings,
    report_timezone: ZoneInfo,
    moment: datetime,
    role_name: str,
    worst_case_usd: float = 0.0,
    process_is_alive: Callable[[str | None], bool] | None = None,
) -> None:
    """The same rule as the reservation, read only: raise SpendLimitReached if a call with this worst case would not
    fit now. Lets a call that cannot fit give up before it waits for an inference slot; it decides nothing."""
    with HOSTED_SPEND_LOCK:
        spend = read_hosted_spend(connection, moment, report_timezone, process_is_alive)
    _raise_if_call_does_not_fit(spend_settings, spend, role_name, worst_case_usd, moment)


def _raise_if_call_does_not_fit(
    spend_settings: SpendSettings, spend: HostedSpend, role_name: str, worst_case_usd: float, moment: datetime
) -> None:
    """A limit of 0 allows no hosted call at all; otherwise the counted spend plus the call's worst case must stay
    at or under the limit."""
    for period_name, spent_usd, reserved, limit_name, limit_usd, period_end in (
        (
            "this month's",
            spend.this_month_usd,
            spend.reserved_this_month,
            "monthly_limit_usd",
            spend_settings.monthly_limit_usd,
            spend.periods.next_month_start,
        ),
        (
            "today's",
            spend.today_usd,
            spend.reserved_today,
            "daily_limit_usd",
            spend_settings.daily_limit_usd,
            spend.periods.next_day_start,
        ),
    ):
        counted_usd = spent_usd + spend.unanswered_batch_usd
        if counted_usd < limit_usd and counted_usd + worst_case_usd <= limit_usd:
            continue
        fits_once_running_calls_end = (
            reserved.running_usd > 0 and counted_usd - reserved.running_usd + worst_case_usd <= limit_usd
        )
        resumes_at = (
            min(period_end, moment + RECHECK_AFTER_RUNNING_CALLS) if fits_once_running_calls_end else period_end
        )
        raise SpendLimitReached(
            f"role '{role_name}' needs a hosted model, but {period_name} counted hosted spend "
            f"${counted_usd:.2f}{_describe_counted_parts(spend, reserved)} plus this call's worst case "
            f"${worst_case_usd:.2f} would pass spend.{limit_name} = ${limit_usd:.2f}; the call was not made and the "
            f"work waits until {format_utc_timestamp(resumes_at)}",
            resumes_at=resumes_at,
            operator_hint="raise the [spend] limits in config.toml, or route the role to a local model; `paperwatch "
            "status` shows what the counted spend is made of",
        )


def _describe_counted_parts(spend: HostedSpend, reserved: ReservedSpend) -> str:
    parts = []
    if reserved.running_usd:
        parts.append(f"${reserved.running_usd:.2f} reserved for calls running now")
    if reserved.unknown_usd:
        parts.append(f"${reserved.unknown_usd:.2f} reserved for calls with an unknown outcome")
    if spend.unanswered_batch_usd:
        parts.append(f"up to ${spend.unanswered_batch_usd:.2f} for batch requests without a result yet")
    return f" (including {', '.join(parts)})" if parts else ""
