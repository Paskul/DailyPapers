"""Whether a role call goes through its model's batch interface, and what a job that ran again finds for it.

A call waits for a batch only when all of these hold:
  * the role declares that its calls can wait (RoleDefinition.calls_can_wait) and `[roles.<name>] batch = "auto"`;
  * its model has `batch = true` and a backend with a batch interface;
  * it runs inside a job (the job is what gets parked) without a caller's deadline or the report's reservation;
  * the worker allows it (`work --now` sends every call directly);
  * a typical batch still ends before the next report cut-off (`call_may_wait_for_batch`).

A job that runs again looks up its request by job and exact request body first, whatever the rules above say now
(also after its model's `batch` setting was turned off, as long as the backend has a batch interface): a stored
result is used, a request still waiting keeps the job parked, and a failed one counts as a failed call once.

The retry of a failed request: one that ended `errored` or `expired` (this includes a request the ended batch gave no
result for, and a batch or results the provider no longer has) is sent directly, whatever the deadline rule says. An
invalid request then fails at once through the normal error path instead of costing another batch round, and a
server error or an expiry is not made to wait another day. A `canceled` request gets a new batch request: somebody
stopped that batch on purpose, and paying the full price at once for it would be the wrong surprise.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from paperwatch.config import BATCH_AUTO, RoleLimits
from paperwatch.core.batch_wait import JobWaitsForBatch
from paperwatch.models.batch_interface import BATCH_PRICE_FACTOR, BatchCapableBackend, batch_interface_of
from paperwatch.models.registry import RegisteredModel
from paperwatch.models.types import StructuredRequest, StructuredResponse, TokenUsage
from paperwatch.storage.batch_requests import (
    BatchRequestStatus,
    StoredBatchRequest,
    add_pending_batch_request,
    find_latest_batch_request,
    request_body_sha256,
)


@dataclass(frozen=True)
class BatchCallSettings:
    """What the batch route needs from the settings ([batch] and [report])."""

    typical_duration: timedelta
    report_publish_time: str  # "HH:MM" in the report timezone: the daily cut-off
    report_timezone_name: str
    allowed: bool = True  # False: every call is sent directly (`work --now`)


@dataclass(frozen=True)
class BatchCallContext:
    """One role call as the batch route sees it."""

    role_name: str
    calls_can_wait: bool
    role_limits: RoleLimits
    model: RegisteredModel
    job_id: str | None
    has_caller_deadline: bool
    holds_inference_reservation: bool
    estimated_prompt_tokens: int


@dataclass(frozen=True)
class StoredBatchAnswer:
    request_id: str
    response: StructuredResponse
    cost_usd: float | None
    result_at: str


@dataclass(frozen=True)
class FailedBatchRequest:
    request_id: str
    status: BatchRequestStatus
    error_message: str
    result_at: str


def next_report_cutoff_after(moment: datetime, publish_time: str, timezone_name: str) -> datetime:
    """The first daily cut-off (publish_time in the report timezone) after `moment`, as an aware datetime."""
    hour_text, minute_text = publish_time.split(":")
    report_timezone = ZoneInfo(timezone_name)
    local_date = moment.astimezone(report_timezone).date()
    for day_offset in (0, 1, 2):
        cutoff = _local_cutoff(
            local_date + timedelta(days=day_offset), int(hour_text), int(minute_text), report_timezone
        )
        if cutoff > moment:
            return cutoff
    raise AssertionError("a daily cut-off always comes within two days")  # pragma: no cover


def _local_cutoff(local_date: date, hour: int, minute: int, report_timezone: ZoneInfo) -> datetime:
    return datetime.combine(local_date, time(hour, minute), tzinfo=report_timezone)


def call_may_wait_for_batch(now: datetime, next_cutoff: datetime, typical_duration: timedelta) -> bool:
    """A call may wait for a batch only if a typical batch ends before the next report cut-off; otherwise it is sent
    directly so its paper can make the report."""
    return now + typical_duration <= next_cutoff


def batch_interface_for(context: BatchCallContext) -> BatchCapableBackend | None:
    """The model's batch interface if this call could have a batch request: inside a job, on a backend with one. A
    NEW request also needs `batch = true` (new_calls_may_wait); a request recorded before that was turned off is
    still found and its result used."""
    if context.job_id is None:
        return None
    return batch_interface_of(context.model.backend)


def new_calls_may_wait(context: BatchCallContext, settings: BatchCallSettings | None, now: datetime) -> bool:
    if settings is None or not settings.allowed or not context.model.settings.batch:
        return False
    if not context.calls_can_wait or context.role_limits.batch != BATCH_AUTO:
        return False
    if context.has_caller_deadline or context.holds_inference_reservation:
        return False
    next_cutoff = next_report_cutoff_after(now, settings.report_publish_time, settings.report_timezone_name)
    return call_may_wait_for_batch(now, next_cutoff, settings.typical_duration)


def resolve_batch_route(
    connection: sqlite3.Connection,
    context: BatchCallContext,
    settings: BatchCallSettings | None,
    structured_request: StructuredRequest,
    now: datetime,
) -> StoredBatchAnswer | FailedBatchRequest | None:
    """What this call gets from the batch route: a stored answer to use, a failed request to count, or None (send it
    directly). Raises JobWaitsForBatch after recording a new request, or while the recorded one has no result."""
    batch_interface = batch_interface_for(context)
    if batch_interface is None or context.job_id is None:
        return None
    request_body = batch_interface.batch_request_body(structured_request)
    request_json = json.dumps(request_body, ensure_ascii=False, sort_keys=True)
    stored = find_latest_batch_request(connection, context.job_id, request_body_sha256(request_json))
    may_wait = new_calls_may_wait(context, settings, now)
    if stored is not None:
        if stored.status == BatchRequestStatus.SUBMITTED or (stored.status == BatchRequestStatus.PENDING and may_wait):
            raise JobWaitsForBatch([stored.request_id], context.role_name)
        if stored.status == BatchRequestStatus.SUCCEEDED and stored.result_json is not None:
            return StoredBatchAnswer(
                request_id=stored.request_id,
                response=batch_interface.response_from_batch_result(stored.result_json),
                cost_usd=stored.cost_usd,
                result_at=stored.result_at or "",
            )
        if stored.status.has_result and not stored.consumed:
            return FailedBatchRequest(
                request_id=stored.request_id,
                status=stored.status,
                error_message=stored.error_message or f"the batch request {stored.status}",
                result_at=stored.result_at or "",
            )
        if stored.status in DIRECT_RETRY_STATUSES:
            return None  # the counted failure's retry goes directly
    if not may_wait:
        return None
    request_id = add_pending_batch_request(
        connection,
        job_id=context.job_id,
        model_name=context.model.name,
        role_name=context.role_name,
        request_json=request_json,
        sequence_number=_next_sequence_number(stored),
        estimated_max_cost_usd=_estimated_max_cost_usd(context),
    )
    raise JobWaitsForBatch([request_id], context.role_name)


# A request that ended this way is retried as a direct call (see the module docstring); `canceled` is not among them.
DIRECT_RETRY_STATUSES = frozenset({BatchRequestStatus.ERRORED, BatchRequestStatus.EXPIRED})


def _next_sequence_number(stored: StoredBatchRequest | None) -> int:
    if stored is None or stored.status == BatchRequestStatus.PENDING:
        return stored.sequence_number if stored else 1
    return stored.sequence_number + 1  # a failed request already counted: this is the retry


def _estimated_max_cost_usd(context: BatchCallContext) -> float:
    """At the batch price: the estimated prompt and the role's whole output limit."""
    price = context.model.backend.capabilities().price
    if price is None:
        return 0.0
    usage = TokenUsage(
        input_tokens=context.estimated_prompt_tokens, output_tokens=context.role_limits.max_output_tokens
    )
    return price.cost_usd(usage) * BATCH_PRICE_FACTOR
