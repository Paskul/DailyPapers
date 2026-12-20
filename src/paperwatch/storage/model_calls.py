"""The model-call log: one row per inference request, whatever its outcome (table `model_calls`), and the hosted
spend it adds up to."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime

from paperwatch.core.clock import format_utc_timestamp
from paperwatch.core.identifiers import MODEL_CALL_ID_PREFIX, new_internal_id


@dataclass(frozen=True)
class ModelCallRecord:
    """One finished model call. Fields that the backend did not report are None."""

    role_name: str
    prompt_version: str
    job_id: str | None
    model_name: str
    backend: str | None
    hosted: bool
    model_identity: str | None
    backend_build: str | None
    started_at: str
    duration_seconds: float
    outcome: str
    input_tokens: int | None
    output_tokens: int | None
    cache_read_tokens: int | None
    cache_write_tokens: int | None
    cost_usd: float | None
    refusal_category: str | None
    error_message: str | None
    prompt_seconds: float | None
    generation_seconds: float | None
    draft_tokens: int | None
    draft_tokens_accepted: int | None
    answer_text: str | None  # untrusted model output, kept only when the host rejected or corrected it
    requested_model: str | None = None  # set when a fallback model answered in place of the one asked
    fallback_used: bool = False
    fallback_category: str | None = None
    price_assumed: bool = False
    batch_request_id: str | None = None  # the batch request whose stored result this call used


def record_model_call(connection: sqlite3.Connection, model_call: ModelCallRecord) -> str:
    """Append one row to the log and return its call id. Opens no transaction: the row is written at once in
    autocommit mode, or with the caller's transaction if one is open."""
    call_id = new_internal_id(MODEL_CALL_ID_PREFIX)
    connection.execute(
        """INSERT INTO model_calls (call_id, role_name, prompt_version, job_id, model_name, backend, hosted,
               model_identity, backend_build, started_at, duration_seconds, outcome, input_tokens, output_tokens,
               cache_read_tokens, cache_write_tokens, cost_usd, refusal_category, error_message, prompt_seconds,
               generation_seconds, draft_tokens, draft_tokens_accepted, answer_text, requested_model, fallback_used,
               fallback_category, price_assumed, batch_request_id)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            call_id,
            model_call.role_name,
            model_call.prompt_version,
            model_call.job_id,
            model_call.model_name,
            model_call.backend,
            int(model_call.hosted),
            model_call.model_identity,
            model_call.backend_build,
            model_call.started_at,
            model_call.duration_seconds,
            model_call.outcome,
            model_call.input_tokens,
            model_call.output_tokens,
            model_call.cache_read_tokens,
            model_call.cache_write_tokens,
            model_call.cost_usd,
            model_call.refusal_category,
            model_call.error_message,
            model_call.prompt_seconds,
            model_call.generation_seconds,
            model_call.draft_tokens,
            model_call.draft_tokens_accepted,
            model_call.answer_text,
            model_call.requested_model,
            int(model_call.fallback_used),
            model_call.fallback_category,
            int(model_call.price_assumed),
            model_call.batch_request_id,
        ),
    )
    return call_id


def sum_hosted_cost_usd(connection: sqlite3.Connection, period_start: datetime, period_end: datetime) -> float:
    """What hosted calls started in [period_start, period_end) cost, in USD. Calls without a price count zero.

    Batch results count from the moment they were stored (batch_requests.result_at) until a role uses them; from then
    on the model_calls row of that use carries the cost, so every result is counted once."""
    period = (format_utc_timestamp(period_start), format_utc_timestamp(period_end))
    total_row = connection.execute(
        """SELECT (SELECT COALESCE(SUM(cost_usd), 0.0) FROM model_calls
                   WHERE hosted = 1 AND started_at >= ? AND started_at < ?)
                + (SELECT COALESCE(SUM(cost_usd), 0.0) FROM batch_requests
                   WHERE consumed_at IS NULL AND result_at >= ? AND result_at < ?) AS total""",
        (*period, *period),
    ).fetchone()
    return float(total_row["total"])


def model_was_last_hosted(connection: sqlite3.Connection, model_name: str) -> bool | None:
    """Whether the latest recorded call of `model_name` went to a hosted service; None if it made no call yet."""
    latest_row = connection.execute(
        "SELECT hosted FROM model_calls WHERE model_name = ? ORDER BY started_at DESC LIMIT 1", (model_name,)
    ).fetchone()
    return None if latest_row is None else bool(latest_row["hosted"])


@dataclass(frozen=True)
class RefusalCounts:
    declined_for_good: int  # calls that ended in a refusal
    answered_by_fallback: int  # calls a fallback model answered after the requested model declined


def count_refusals_since(connection: sqlite3.Connection, model_name: str, since: datetime) -> RefusalCounts:
    counts_row = connection.execute(
        """SELECT COALESCE(SUM(outcome = 'refused'), 0) AS declined,
                  COALESCE(SUM(fallback_used = 1 AND outcome <> 'refused'), 0) AS answered
           FROM model_calls WHERE model_name = ? AND started_at >= ?""",
        (model_name, format_utc_timestamp(since)),
    ).fetchone()
    return RefusalCounts(int(counts_row["declined"]), int(counts_row["answered"]))
