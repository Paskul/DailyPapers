"""What the collector sends to the internet, and how much of each provider's request budget it has used.

* `reserve_provider_request` claims one request from a provider's daily budget and its minimum-spacing slot in
  one short write transaction (shared by every process), and returns how long to wait before sending. The wait
  happens OUTSIDE the transaction. Two spacings hold at once: the provider's, between any two of its requests, and
  an operation's own longer one (if its rule has one), between any two requests of that operation, whatever else
  is sent in between. For a provider that charges per request, it also reserves the operation's
  estimated cost from the daily allowance of the operation's cost pool; `settle_provider_request_cost` then
  replaces the estimate with the cost the provider reported. Each pool has its own share of the allowance, so
  expensive searches cannot use up what cheap list pages need, nor the reverse.
* `record_outbound_request` writes one row per attempted hop: provider, operation, host, path, query parameters
  with credentials redacted, outcome, status, and size. This is how an operator (and the tests) can see
  exactly which public terms and ids left the machine.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass

from paperwatch.core.clock import utc_now, utc_now_timestamp
from paperwatch.core.errors import SourceRequestBudgetExhausted
from paperwatch.core.identifiers import new_internal_id
from paperwatch.security.log_redaction import REDACTED_VALUE_TEXT
from paperwatch.storage.database import write_transaction

OUTBOUND_REQUEST_ID_PREFIX = "o"
MAXIMUM_LOGGED_ERROR_CHARACTERS = 500
COST_COMPARISON_TOLERANCE = 1e-9  # costs are sums of small decimal fractions


@dataclass(frozen=True)
class OutboundRequestRecord:
    provider_name: str
    operation: str
    hop_number: int
    host: str
    path: str
    query_parameters: tuple[tuple[str, str], ...]  # as sent; redacted on write
    outcome: str  # ok | redirect | blocked | not_found | unavailable | rejected | budget_exhausted | error
    started_at: str
    duration_seconds: float
    status_code: int | None = None
    response_bytes: int | None = None
    error_message: str | None = None
    estimated_cost: float | None = None
    reported_cost: float | None = None
    method: str = "GET"
    request_body: str | None = None  # JSON body as sent (POST operations); identifiers only, never secrets


@dataclass(frozen=True)
class CostReservationRequest:
    """What to reserve from a provider's daily cost allowance before sending one request."""

    cost_pool: str
    pool_daily_allowance: float  # the pool's share of the provider's daily allowance, in the provider's currency
    estimated_cost: float  # the operation's cost weight


@dataclass(frozen=True)
class ProviderRequestReservation:
    wait_seconds: float  # how long to wait before sending, for the provider's minimum spacing
    budget_date: str  # the UTC day the request and its cost count against
    cost_pool: str | None = None
    estimated_cost: float = 0.0


def reserve_provider_request(
    connection: sqlite3.Connection,
    *,
    provider_name: str,
    operation: str,
    daily_request_budget: int,
    minimum_seconds_between_requests: float,
    operation_minimum_seconds_between_requests: float | None = None,
    cost: CostReservationRequest | None = None,
) -> ProviderRequestReservation:
    """Claim one request slot (and its estimated cost). Raises when the daily request budget or the cost pool's
    allowance is used up; nothing is claimed then.

    The request may start once both the provider's spacing since its previous request (of any operation) and, when
    `operation_minimum_seconds_between_requests` is given, the operation's spacing since its previous request of the
    same operation have passed. Spacings are measured from start to start."""
    budget_date = utc_now().date().isoformat()
    now_epoch = utc_now().timestamp()
    with write_transaction(connection):
        budget_row = connection.execute(
            """SELECT requests_reserved, next_request_allowed_epoch FROM provider_request_budgets
               WHERE provider_name = ? AND budget_date = ?""",
            (provider_name, budget_date),
        ).fetchone()
        # Spacing carries over midnight: read the newest row of any date for the next allowed send time.
        latest_spacing_row = connection.execute(
            "SELECT MAX(next_request_allowed_epoch) AS next_allowed FROM provider_request_budgets "
            "WHERE provider_name = ?",
            (provider_name,),
        ).fetchone()
        operation_spacing_row = (
            connection.execute(
                """SELECT next_request_allowed_epoch FROM provider_operation_spacing
                   WHERE provider_name = ? AND operation = ?""",
                (provider_name, operation),
            ).fetchone()
            if operation_minimum_seconds_between_requests
            else None
        )
        requests_reserved = budget_row["requests_reserved"] if budget_row else 0
        if requests_reserved >= daily_request_budget:
            raise SourceRequestBudgetExhausted(
                f"{provider_name}: daily request budget of {daily_request_budget} is used up for {budget_date} (UTC)",
                operator_hint="collection from this provider resumes on the next UTC day",
            )
        if cost is not None:
            _require_cost_allowance(connection, provider_name, budget_date, cost)
        send_at_epoch = max(
            now_epoch,
            latest_spacing_row["next_allowed"] or 0.0,
            operation_spacing_row["next_request_allowed_epoch"] if operation_spacing_row else 0.0,
        )
        connection.execute(
            """INSERT INTO provider_request_budgets (provider_name, budget_date, requests_reserved,
                   next_request_allowed_epoch) VALUES (?, ?, 1, ?)
               ON CONFLICT(provider_name, budget_date) DO UPDATE SET
                   requests_reserved = requests_reserved + 1,
                   next_request_allowed_epoch = excluded.next_request_allowed_epoch""",
            (provider_name, budget_date, send_at_epoch + minimum_seconds_between_requests),
        )
        if operation_minimum_seconds_between_requests:
            connection.execute(
                """INSERT INTO provider_operation_spacing (provider_name, operation, next_request_allowed_epoch)
                   VALUES (?, ?, ?)
                   ON CONFLICT(provider_name, operation) DO UPDATE SET
                       next_request_allowed_epoch = excluded.next_request_allowed_epoch""",
                (provider_name, operation, send_at_epoch + operation_minimum_seconds_between_requests),
            )
        if cost is not None:
            _add_cost_spent(connection, provider_name, budget_date, cost.cost_pool, cost.estimated_cost)
    return ProviderRequestReservation(
        wait_seconds=max(0.0, send_at_epoch - now_epoch),
        budget_date=budget_date,
        cost_pool=cost.cost_pool if cost else None,
        estimated_cost=cost.estimated_cost if cost else 0.0,
    )


def settle_provider_request_cost(
    connection: sqlite3.Connection,
    provider_name: str,
    reservation: ProviderRequestReservation,
    reported_cost: float | None,
) -> None:
    """Replace the reserved estimate by the cost the provider reported (no report: the estimate stands)."""
    if reservation.cost_pool is None or reported_cost is None or reported_cost == reservation.estimated_cost:
        return
    with write_transaction(connection):
        _add_cost_spent(
            connection,
            provider_name,
            reservation.budget_date,
            reservation.cost_pool,
            reported_cost - reservation.estimated_cost,
        )


def _require_cost_allowance(
    connection: sqlite3.Connection, provider_name: str, budget_date: str, cost: CostReservationRequest
) -> None:
    spent_row = connection.execute(
        "SELECT cost_spent FROM provider_cost_spending WHERE provider_name = ? AND budget_date = ? AND cost_pool = ?",
        (provider_name, budget_date, cost.cost_pool),
    ).fetchone()
    cost_spent = spent_row["cost_spent"] if spent_row else 0.0
    if cost_spent + cost.estimated_cost > cost.pool_daily_allowance + COST_COMPARISON_TOLERANCE:
        raise SourceRequestBudgetExhausted(
            f"{provider_name}: the daily cost allowance of its '{cost.cost_pool}' requests "
            f"({cost.pool_daily_allowance:g}) is used up for {budget_date} (UTC); {cost_spent:g} spent",
            operator_hint="these requests resume on the next UTC day; an API key raises the allowance",
        )


def _add_cost_spent(
    connection: sqlite3.Connection, provider_name: str, budget_date: str, cost_pool: str, cost_change: float
) -> None:
    connection.execute(
        """INSERT INTO provider_cost_spending (provider_name, budget_date, cost_pool, cost_spent)
           VALUES (?, ?, ?, MAX(0, ?))
           ON CONFLICT(provider_name, budget_date, cost_pool) DO UPDATE SET cost_spent = MAX(0, cost_spent + ?)""",
        (provider_name, budget_date, cost_pool, cost_change, cost_change),
    )


@dataclass(frozen=True)
class ProviderCostSpending:
    provider_name: str
    cost_pool: str
    cost_spent: float


def summarize_provider_cost_spending_today(connection: sqlite3.Connection) -> list[ProviderCostSpending]:
    """Per provider and cost pool: the cost spent today (UTC), reported costs where the provider gave them."""
    return [
        ProviderCostSpending(row["provider_name"], row["cost_pool"], row["cost_spent"])
        for row in connection.execute(
            """SELECT provider_name, cost_pool, cost_spent FROM provider_cost_spending WHERE budget_date = ?
               ORDER BY provider_name, cost_pool""",
            (utc_now().date().isoformat(),),
        )
    ]


def record_outbound_request(
    connection: sqlite3.Connection,
    record: OutboundRequestRecord,
    secret_parameter_names: frozenset[str],
    secret_values: frozenset[str],
) -> str:
    """Append one hop to the outbound log. Credentials are replaced by '[redacted]' in parameters and messages."""
    redacted_query = [
        [name, REDACTED_VALUE_TEXT if name in secret_parameter_names else value]
        for name, value in record.query_parameters
    ]
    error_message = record.error_message
    if error_message:
        for secret_value in secret_values:
            error_message = error_message.replace(secret_value, REDACTED_VALUE_TEXT)
        error_message = error_message[:MAXIMUM_LOGGED_ERROR_CHARACTERS]
    request_id = new_internal_id(OUTBOUND_REQUEST_ID_PREFIX)
    connection.execute(
        """INSERT INTO outbound_requests (request_id, provider_name, operation, hop_number, method, host, path,
               query_json, request_body, outcome, status_code, response_bytes, error_message, started_at,
               duration_seconds, estimated_cost, reported_cost)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            request_id,
            record.provider_name,
            record.operation,
            record.hop_number,
            record.method,
            record.host,
            record.path,
            json.dumps(redacted_query, ensure_ascii=False),
            record.request_body,
            record.outcome,
            record.status_code,
            record.response_bytes,
            error_message,
            record.started_at,
            round(record.duration_seconds, 3),
            record.estimated_cost,
            record.reported_cost,
        ),
    )
    return request_id


@dataclass(frozen=True)
class OutboundRequestCount:
    provider_name: str
    outcome: str
    request_count: int


def summarize_outbound_requests_today(connection: sqlite3.Connection) -> list[OutboundRequestCount]:
    """Per provider and outcome: how many hops were attempted today (UTC). Used by `status`."""
    today_prefix = utc_now_timestamp()[:10]
    return [
        OutboundRequestCount(row["provider_name"], row["outcome"], row["request_count"])
        for row in connection.execute(
            """SELECT provider_name, outcome, COUNT(*) AS request_count FROM outbound_requests
               WHERE started_at >= ? GROUP BY provider_name, outcome ORDER BY provider_name, outcome""",
            (today_prefix,),
        )
    ]
