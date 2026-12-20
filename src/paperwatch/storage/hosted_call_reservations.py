"""Hosted calls counted at their worst case because their real cost is not known (table `hosted_call_reservations`).

Life of a reservation:
    running   written, in the transaction that checked the [spend] limits, just before the request is sent
    unknown   the request timed out, its connection broke after it was sent, or its process was stopped during it:
              the provider may have billed it, so it stays counted
    (removed) the call was answered (its model_calls row carries the cost, written in the same transaction), or it
              failed in a way that certainly cost nothing (the connection never opened; an error the provider does
              not bill)
A `running` row whose process has ended (models.spend_limits reads liveness from storage.process_liveness) is shown
as an unknown outcome. Every row counts in the day and month of its `reserved_at`, like a call's cost, and so ages
out with them.
"""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from paperwatch.core.clock import format_utc_timestamp, utc_now_timestamp
from paperwatch.storage.database import write_transaction_unless_open
from paperwatch.storage.model_calls import ModelCallRecord, record_model_call

RESERVATION_ID_PREFIX = "hr_"


class ReservationState(StrEnum):
    RUNNING = "running"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ReservedSpend:
    """Reservations in a period, split by what is known about them."""

    running_usd: float = 0.0  # calls whose request is out now
    unknown_usd: float = 0.0  # calls that timed out, broke off, were stopped, or whose process died

    @property
    def total_usd(self) -> float:
        return self.running_usd + self.unknown_usd


def insert_hosted_call_reservation(
    connection: sqlite3.Connection,
    *,
    model_name: str,
    role_name: str,
    job_id: str | None,
    reserved_usd: float,
    process_token: str | None,
    state: ReservationState = ReservationState.RUNNING,
    note: str | None = None,
    reserved_at: datetime | None = None,
) -> str:
    """Add one reservation and return its id. Opens no transaction: the caller's spend check holds one."""
    reservation_id = f"{RESERVATION_ID_PREFIX}{uuid.uuid4().hex}"
    connection.execute(
        """INSERT INTO hosted_call_reservations (reservation_id, model_name, role_name, job_id, reserved_at,
               reserved_usd, state, process_token, note)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            reservation_id,
            model_name,
            role_name,
            job_id,
            format_utc_timestamp(reserved_at) if reserved_at is not None else utc_now_timestamp(),
            reserved_usd,
            str(state),
            process_token,
            note,
        ),
    )
    return reservation_id


def record_model_call_releasing_reservation(
    connection: sqlite3.Connection, model_call: ModelCallRecord, reservation_id: str | None
) -> str:
    """Log the call and remove its reservation in one transaction: from then on the row's cost is what counts."""
    with write_transaction_unless_open(connection):
        call_id = record_model_call(connection, model_call)
        if reservation_id is not None:
            connection.execute("DELETE FROM hosted_call_reservations WHERE reservation_id = ?", (reservation_id,))
    return call_id


def record_model_call_keeping_reservation(
    connection: sqlite3.Connection, model_call: ModelCallRecord, reservation_id: str, why_unknown: str
) -> str:
    """Log the call and keep its reservation as an unknown outcome, in one transaction."""
    with write_transaction_unless_open(connection):
        call_id = record_model_call(connection, model_call)
        mark_reservation_outcome_unknown(connection, reservation_id, why_unknown)
    return call_id


def mark_reservation_outcome_unknown(connection: sqlite3.Connection, reservation_id: str, why_unknown: str) -> None:
    connection.execute(
        "UPDATE hosted_call_reservations SET state = 'unknown', note = ? WHERE reservation_id = ?",
        (why_unknown[:500], reservation_id),
    )


def sum_reserved_spend(
    connection: sqlite3.Connection,
    period_start: datetime,
    period_end: datetime,
    process_is_alive: Callable[[str | None], bool] | None = None,
) -> ReservedSpend:
    """The reservations made in [period_start, period_end). With `process_is_alive`, a `running` reservation whose
    process has ended counts as unknown; without it, the stored state decides."""
    running_usd = unknown_usd = 0.0
    liveness: dict[str | None, bool] = {}
    for row in connection.execute(
        """SELECT state, process_token, SUM(reserved_usd) AS reserved FROM hosted_call_reservations
           WHERE reserved_at >= ? AND reserved_at < ? GROUP BY state, process_token""",
        (format_utc_timestamp(period_start), format_utc_timestamp(period_end)),
    ):
        still_running = row["state"] == ReservationState.RUNNING
        if still_running and process_is_alive is not None:
            token = row["process_token"]
            if token not in liveness:
                liveness[token] = process_is_alive(token)
            still_running = liveness[token]
        if still_running:
            running_usd += float(row["reserved"])
        else:
            unknown_usd += float(row["reserved"])
    return ReservedSpend(running_usd=running_usd, unknown_usd=unknown_usd)


@dataclass(frozen=True)
class StoredReservation:
    reservation_id: str
    model_name: str
    role_name: str
    job_id: str | None
    reserved_at: str
    reserved_usd: float
    state: ReservationState
    note: str | None


def list_reservations(connection: sqlite3.Connection, since: datetime) -> list[StoredReservation]:
    return [
        StoredReservation(
            reservation_id=row["reservation_id"],
            model_name=row["model_name"],
            role_name=row["role_name"],
            job_id=row["job_id"],
            reserved_at=row["reserved_at"],
            reserved_usd=float(row["reserved_usd"]),
            state=ReservationState(row["state"]),
            note=row["note"],
        )
        for row in connection.execute(
            "SELECT * FROM hosted_call_reservations WHERE reserved_at >= ? ORDER BY reserved_at, reservation_id",
            (format_utc_timestamp(since),),
        )
    ]
