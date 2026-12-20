"""Pause records of outside services: the model server and each paper provider, one `service_state` row each.

Every process (worker, report writer, collector, doctor) reads the same row, so a pause applies everywhere. Model
work is paused under the model server's name (paperwatch.models.service_guard); providers use 'provider:<name>', and
a single provider operation 'provider:<name>/<operation>' (paperwatch.providers.provider_pauses); both honour a
provider's own Retry-After as the minimum pause.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol

from paperwatch.core.clock import format_utc_timestamp, parse_utc_timestamp, utc_now, utc_now_timestamp
from paperwatch.security.terminal_text import render_on_one_line


class OutageBackoffSettings(Protocol):
    """Anything with these two fields: ModelSettings for the model server, ProviderAccessRules for providers."""

    @property
    def outage_backoff_initial_seconds(self) -> int: ...

    @property
    def outage_backoff_max_seconds(self) -> int: ...


@dataclass(frozen=True)
class ServiceHealthState:
    service: str
    paused_until: datetime | None
    consecutive_failures: int
    last_error: str | None
    last_failure_at: str | None
    last_success_at: str | None

    def is_paused_at(self, moment: datetime) -> bool:
        return self.pause_end_at(moment) is not None

    def pause_end_at(self, moment: datetime) -> datetime | None:
        """When the pause ends, if the service is paused at `moment`; None if it is not paused then."""
        if self.paused_until is not None and moment < self.paused_until:
            return self.paused_until
        return None


def read_service_health_state(connection: sqlite3.Connection, service: str) -> ServiceHealthState:
    row = connection.execute("SELECT * FROM service_state WHERE service = ?", (service,)).fetchone()
    if row is None:
        return ServiceHealthState(service, None, 0, None, None, None)
    return ServiceHealthState(
        service=service,
        paused_until=parse_utc_timestamp(row["paused_until"]) if row["paused_until"] else None,
        consecutive_failures=row["consecutive_failures"],
        last_error=row["last_error"],
        last_failure_at=row["last_failure_at"],
        last_success_at=row["last_success_at"],
    )


def record_service_outage(
    connection: sqlite3.Connection,
    service: str,
    error_message: str,
    backoff_settings: OutageBackoffSettings,
    *,
    minimum_pause_seconds: float = 0.0,
) -> datetime:
    """Count one more consecutive failure and pause the service with exponential back-off. Returns paused_until.

    `minimum_pause_seconds` lets a provider's Retry-After lengthen (never shorten) the back-off.
    """
    previous_state = read_service_health_state(connection, service)
    consecutive_failures = previous_state.consecutive_failures + 1
    backoff_seconds = min(
        backoff_settings.outage_backoff_max_seconds,
        backoff_settings.outage_backoff_initial_seconds * 2 ** (consecutive_failures - 1),
    )
    backoff_seconds = max(backoff_seconds, minimum_pause_seconds)
    paused_until = utc_now() + timedelta(seconds=backoff_seconds)
    connection.execute(
        """INSERT INTO service_state (service, paused_until, consecutive_failures, last_error, last_failure_at)
           VALUES (?, ?, ?, ?, ?)
           ON CONFLICT(service) DO UPDATE SET paused_until = excluded.paused_until,
               consecutive_failures = excluded.consecutive_failures, last_error = excluded.last_error,
               last_failure_at = excluded.last_failure_at""",
        (
            service,
            format_utc_timestamp(paused_until),
            consecutive_failures,
            render_on_one_line(error_message),  # provider text cannot start a forged line in `status`
            utc_now_timestamp(),
        ),
    )
    return paused_until


def record_service_pause_until(
    connection: sqlite3.Connection, service: str, paused_until: datetime, reason: str
) -> None:
    """Pause the service until `paused_until` for a reason that is not a failure (e.g. a provider reports that the
    day's allowance is spent). The failure count, and so the outage back-off, is left as it is."""
    connection.execute(
        """INSERT INTO service_state (service, paused_until, consecutive_failures, last_error, last_failure_at)
           VALUES (?, ?, 0, ?, NULL)
           ON CONFLICT(service) DO UPDATE SET paused_until = excluded.paused_until, last_error = excluded.last_error""",
        (service, format_utc_timestamp(paused_until), render_on_one_line(reason)),
    )


def record_service_success(connection: sqlite3.Connection, service: str) -> None:
    connection.execute(
        """INSERT INTO service_state (service, paused_until, consecutive_failures, last_success_at)
           VALUES (?, NULL, 0, ?)
           ON CONFLICT(service) DO UPDATE SET paused_until = NULL, consecutive_failures = 0,
               last_success_at = excluded.last_success_at""",
        (service, utc_now_timestamp()),
    )


def record_service_success_if_tracked(connection: sqlite3.Connection, service: str) -> None:
    """`record_service_success` for a service that already has a row (e.g. a provider operation that was refused
    before); a service without one stays without one."""
    connection.execute(
        """UPDATE service_state SET paused_until = NULL, consecutive_failures = 0, last_success_at = ?
           WHERE service = ?""",
        (utc_now_timestamp(), service),
    )
