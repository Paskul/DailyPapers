"""Pause a model's work together when its backend is down, and back off the health check. One pause per model.

The pause is a service health record (paperwatch.storage.service_health, service `model:<name>`) shared by every
process (worker, report writer, doctor). While a model is paused, no request is sent to it; queued work simply waits.
A backend's own Retry-After (a rate-limited hosted API) lengthens the pause, never shortens it.
"""

from __future__ import annotations

import sqlite3

from paperwatch.config import DEFAULT_MODEL_NAME
from paperwatch.core.clock import format_utc_timestamp, utc_now
from paperwatch.core.errors import ModelServiceUnavailable, PaperwatchError
from paperwatch.core.plurals import count_noun
from paperwatch.models.registry import RegisteredModel, model_service_name
from paperwatch.storage.service_health import (
    read_service_health_state,
    record_service_outage,
    record_service_success,
)

# The default model's pause: what the worker loop, `status`, and the dashboard show as "the model".
MODEL_SERVICE_NAME = model_service_name(DEFAULT_MODEL_NAME)


def ensure_model_service_available(
    connection: sqlite3.Connection, model: RegisteredModel, *, probe_now_even_if_backing_off: bool
) -> None:
    """Return if work on `model` may proceed; otherwise raise ModelServiceUnavailable describing the pause.

    Not paused            -> return immediately (the real request will detect a new outage).
    Paused, back-off open -> raise without touching the network, unless an operator asked to probe now.
    Paused, back-off over -> one cheap, never-billed health probe: success clears the pause, failure extends it.
    """
    health_state = read_service_health_state(connection, model.service_name)
    if health_state.paused_until is None:
        return
    if health_state.is_paused_at(utc_now()) and not probe_now_even_if_backing_off:
        pause = ModelServiceUnavailable(
            f"work on model '{model.name}' is paused until {format_utc_timestamp(health_state.paused_until)} after "
            f"{count_noun(health_state.consecutive_failures, 'consecutive failure')}; last error: {health_state.last_error}"
        )
        pause.model_name = model.name
        raise pause
    try:
        model.backend.check_health()
    except PaperwatchError as health_error:
        if not health_error.is_service_outage:
            raise
        record_model_outage(connection, model, health_error)
        raise
    record_service_success(connection, model.service_name)


def record_model_outage(connection: sqlite3.Connection, model: RegisteredModel, outage: PaperwatchError) -> None:
    """Pause `model` with exponential back-off, at least as long as the service's own Retry-After, and note the
    model's name on `outage` so the worker can say which model it waits for."""
    outage.model_name = model.name
    retry_after_seconds = getattr(outage, "retry_after_seconds", None)
    record_service_outage(
        connection,
        model.service_name,
        str(outage),
        model.settings,
        minimum_pause_seconds=float(retry_after_seconds or 0.0),
    )
