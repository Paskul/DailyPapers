"""Reserve the next inference slot for a holder that must not wait behind the queue (the report).

The inference lock (inference_lock.py) gives one request at a time, but it is not fair: a worker that releases the
lock after one call could take it again for its next call before the report writer's retry notices. So the report
records a reservation row at its cutoff (paperwatch.storage.inference_reservations), and every other model call checks for an unexpired reservation BEFORE it
takes the lock, and waits while one exists. A running call is never interrupted; the worker yields at its next call
boundary. A reservation expires by itself (`reserved_until`), so a crashed report process cannot stall the worker.
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable

from paperwatch.core.clock import utc_now
from paperwatch.core.worker_stop import raise_if_stop_requested
from paperwatch.storage.inference_reservations import find_active_inference_reservation

RESERVATION_POLL_INTERVAL_SECONDS = 1.0


def wait_while_inference_is_reserved(
    connection: sqlite3.Connection, *, sleep_function: Callable[[float], None] = time.sleep
) -> float:
    """Block until no unexpired reservation exists. Returns the seconds waited (0.0 when nothing was reserved).

    Bounded by the reservations themselves: each one expires at its `reserved_until`."""
    started_monotonic = time.monotonic()
    while (reservation := find_active_inference_reservation(connection, utc_now())) is not None:
        raise_if_stop_requested("the report's reservation ended")  # job threads are not interrupted by the signal
        seconds_left = (reservation.reserved_until - utc_now()).total_seconds()
        sleep_function(max(0.05, min(RESERVATION_POLL_INTERVAL_SECONDS, seconds_left)))
    return time.monotonic() - started_monotonic
