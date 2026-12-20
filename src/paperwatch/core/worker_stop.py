"""Stopping the worker promptly, even in the middle of a long model call.

A long-paper job can run for hours. If the worker only stopped after the current job, systemd's TimeoutStopSec would
run out, the worker would be killed with SIGKILL, and its job would stay `running` until the lease expired, which
would cost the job an attempt.

SIGTERM / SIGINT call `request_worker_stop`. It always records the request. If the main thread is waiting for the
model at that moment (the reservation wait, the inference lock, or the HTTP request itself, all marked with
`interruptible_model_wait`), it raises WorkerStopRequested right there. That aborts the request, and llama-server
cancels the generation when the connection closes. Outside such a wait (a short database write, a file write) it only
records the request, and the next model wait raises it before it starts. The worker then puts the job back in the
queue WITHOUT charging an attempt. Validated stage results are already saved, so the next run continues where this one
stopped.

WorkerStopRequested derives from BaseException on purpose: generic `except Exception` handlers (the worker's "a bug
charges an attempt" path) must not swallow it.

The request is a plain flag, not a threading.Event: the signal handler runs in the main thread between two bytecodes
of whatever it interrupted, and an Event's set() takes a lock that the interrupted wait may be holding at that moment,
which would deadlock the worker for good. Waiting therefore sleeps in short slices and checks the flag.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager


class WorkerStopRequested(BaseException):
    """The operator or systemd asked the worker to stop; raised only inside an interruptible model wait."""


# How often a wait for a stop request looks at the flag: the longest a stop can go unnoticed while the loop sleeps.
STOP_CHECK_INTERVAL_SECONDS = 0.2

_stop_requested = False
_interruptible_waits_in_main_thread = 0


def request_worker_stop() -> None:
    """Called from the worker's signal handler (always in the main thread). Takes no lock."""
    global _stop_requested
    _stop_requested = True
    if _interruptible_waits_in_main_thread > 0:
        raise WorkerStopRequested("stop requested while waiting for the model; the job goes back to the queue")


def stop_was_requested() -> bool:
    return _stop_requested


def wait_for_stop_request(timeout_seconds: float) -> bool:
    """Sleep up to `timeout_seconds`, waking within STOP_CHECK_INTERVAL_SECONDS of a stop request. True if a stop
    was requested."""
    deadline = time.monotonic() + timeout_seconds
    while not _stop_requested:
        seconds_left = deadline - time.monotonic()
        if seconds_left <= 0:
            break
        time.sleep(min(seconds_left, STOP_CHECK_INTERVAL_SECONDS))
    return _stop_requested


def reset_worker_stop_request() -> None:
    """For a new worker loop in the same process (tests)."""
    global _stop_requested, _interruptible_waits_in_main_thread
    _stop_requested = False
    _interruptible_waits_in_main_thread = 0


def raise_if_stop_requested(what_was_about_to_start: str) -> None:
    """Raise WorkerStopRequested if a stop was requested. A job thread of a concurrent worker calls this before each
    model wait: the signal handler cannot interrupt another thread, so such a job finishes the call it is in and
    stops before the next one."""
    if _stop_requested:
        raise WorkerStopRequested(f"stop requested before {what_was_about_to_start}; the job goes back to the queue")


@contextmanager
def interruptible_model_wait() -> Iterator[None]:
    """Mark a wait for the model that a stop request may abort. Raises at once, in any thread, if a stop was already
    requested. Only the main thread counts as interruptible: signal handlers run there, so only there can the raise
    land inside this block; a job thread of a concurrent worker finishes the wait it is in."""
    global _interruptible_waits_in_main_thread
    in_main_thread = threading.current_thread() is threading.main_thread()
    raise_if_stop_requested("the model call started")
    if in_main_thread:
        _interruptible_waits_in_main_thread += 1
    try:
        yield
    finally:
        if in_main_thread:
            _interruptible_waits_in_main_thread -= 1
