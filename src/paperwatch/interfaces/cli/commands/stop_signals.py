"""Ending a long-running command with SIGTERM exactly as with Ctrl+C.

`kill PID` (a service manager's stop, a closed terminal) sends SIGTERM. Commands that serve a page or own a temporary
home clean up when Ctrl+C raises KeyboardInterrupt in them; this makes SIGTERM raise the same exception, so the same
cleanup runs. SIGINT is not touched: a process started as a background job of a non-interactive shell inherits
"ignore SIGINT", and that choice of whoever started it stays.

A command that calls the model for hours uses `end_model_waits_on_stop_signals`: Ctrl+C, SIGTERM and a closed terminal
then end the wait for the model as in the worker (paperwatch.core.worker_stop), also when several calls run in threads
of their own. A signal that whoever started the process chose to ignore (`nohup`) stays ignored.
"""

from __future__ import annotations

import signal
from types import FrameType

from paperwatch.core.worker_stop import request_worker_stop, reset_worker_stop_request


def end_like_ctrl_c_on_sigterm() -> None:
    """Make SIGTERM raise KeyboardInterrupt in the main thread."""
    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)


def end_model_waits_on_stop_signals() -> None:
    """Make SIGINT, SIGTERM and SIGHUP raise WorkerStopRequested in the wait for the model, or before the next call."""
    reset_worker_stop_request()
    for signal_number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(signal_number) is not signal.SIG_IGN:
            signal.signal(signal_number, lambda _signal_number, _frame: request_worker_stop())


def _raise_keyboard_interrupt(signal_number: int, frame: FrameType | None) -> None:
    raise KeyboardInterrupt
