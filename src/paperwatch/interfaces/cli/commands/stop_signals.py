"""Ending a long-running command with SIGTERM exactly as with Ctrl+C.

`kill PID` (a service manager's stop, a closed terminal) sends SIGTERM. Commands that serve a page or own a temporary
home clean up when Ctrl+C raises KeyboardInterrupt in them; this makes SIGTERM raise the same exception, so the same
cleanup runs. SIGINT is not touched: a process started as a background job of a non-interactive shell inherits
"ignore SIGINT", and that choice of whoever started it stays.
"""

from __future__ import annotations

import signal
from types import FrameType


def end_like_ctrl_c_on_sigterm() -> None:
    """Make SIGTERM raise KeyboardInterrupt in the main thread."""
    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)


def _raise_keyboard_interrupt(signal_number: int, frame: FrameType | None) -> None:
    raise KeyboardInterrupt
