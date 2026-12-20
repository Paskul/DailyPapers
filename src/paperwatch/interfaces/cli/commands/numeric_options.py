"""Argument types for the numbers a user types, so that a typo ends in a usage message and not in a traceback.

Each function is an argparse `type=`: it returns the value or raises `argparse.ArgumentTypeError`, which argparse
prints as `paperwatch: error: argument --port: ...`. This module imports nothing heavy (the parser is built on every
start).
"""

from __future__ import annotations

import argparse
import math

LARGEST_PORT = 65535
LARGEST_WINDOW_HOURS = 24.0 * 366  # a year of history is more than the database keeps


def port_number(text: str) -> int:
    """A TCP port from 0 to 65535 (0 asks the system for a free one)."""
    value = _whole_number(text)
    if not 0 <= value <= LARGEST_PORT:
        raise argparse.ArgumentTypeError(f"{text} is not a port number; use 1 to {LARGEST_PORT}, or 0 for a free port")
    return value


def positive_whole_number(text: str) -> int:
    value = _whole_number(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} must be 1 or more")
    return value


def whole_number(text: str) -> int:
    return _whole_number(text)


def hours_window(text: str) -> float:
    """A span of hours that is finite, above zero and at most a year."""
    value = _finite_number(text)
    if not 0 < value <= LARGEST_WINDOW_HOURS:
        raise argparse.ArgumentTypeError(f"{text} must be above 0 and at most {LARGEST_WINDOW_HOURS:g} hours")
    return value


def positive_number(text: str) -> float:
    value = _finite_number(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"{text} must be greater than 0")
    return value


def _whole_number(text: str) -> int:
    try:
        return int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not a whole number") from None


def _finite_number(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not a number") from None
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"'{text}' is not a finite number")
    return value
