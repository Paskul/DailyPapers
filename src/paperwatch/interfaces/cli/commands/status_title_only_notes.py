"""The `paperwatch status` line for today's notes: candidates without an abstract or a text, noted instead of read."""

from __future__ import annotations

import sqlite3
from zoneinfo import ZoneInfo

from paperwatch.core.clock import day_start_timestamp_at, utc_now
from paperwatch.core.plurals import count_noun
from paperwatch.storage.title_only_notes import count_notes_since


def print_title_only_notes_today(connection: sqlite3.Connection, report_timezone: ZoneInfo) -> None:
    """Today's notes, when there are any."""
    noted_today = count_notes_since(connection, day_start_timestamp_at(utc_now(), report_timezone))
    if noted_today:
        print(
            f"Noted, not read today: {count_noun(noted_today, 'paper')} relevant by title with no abstract or open text "
            "(the report lists them; `paperwatch explain PAPER` says why)"
        )
