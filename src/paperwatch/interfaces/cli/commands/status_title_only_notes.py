"""The `paperwatch status` line for today's notes: candidates without an abstract or a text, noted instead of read."""

from __future__ import annotations

import sqlite3

from paperwatch.core.clock import format_utc_timestamp, utc_now
from paperwatch.core.plurals import count_noun
from paperwatch.storage.title_only_notes import count_notes_since


def print_title_only_notes_today(connection: sqlite3.Connection) -> None:
    """Today's (UTC) notes, when there are any."""
    moment = utc_now()
    noted_today = count_notes_since(
        connection, format_utc_timestamp(moment.replace(hour=0, minute=0, second=0, microsecond=0))
    )
    if noted_today:
        print(
            f"Noted, not read today (UTC): {count_noun(noted_today, 'paper')} relevant by title with no abstract or open text "
            "(the report lists them; `paperwatch explain PAPER` says why)"
        )
