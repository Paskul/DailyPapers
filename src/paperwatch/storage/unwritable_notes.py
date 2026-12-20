"""Rows whose notes are never written because an id that would become part of the note's path is not an internal id.

paperwatch writes such ids itself, so a row like this means the database was changed outside paperwatch (another
account with write access, a tampered backup). The worker and `report` skip the note, name the row in one log line
and leave the committed result as it is (rendering/note_locations.py); `paperwatch status` counts the rows here.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from paperwatch.core.identifiers import COMPARISON_ID_PREFIX, PAPER_ID_PREFIX, REVIEW_ID_PREFIX

INTERNAL_ID_HEX_DIGITS = 16


def _internal_id_glob(prefix: str) -> str:
    return f"{prefix}_" + "[0-9a-f]" * INTERNAL_ID_HEX_DIGITS


@dataclass(frozen=True)
class UnwritableNoteCounts:
    reviews: int
    comparisons: int

    @property
    def total(self) -> int:
        return self.reviews + self.comparisons


def count_rows_with_unwritable_notes(connection: sqlite3.Connection) -> UnwritableNoteCounts:
    """How many reviews and comparisons have an id (their own, or their paper's) that is not an internal id."""
    review_count = connection.execute(
        "SELECT COUNT(*) FROM reviews WHERE NOT (review_id GLOB ? AND paper_id GLOB ?)",
        (_internal_id_glob(REVIEW_ID_PREFIX), _internal_id_glob(PAPER_ID_PREFIX)),
    ).fetchone()[0]
    comparison_count = connection.execute(
        "SELECT COUNT(*) FROM comparisons WHERE NOT comparison_id GLOB ?", (_internal_id_glob(COMPARISON_ID_PREFIX),)
    ).fetchone()[0]
    return UnwritableNoteCounts(int(review_count), int(comparison_count))
