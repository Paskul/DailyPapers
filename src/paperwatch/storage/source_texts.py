"""Full text acquired for an edition (table `edition_source_texts`): the state of its download and extraction."""

from __future__ import annotations

import sqlite3

from paperwatch.core.clock import utc_now_timestamp


def mark_extracted_text_failed(connection: sqlite3.Connection, edition_id: str, *, error_message: str) -> None:
    """Record that the edition's extracted text can no longer be used (for example, the cached file is gone or was
    altered), so the edition is read from its next best text. Call inside a write transaction."""
    connection.execute(
        """UPDATE edition_source_texts SET extraction_status = 'failed', last_error = ?, updated_at = ?
           WHERE edition_id = ?""",
        (error_message, utc_now_timestamp(), edition_id),
    )
