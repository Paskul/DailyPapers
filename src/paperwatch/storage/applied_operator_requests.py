"""Dashboard requests whose change was made (`applied_operator_requests` in the main database).

The row is written in the same transaction as the change, so applying a request twice is impossible: the second
attempt finds the row and only tells the inbox what the first one did.
"""

from __future__ import annotations

import sqlite3


def find_applied_operator_request_message(connection: sqlite3.Connection, request_uid: str) -> str | None:
    """The result message of a request that was already applied, or None."""
    row = connection.execute(
        "SELECT result_message FROM applied_operator_requests WHERE request_uid = ?", (request_uid,)
    ).fetchone()
    return None if row is None else str(row[0])


def record_applied_operator_request(
    connection: sqlite3.Connection,
    *,
    request_uid: str,
    kind: str,
    requested_by: str,
    result_message: str,
    applied_at: str,
) -> None:
    """Call inside the write transaction that made the request's change."""
    connection.execute(
        """INSERT INTO applied_operator_requests (request_uid, kind, requested_by, result_message, applied_at)
           VALUES (?, ?, ?, ?, ?)""",
        (request_uid, kind, requested_by, result_message, applied_at),
    )
