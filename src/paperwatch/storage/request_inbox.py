"""The request inbox: a small SQLite file apart from the main database, where the dashboard leaves operator requests.

The dashboard process opens the main database read-only, always; this file is the only thing it writes. It appends a
request as `pending`; the pipeline (the scheduler, the worker, `collect`, `work`, `report`, or `paperwatch requests
apply`) applies pending requests in order through the same functions the command line uses and records the outcome
here. A request leaves `pending` exactly once: `record_operator_request_outcome` changes only a pending row.

The file has its own application id, so neither file can be mistaken for the other.
"""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from paperwatch.core.errors import DatabaseError, LinkInPlaceOfFile
from paperwatch.core.regular_files import open_regular_file

INBOX_APPLICATION_ID = 0x50774962  # 'PwIb': marks a SQLite file as a paperwatch request inbox
INBOX_SCHEMA_VERSION = 1
INBOX_TIMEOUT_SECONDS = 5.0
INBOX_FILE_MODE = 0o660  # the dashboard's account writes it; the pipeline's accounts (one group) apply it
INBOX_DIR_MODE = 0o770

INBOX_STATEMENTS: tuple[str, ...] = (
    """
CREATE TABLE operator_requests (                            -- one request from the dashboard page
    request_id      INTEGER PRIMARY KEY AUTOINCREMENT,      -- also the order in which requests are applied
    request_uid     TEXT NOT NULL UNIQUE,                   -- random; names the request in the main database
    requested_at    TEXT NOT NULL,
    requested_by    TEXT NOT NULL,                          -- 'dashboard:<login>' or 'dashboard:token'
    kind            TEXT NOT NULL,                          -- e.g. 'topic_pause' (app.operator_request_kinds)
    payload_json    TEXT NOT NULL,                          -- validated when posted, validated again when applied
    status          TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'applied', 'rejected', 'failed')),
    applied_at      TEXT,                                   -- when it left 'pending'
    result_message  TEXT                                    -- what applying did, or why it was refused
)""",
    "CREATE INDEX operator_requests_by_status ON operator_requests(status, request_id)",
)


class OperatorRequestStatus(StrEnum):
    PENDING = "pending"
    APPLIED = "applied"  # the change was made
    REJECTED = "rejected"  # the change was refused when applied (e.g. the topic was archived meanwhile)
    FAILED = "failed"  # applying failed unexpectedly; the message says why


@dataclass(frozen=True)
class StoredOperatorRequest:
    request_id: int
    request_uid: str
    requested_at: str
    requested_by: str
    kind: str
    payload_json: str
    status: OperatorRequestStatus
    applied_at: str | None
    result_message: str | None


def open_request_inbox(inbox_path: Path, *, create: bool) -> sqlite3.Connection | None:
    """A writable connection to the inbox. Without `create`, None when the file does not exist yet (nobody has
    asked for anything). With `create`, the directory and file are made, group-writable, with the schema. A link at
    the inbox's path raises LinkInPlaceOfFile: SQLite would otherwise open and write the file it points at."""
    if inbox_path.is_symlink():
        raise LinkInPlaceOfFile(inbox_path, "a symbolic link")
    if not inbox_path.is_file():
        if not create:
            return None
        if not inbox_path.parent.is_dir():
            inbox_path.parent.mkdir(mode=INBOX_DIR_MODE, parents=True, exist_ok=True)
            os.chmod(inbox_path.parent, INBOX_DIR_MODE)  # group-writable: SQLite makes its journal file there
        file_descriptor = open_regular_file(inbox_path, os.O_CREAT | os.O_WRONLY, INBOX_FILE_MODE)
        try:
            os.fchmod(file_descriptor, INBOX_FILE_MODE)  # the umask must not take the group's write access away
        finally:
            os.close(file_descriptor)
    connection = _connect(inbox_path, read_only=False)
    try:
        _initialize_or_check(connection, inbox_path)
    except BaseException:
        connection.close()
        raise
    return connection


def open_request_inbox_read_only(inbox_path: Path) -> sqlite3.Connection | None:
    """A read-only connection to the inbox, or None when it does not exist or holds no requests table yet."""
    if not inbox_path.is_file():
        return None
    connection = _connect(inbox_path, read_only=True)
    if _application_id(connection) != INBOX_APPLICATION_ID:
        connection.close()
        return None
    return connection


def _connect(inbox_path: Path, *, read_only: bool) -> sqlite3.Connection:
    try:
        connection = sqlite3.connect(
            f"{inbox_path.resolve().as_uri()}?mode={'ro' if read_only else 'rw'}",
            uri=True,
            timeout=INBOX_TIMEOUT_SECONDS,
            isolation_level=None,
        )
    except sqlite3.Error as sqlite_error:
        raise DatabaseError(
            f"cannot open the request inbox {inbox_path}: {sqlite_error}",
            operator_hint="the dashboard's account and the pipeline's accounts need read and write access to "
            "state/inbox/ (see the deployment notes)",
        ) from sqlite_error
    connection.row_factory = sqlite3.Row
    connection.execute(f"PRAGMA busy_timeout = {int(INBOX_TIMEOUT_SECONDS * 1000)}")
    if read_only:
        connection.execute("PRAGMA query_only = ON")
    return connection


def _application_id(connection: sqlite3.Connection) -> int:
    return int(connection.execute("PRAGMA application_id").fetchone()[0])


def _initialize_or_check(connection: sqlite3.Connection, inbox_path: Path) -> None:
    connection.execute("BEGIN IMMEDIATE")
    try:
        application_id = _application_id(connection)
        has_tables = connection.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()[0] > 0
        if application_id == 0 and not has_tables:
            for statement in INBOX_STATEMENTS:
                connection.execute(statement)
            connection.execute(f"PRAGMA application_id = {INBOX_APPLICATION_ID}")
            connection.execute(f"PRAGMA user_version = {INBOX_SCHEMA_VERSION}")
        elif application_id != INBOX_APPLICATION_ID:
            raise DatabaseError(
                f"{inbox_path} is not a paperwatch request inbox",
                operator_hint="move the file away; the dashboard creates a new inbox on the next request",
            )
    except BaseException:
        connection.execute("ROLLBACK")
        raise
    connection.execute("COMMIT")


def _request_from_row(row: sqlite3.Row) -> StoredOperatorRequest:
    return StoredOperatorRequest(
        request_id=int(row["request_id"]),
        request_uid=row["request_uid"],
        requested_at=row["requested_at"],
        requested_by=row["requested_by"],
        kind=row["kind"],
        payload_json=row["payload_json"],
        status=OperatorRequestStatus(row["status"]),
        applied_at=row["applied_at"],
        result_message=row["result_message"],
    )


def append_operator_request(
    connection: sqlite3.Connection,
    *,
    request_uid: str,
    kind: str,
    payload_json: str,
    requested_by: str,
    requested_at: str,
) -> StoredOperatorRequest:
    """Append one pending request and return it as stored."""
    connection.execute("BEGIN IMMEDIATE")
    try:
        cursor = connection.execute(
            """INSERT INTO operator_requests (request_uid, requested_at, requested_by, kind, payload_json)
               VALUES (?, ?, ?, ?, ?)""",
            (request_uid, requested_at, requested_by, kind, payload_json),
        )
        row = connection.execute("SELECT * FROM operator_requests WHERE request_id = ?", (cursor.lastrowid,)).fetchone()
    except BaseException:
        connection.execute("ROLLBACK")
        raise
    connection.execute("COMMIT")
    return _request_from_row(row)


def count_pending_operator_requests(connection: sqlite3.Connection) -> int:
    return int(connection.execute("SELECT COUNT(*) FROM operator_requests WHERE status = 'pending'").fetchone()[0])


def load_pending_operator_requests(connection: sqlite3.Connection, limit: int) -> list[StoredOperatorRequest]:
    """The oldest pending requests first, in the order they were made."""
    return [
        _request_from_row(row)
        for row in connection.execute(
            "SELECT * FROM operator_requests WHERE status = 'pending' ORDER BY request_id LIMIT ?", (limit,)
        )
    ]


def record_operator_request_outcome(
    connection: sqlite3.Connection,
    request_id: int,
    status: OperatorRequestStatus,
    result_message: str,
    applied_at: str,
) -> bool:
    """Move a pending request to its outcome. Returns False (and changes nothing) if it was no longer pending."""
    if status is OperatorRequestStatus.PENDING:
        raise ValueError("an outcome is applied, rejected, or failed")
    cursor = connection.execute(
        """UPDATE operator_requests SET status = ?, result_message = ?, applied_at = ?
           WHERE request_id = ? AND status = 'pending'""",
        (status.value, result_message, applied_at, request_id),
    )
    return cursor.rowcount == 1


def load_operator_request(connection: sqlite3.Connection, request_id: int) -> StoredOperatorRequest | None:
    row = connection.execute("SELECT * FROM operator_requests WHERE request_id = ?", (request_id,)).fetchone()
    return None if row is None else _request_from_row(row)


def load_operator_request_page(
    connection: sqlite3.Connection,
    *,
    status: OperatorRequestStatus | None,
    before_request_id: int | None,
    limit: int,
) -> list[StoredOperatorRequest]:
    """Requests newest first, optionally of one status, starting below `before_request_id` (the page cursor)."""
    conditions: list[str] = []
    values: list[object] = []
    if status is not None:
        conditions.append("status = ?")
        values.append(status.value)
    if before_request_id is not None:
        conditions.append("request_id < ?")
        values.append(before_request_id)
    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    return [
        _request_from_row(row)
        for row in connection.execute(
            f"SELECT * FROM operator_requests {where_clause} ORDER BY request_id DESC LIMIT ?",  # noqa: S608  # constant conditions only
            (*values, limit),
        )
    ]
