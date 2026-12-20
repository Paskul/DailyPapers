"""Opening the database read-only without insisting on this code's schema version.

A read-only connection is opened with SQLite's `mode=ro` and `PRAGMA query_only`, so even a bug cannot change the
pipeline's state. Unlike `database.open_initialized_database`, it never creates or migrates a database and accepts an
older or newer paperwatch schema, so the dashboard keeps working beside a process of another version. Every paperwatch
schema holds the baseline's tables, so callers may rely on them; a file without tables or one that is not a
paperwatch database is refused.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from paperwatch.core.errors import DatabaseError
from paperwatch.storage.database import DatabaseFileState, inspect_database_file, unrecognized_database_error

READ_TIMEOUT_SECONDS = 5.0


def open_read_only_database(database_path: Path) -> sqlite3.Connection:
    """A read-only connection with rows addressable by column name; refuses a missing or empty file and a file that is
    not a paperwatch database."""
    if not database_path.is_file():
        raise DatabaseError(
            f"database {database_path} does not exist", operator_hint="run setup (or `paperwatch init`) first"
        )
    inspection = inspect_database_file(database_path)
    file_state = inspection.state
    if file_state is DatabaseFileState.UNRECOGNIZED:
        raise unrecognized_database_error(database_path, inspection)
    if file_state is DatabaseFileState.EMPTY:
        raise DatabaseError(
            f"database {database_path} has no tables yet", operator_hint="run setup (or `paperwatch init`) first"
        )
    try:
        connection = sqlite3.connect(
            f"{database_path.resolve().as_uri()}?mode=ro", uri=True, timeout=READ_TIMEOUT_SECONDS, isolation_level=None
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        connection.execute(f"PRAGMA busy_timeout = {int(READ_TIMEOUT_SECONDS * 1000)}")
        return connection
    except sqlite3.Error as sqlite_error:
        raise DatabaseError(
            f"cannot open database {database_path} read-only: {sqlite_error}",
            operator_hint="the dashboard's account must be in the shared state group "
            "(paperwatch-state) to read the hardened deployment",
        ) from sqlite_error
