"""A private, in-memory copy of a database, for work that writes scratch data and must leave the original untouched."""

from __future__ import annotations

import sqlite3


def copy_database_into_memory(source_connection: sqlite3.Connection) -> sqlite3.Connection:
    """A new in-memory database holding everything the source holds right now (SQLite's online backup, so a database
    that other processes are writing is copied consistently). The source is only read; the caller closes the copy."""
    memory_connection = sqlite3.connect(":memory:", isolation_level=None)
    try:
        source_connection.backup(memory_connection)
        memory_connection.row_factory = sqlite3.Row
        memory_connection.execute("PRAGMA foreign_keys = ON")
    except sqlite3.Error:
        memory_connection.close()
        raise
    return memory_connection
