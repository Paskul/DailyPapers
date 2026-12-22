"""A consistent copy of the whole database, and a description of a database file to compare copies by.

Both work on database files through their own connections: the copy uses SQLite's online backup API, so other
processes may keep writing while it runs.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from paperwatch.core.errors import DatabaseError
from paperwatch.storage.database_failures import database_failure
from paperwatch.storage.schema import APPLICATION_ID

# Tables whose row counts describe a database: what the user would miss if it were lost.
COUNTED_TABLES = (
    "papers",
    "paper_editions",
    "reviews",
    "review_topic_assessments",
    "review_evidence_passages",
    "comparisons",
    "reports",
    "report_items",
    "jobs",
    "model_calls",
)


@dataclass(frozen=True)
class DatabaseDescription:
    schema_version: int
    integrity_check: str  # 'ok', or SQLite's first reported problem
    row_counts: dict[str, int]  # of the COUNTED_TABLES the database has

    def as_manifest_fields(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "integrity_check": self.integrity_check,
            "row_counts": dict(self.row_counts),
        }


def open_database_read_only(database_path: Path) -> sqlite3.Connection:
    """A connection that cannot write to the database file."""
    # `as_uri` escapes "#", "?" and "%": unescaped, SQLite would open another file, and create it when it is missing.
    connection = sqlite3.connect(f"{database_path.resolve().as_uri()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def copy_database_snapshot(source_path: Path, snapshot_path: Path) -> None:
    """Copy the database into one self-contained file (rollback journal, no -wal beside it).

    Raises `DatabaseError` when SQLite cannot write the copy, and when the copy is not a paperwatch database."""
    try:
        with (
            closing(open_database_read_only(source_path)) as source_connection,
            closing(sqlite3.connect(snapshot_path)) as snapshot_connection,
        ):
            source_connection.backup(snapshot_connection)
            snapshot_connection.execute("PRAGMA journal_mode = DELETE")
            application_id = snapshot_connection.execute("PRAGMA application_id").fetchone()[0]
            schema_version = snapshot_connection.execute("PRAGMA user_version").fetchone()[0]
    except sqlite3.Error as sqlite_error:
        raise database_failure(source_path, "copy", sqlite_error) from sqlite_error
    if application_id != APPLICATION_ID or schema_version < 1:
        raise DatabaseError(f"the copy of {source_path} is not a paperwatch database: it has no paperwatch schema")


def describe_database(database_path: Path) -> DatabaseDescription:
    """Schema version, integrity check, and the row count of each counted table (read-only)."""
    connection = open_database_read_only(database_path)
    try:
        existing_tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        return DatabaseDescription(
            schema_version=int(connection.execute("PRAGMA user_version").fetchone()[0]),
            integrity_check=str(connection.execute("PRAGMA integrity_check").fetchone()[0]),
            row_counts={
                table_name: int(connection.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0])  # noqa: S608  # table names come from COUNTED_TABLES
                for table_name in COUNTED_TABLES
                if table_name in existing_tables
            },
        )
    finally:
        connection.close()
