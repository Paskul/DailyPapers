"""A consistent copy of the whole database, and a description of a database file to compare copies by.

Both work on database files through their own connections: the copy uses SQLite's online backup API, so other
processes may keep writing while it runs.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from paperwatch.storage.database import read_schema_version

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
    connection = sqlite3.connect(f"file:{database_path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def copy_database_snapshot(source_path: Path, snapshot_path: Path) -> None:
    """Copy the database into one self-contained file (rollback journal, no -wal beside it)."""
    source_connection = open_database_read_only(source_path)
    snapshot_connection = sqlite3.connect(snapshot_path)
    try:
        source_connection.backup(snapshot_connection)
        snapshot_connection.execute("PRAGMA journal_mode = DELETE")
    finally:
        snapshot_connection.close()
        source_connection.close()


def describe_database(database_path: Path) -> DatabaseDescription:
    """Schema version, integrity check, and the row count of each counted table (read-only)."""
    connection = open_database_read_only(database_path)
    try:
        existing_tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        return DatabaseDescription(
            schema_version=read_schema_version(connection),
            integrity_check=str(connection.execute("PRAGMA integrity_check").fetchone()[0]),
            row_counts={
                table_name: int(connection.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0])  # noqa: S608  # table names come from COUNTED_TABLES
                for table_name in COUNTED_TABLES
                if table_name in existing_tables
            },
        )
    finally:
        connection.close()
