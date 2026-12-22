"""A consistent copy of the whole database, the copy `paperwatch init` keeps from before a migration, and a description
of a database file to compare copies by.

All work on database files through their own connections: the copy uses SQLite's online backup API, so other processes
may keep writing while it runs.
"""

from __future__ import annotations

import shutil
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from paperwatch.core.errors import DatabaseError
from paperwatch.core.private_file_creation import create_private_directory, create_private_empty_file
from paperwatch.storage.database_failures import database_failure
from paperwatch.storage.schema import APPLICATION_ID

MIGRATION_BACKUP_DIRECTORY_NAME = "backups"  # beside the database
MIGRATION_BACKUPS_KEPT = 3
BYTES_PER_MEGABYTE = 1_000_000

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
        raise database_failure(source_path, f"write {snapshot_path}, a copy of", sqlite_error) from sqlite_error
    if application_id != APPLICATION_ID or schema_version < 1:
        raise DatabaseError(f"the copy of {source_path} is not a paperwatch database: it has no paperwatch schema")


def back_up_before_migration(database_path: Path, schema_version: int, *, moment: datetime) -> Path:
    """Copy the database into `backups/` beside it, readable by its owner only, and return the path of the copy.
    Afterwards the oldest copies go, so that MIGRATION_BACKUPS_KEPT remain.

    Raises `DatabaseError` when the disk has too little room for the copy and the migration (which may write each table
    once more), or when the copy fails. Then no copy is left behind and the older ones stay."""
    backup_dir = database_path.parent / MIGRATION_BACKUP_DIRECTORY_NAME
    backup_path = backup_dir / f"{database_path.stem}-{moment:%Y%m%dT%H%M%SZ}-v{schema_version}.sqlite3"
    partial_path = backup_path.with_suffix(".partial")
    try:
        create_private_directory(backup_dir)
        write_ahead_log_path = database_path.with_name(f"{database_path.name}-wal")
        database_bytes = sum(path.stat().st_size for path in (database_path, write_ahead_log_path) if path.exists())
        free_bytes = shutil.disk_usage(backup_dir).free
        if free_bytes < 2 * database_bytes:
            raise DatabaseError(
                f"the copy and the migration need {2 * database_bytes / BYTES_PER_MEGABYTE:,.0f} MB, and the disk has "
                f"{free_bytes / BYTES_PER_MEGABYTE:,.0f} MB free",
                operator_hint="free some space on the disk, then run `paperwatch init` again",
            )
        create_private_empty_file(partial_path)
        copy_database_snapshot(database_path, partial_path)
        partial_path.rename(backup_path)
        for old_backup_path in sorted(backup_dir.glob(f"{database_path.stem}-*-v*.sqlite3"))[:-MIGRATION_BACKUPS_KEPT]:
            old_backup_path.unlink()
        for leftover_path in backup_dir.glob(f"{database_path.stem}-*-v*.partial"):  # of a copy that was killed
            leftover_path.unlink()
    except (DatabaseError, OSError) as failure:
        partial_path.unlink(missing_ok=True)
        raise DatabaseError(
            f"database {database_path} was not migrated, because the backup before it failed: {failure}",
            operator_hint=failure.operator_hint if isinstance(failure, DatabaseError) else None,
        ) from failure
    return backup_path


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
