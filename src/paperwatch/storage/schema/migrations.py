"""Migrations that take an existing database from one schema version to the next.

The schema changes only by appending a migration here. `SCHEMA_MIGRATIONS[n - 1]` takes a database from
version `n` to version `n + 1`, so `SCHEMA_VERSION == len(SCHEMA_MIGRATIONS) + 1` always holds. The same change goes
into the area modules, which describe the current schema that a new database is created with;
`tests/test_schema_migrations.py` names every difference between the two. Never edit a migration that is on the main
branch: somebody may have a database that it made.

`apply_schema_migrations` runs each pending migration in its own transaction, together with its version bump, so a
database is never left between two versions. It follows the procedure SQLite documents for a change that `ALTER TABLE`
cannot make (https://www.sqlite.org/lang_altertable.html#otheralter), so a migration may rebuild a table that other
tables refer to. Its statements are then, in this order: create `new_<table>`, copy the rows, drop the old table,
rename the new one to its name, create its indexes again.
"""

from __future__ import annotations

import sqlite3
from collections import Counter
from dataclasses import dataclass

from paperwatch.core.errors import DatabaseError
from paperwatch.storage.database_failures import DISK_FULL_HINT, is_disk_full_error
from paperwatch.storage.schema import SCHEMA_VERSION


@dataclass(frozen=True)
class SchemaMigration:
    """The statements that take a database from one schema version to the next."""

    description: str
    statements: tuple[str, ...]


SCHEMA_MIGRATIONS: tuple[SchemaMigration, ...] = (
    SchemaMigration(
        "indexes for the expiry of candidates and for the dashboard",
        (
            "CREATE INDEX candidate_topic_scores_by_edition ON candidate_topic_scores(edition_id)",
            "CREATE INDEX reviews_by_edition ON reviews(edition_id)",
            "CREATE INDEX bibliography_identifiers_by_confirmed_paper ON bibliography_identifiers(confirmed_paper_id)",
            "CREATE INDEX reference_selection_runs_by_parent_paper ON reference_selection_runs(parent_paper_id)",
            "CREATE INDEX reference_selections_by_parent_paper ON reference_selections(parent_paper_id)",
            "CREATE INDEX model_calls_by_job ON model_calls(job_id)",
        ),
    ),
)


def apply_schema_migrations(connection: sqlite3.Connection, version_before: int) -> int:
    """Apply every migration a database at `version_before` has not seen yet; return the version it ends at.

    Opens one write transaction per migration; call it outside any transaction. A migration that fails raises
    `DatabaseError` and is rolled back as a whole. While the statements run, foreign keys are not enforced: dropping
    a table to rebuild it would fail as soon as a row refers to one of its rows. They are checked before each commit
    instead, and enforced again at the end, whatever happened."""
    connection.execute("PRAGMA foreign_keys = OFF")  # SQLite ignores this inside a transaction
    try:
        for migration_number in range(version_before, SCHEMA_VERSION):
            _apply_migration(connection, SCHEMA_MIGRATIONS[migration_number - 1], version_after=migration_number + 1)
    finally:
        connection.execute("PRAGMA foreign_keys = ON")
    return max(version_before, SCHEMA_VERSION)


def _apply_migration(connection: sqlite3.Connection, migration: SchemaMigration, *, version_after: int) -> None:
    connection.execute("BEGIN IMMEDIATE")
    try:
        for statement in migration.statements:
            connection.execute(statement)
        broken_references = _describe_broken_references(connection)
        if broken_references:
            raise DatabaseError(
                f"schema migration to version {version_after} ({migration.description}) failed: rows would refer to "
                f"rows that do not exist ({broken_references})"
            )
        connection.execute(f"PRAGMA user_version = {version_after}")
        connection.execute("COMMIT")
    except BaseException as migration_error:
        if connection.in_transaction:  # after some errors, such as a full disk, SQLite has rolled back by itself
            connection.execute("ROLLBACK")
        if isinstance(migration_error, sqlite3.Error):
            raise DatabaseError(
                f"schema migration to version {version_after} ({migration.description}) failed: {migration_error}",
                operator_hint=DISK_FULL_HINT if is_disk_full_error(migration_error) else None,
            ) from migration_error
        raise


def _describe_broken_references(connection: sqlite3.Connection) -> str:
    """The rows whose foreign key names a missing row, counted per pair of tables; empty when there are none."""
    counts = Counter((row[0], row[2]) for row in connection.execute("PRAGMA foreign_key_check"))
    return ", ".join(f"{count} from {child} to {parent}" for (child, parent), count in sorted(counts.items()))
