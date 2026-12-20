"""Migrations that take a released database from one schema version to the next.

A released schema changes only by appending a migration here. `SCHEMA_MIGRATIONS[n - 1]` takes a database from
version `n` to version `n + 1`, so `SCHEMA_VERSION == len(SCHEMA_MIGRATIONS) + 1` always holds. The same change goes
into the area modules, which describe the current schema that a new database is created with. Never edit a migration
that has been released.

`apply_schema_migrations` runs each pending migration in its own transaction, together with its version bump, so a
database is never left between two versions.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from paperwatch.core.errors import DatabaseError
from paperwatch.storage.schema import SCHEMA_VERSION


@dataclass(frozen=True)
class SchemaMigration:
    """The statements that take a database from one schema version to the next."""

    description: str
    statements: tuple[str, ...]


SCHEMA_MIGRATIONS: tuple[SchemaMigration, ...] = ()


def apply_schema_migrations(connection: sqlite3.Connection, version_before: int) -> int:
    """Apply every migration a database at `version_before` has not seen yet; return the version it ends at.

    Opens one write transaction per migration; call it outside any transaction."""
    for migration_number in range(version_before, SCHEMA_VERSION):
        migration = SCHEMA_MIGRATIONS[migration_number - 1]
        connection.execute("BEGIN IMMEDIATE")
        try:
            for statement in migration.statements:
                connection.execute(statement)
            connection.execute(f"PRAGMA user_version = {migration_number + 1}")
        except BaseException as migration_error:
            connection.execute("ROLLBACK")
            if isinstance(migration_error, sqlite3.Error):
                raise DatabaseError(
                    f"schema migration to version {migration_number + 1} ({migration.description}) failed: "
                    f"{migration_error}"
                ) from migration_error
            raise
        connection.execute("COMMIT")
    return max(version_before, SCHEMA_VERSION)
