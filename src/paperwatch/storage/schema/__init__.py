"""The database schema: one module per area, each an ordered tuple of `CREATE TABLE` and `CREATE INDEX` statements.

A new database gets every statement below in one transaction, `PRAGMA application_id = APPLICATION_ID` (so the file
can be recognised as a paperwatch database), and `PRAGMA user_version = SCHEMA_VERSION`.

The area modules always describe the current schema. Once a schema version has been released, it changes only by
appending a migration to `paperwatch.storage.schema.migrations` that takes released databases to the next version,
together with the same change in the area modules and a higher `SCHEMA_VERSION`.
"""

from __future__ import annotations

from paperwatch.storage.schema import (
    batches,
    catalog,
    discovery,
    evaluation,
    fulltext,
    jobs,
    models,
    operations,
    reading,
    reporting,
    screening,
    seeds,
    topics,
)

SCHEMA_VERSION = 1

APPLICATION_ID = 0x50774462  # 'PwDb': marks a SQLite file as a paperwatch database

# Areas in creation order: an area's tables refer only to tables of areas above it.
SCHEMA_AREAS = (
    catalog,
    topics,
    seeds,
    jobs,
    batches,
    fulltext,
    screening,
    reading,
    discovery,
    models,
    reporting,
    operations,
    evaluation,
)

SCHEMA_STATEMENTS: tuple[str, ...] = tuple(statement for area in SCHEMA_AREAS for statement in area.STATEMENTS)
