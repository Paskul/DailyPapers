"""Migrations between schema versions: a migration may rebuild a table that other rows refer to, never leaves a row
that refers to nothing, and leaves the database as it was when it fails."""

from __future__ import annotations

import sqlite3

import pytest
from conftest import open_test_database

from paperwatch.core.errors import DatabaseError
from paperwatch.storage.database import read_schema_version
from paperwatch.storage.schema import SCHEMA_VERSION, jobs
from paperwatch.storage.schema import migrations as migrations_module
from paperwatch.storage.schema.migrations import SCHEMA_MIGRATIONS, SchemaMigration, apply_schema_migrations

CREATE_JOBS, *CREATE_JOBS_INDEXES = jobs.STATEMENTS
REBUILD_JOBS = SchemaMigration(
    "rebuild the job queue",
    (
        CREATE_JOBS.replace("CREATE TABLE jobs", "CREATE TABLE new_jobs"),
        "INSERT INTO new_jobs SELECT * FROM jobs",
        "DROP TABLE jobs",
        "ALTER TABLE new_jobs RENAME TO jobs",
        *CREATE_JOBS_INDEXES,
    ),
)


@pytest.fixture
def connection_with_a_waiting_batch_request(tmp_path):
    """A database in which a row of `batch_requests` refers to a row of `jobs`."""
    connection = open_test_database(tmp_path / "paperwatch.sqlite3")
    connection.execute(
        """INSERT INTO jobs (job_id, job_key, kind, input_version, priority, within_class_order_primary,
                             within_class_order_secondary, status, max_attempts, due_at, created_at, updated_at)
           VALUES ('j_1', 'key', 'compare_reviews', 'v', 4, 0, 0, 'waiting_for_batch', 3, 't', 't', 't')"""
    )
    connection.execute(
        """INSERT INTO batch_requests (request_id, job_id, request_sha256, sequence_number, model_name, role_name,
                                       request_json, estimated_max_cost_usd, status, created_at)
           VALUES ('b_1', 'j_1', 'h', 1, 'hosted', 'comparer', '{}', 0.1, 'pending', 't')"""
    )
    yield connection
    connection.close()


def add_migration(monkeypatch: pytest.MonkeyPatch, migration: SchemaMigration) -> None:
    """Make `migration` the one that follows the current schema version."""
    monkeypatch.setattr(migrations_module, "SCHEMA_VERSION", SCHEMA_VERSION + 1)
    monkeypatch.setattr(migrations_module, "SCHEMA_MIGRATIONS", (*SCHEMA_MIGRATIONS, migration))


def contents(connection: sqlite3.Connection) -> list[str]:
    """The whole database as SQL text."""
    return list(connection.iterdump())


def foreign_keys_are_enforced(connection: sqlite3.Connection) -> bool:
    return bool(connection.execute("PRAGMA foreign_keys").fetchone()[0])


def test_a_migration_can_rebuild_a_table_that_other_rows_refer_to(connection_with_a_waiting_batch_request, monkeypatch):
    connection = connection_with_a_waiting_batch_request
    add_migration(monkeypatch, REBUILD_JOBS)

    assert apply_schema_migrations(connection, SCHEMA_VERSION) == SCHEMA_VERSION + 1

    assert read_schema_version(connection) == SCHEMA_VERSION + 1
    assert [row["job_id"] for row in connection.execute("SELECT job_id FROM jobs")] == ["j_1"]
    assert [row["job_id"] for row in connection.execute("SELECT job_id FROM batch_requests")] == ["j_1"]
    assert foreign_keys_are_enforced(connection)
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):  # the reference leads to the rebuilt table
        connection.execute("DELETE FROM jobs")


def test_a_migration_that_would_leave_a_row_referring_to_nothing_changes_nothing(
    connection_with_a_waiting_batch_request, monkeypatch
):
    connection = connection_with_a_waiting_batch_request
    contents_before = contents(connection)
    add_migration(monkeypatch, SchemaMigration("forget the jobs", ("DELETE FROM jobs",)))

    with pytest.raises(DatabaseError, match=r"forget the jobs.*1 from batch_requests to jobs"):
        apply_schema_migrations(connection, SCHEMA_VERSION)

    assert contents(connection) == contents_before
    assert read_schema_version(connection) == SCHEMA_VERSION
    assert foreign_keys_are_enforced(connection)


def test_a_migration_that_fails_after_dropping_a_table_changes_nothing(
    connection_with_a_waiting_batch_request, monkeypatch
):
    connection = connection_with_a_waiting_batch_request
    contents_before = contents(connection)
    add_migration(monkeypatch, SchemaMigration("half a rebuild", (*REBUILD_JOBS.statements[:3], "NOT VALID SQL")))

    with pytest.raises(DatabaseError, match="half a rebuild"):
        apply_schema_migrations(connection, SCHEMA_VERSION)

    assert contents(connection) == contents_before
    assert read_schema_version(connection) == SCHEMA_VERSION
    assert foreign_keys_are_enforced(connection)
