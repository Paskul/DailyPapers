"""The database schema and how a database file is opened: created when empty, opened when current, refused when it
comes from a newer paperwatch, and refused untouched when it is a paperwatch 0.1 database or another program's file."""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
from collections.abc import Iterable
from pathlib import Path

import pytest

from paperwatch.core.errors import DatabaseError, UnrecognizedDatabaseFile
from paperwatch.storage import database as database_module
from paperwatch.storage.database import (
    DatabaseFileState,
    initialize_database,
    inspect_database_file,
    open_initialized_database,
    read_application_id,
    read_schema_version,
)
from paperwatch.storage.database_failures import database_failure
from paperwatch.storage.dispatch_order import dispatch_order_for_operator_request
from paperwatch.storage.jobs import enqueue_job_if_absent
from paperwatch.storage.schema import APPLICATION_ID, SCHEMA_AREAS, SCHEMA_STATEMENTS, SCHEMA_VERSION
from paperwatch.storage.schema import migrations as migrations_module
from paperwatch.storage.schema.migrations import SCHEMA_MIGRATIONS, SchemaMigration, apply_schema_migrations
from paperwatch.storage.schema.structure import read_version_1_schema


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_foreign_database(path: Path, *, user_version: int, application_id: int = 0) -> None:
    """A SQLite file with a table, in rollback-journal mode, as paperwatch 0.1 or another program would leave it."""
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE papers (paper_id TEXT PRIMARY KEY, title TEXT NOT NULL)")
    connection.execute("INSERT INTO papers VALUES ('p_1', 'An old paper')")
    connection.execute(f"PRAGMA user_version = {user_version}")
    connection.execute(f"PRAGMA application_id = {application_id}")
    connection.commit()
    connection.close()


def test_an_empty_file_gets_the_baseline_schema_application_id_and_version(tmp_path):
    database_path = tmp_path / "paperwatch.sqlite3"
    database_path.touch()
    initialization = initialize_database(database_path)
    assert initialization.created_schema and initialization.version_after == SCHEMA_VERSION

    connection = open_initialized_database(database_path)
    assert read_application_id(connection) == APPLICATION_ID
    assert read_schema_version(connection) == SCHEMA_VERSION
    created_names = {row["name"] for row in connection.execute("SELECT name FROM sqlite_master WHERE sql IS NOT NULL")}
    assert len(created_names) == len(SCHEMA_STATEMENTS)
    assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
    connection.close()


def test_a_current_database_opens_and_initializing_it_again_changes_nothing(tmp_path):
    database_path = tmp_path / "paperwatch.sqlite3"
    initialize_database(database_path)
    connection = open_initialized_database(database_path)
    connection.execute("""INSERT INTO service_state (service, consecutive_failures) VALUES ('model-server', 2)""")
    connection.close()

    again = initialize_database(database_path)
    assert (again.version_before, again.version_after, again.created_schema) == (SCHEMA_VERSION, SCHEMA_VERSION, False)
    assert inspect_database_file(database_path).state is DatabaseFileState.CURRENT
    connection = open_initialized_database(database_path)
    assert connection.execute("SELECT consecutive_failures FROM service_state").fetchone()[0] == 2
    connection.close()


def test_a_database_from_a_newer_paperwatch_is_refused_and_left_unchanged(tmp_path):
    database_path = tmp_path / "paperwatch.sqlite3"
    initialize_database(database_path)
    connection = sqlite3.connect(database_path)
    connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    connection.close()
    digest_before = file_sha256(database_path)

    for open_database in (open_initialized_database, initialize_database):
        with pytest.raises(DatabaseError, match="newer than this code") as refusal:
            open_database(database_path)
        assert "upgrade paperwatch" in (refusal.value.operator_hint or "")
    assert file_sha256(database_path) == digest_before


@pytest.mark.parametrize(
    ("user_version", "application_id"),
    [(12, 0), (0, 0), (SCHEMA_VERSION, 0x12345678)],
    ids=["paperwatch-0.1-database", "foreign-sqlite-file", "foreign-application-id"],
)
def test_an_old_or_foreign_database_is_refused_with_advice_and_never_modified(tmp_path, user_version, application_id):
    database_path = tmp_path / "paperwatch.sqlite3"
    write_foreign_database(database_path, user_version=user_version, application_id=application_id)
    digest_before = file_sha256(database_path)

    for open_database in (open_initialized_database, initialize_database):
        with pytest.raises(UnrecognizedDatabaseFile) as refusal:
            open_database(database_path)
        assert str(database_path) in str(refusal.value)
        if application_id in (0, APPLICATION_ID):  # said to be an earlier layout: both versions are named
            assert f"schema version {user_version}" in str(refusal.value)
            assert f"expects schema version {SCHEMA_VERSION}" in str(refusal.value)
        else:
            assert "another program" in str(refusal.value)
        hint = refusal.value.operator_hint or ""
        assert ("`state` directory" in hint and "paperwatch init" in hint) == (application_id in (0, APPLICATION_ID))
        assert refusal.value.failed_component == "database"
    assert file_sha256(database_path) == digest_before
    connection = sqlite3.connect(database_path)
    assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "delete"  # not switched to WAL
    connection.close()


def test_a_file_that_is_not_sqlite_is_refused_and_never_modified(tmp_path):
    database_path = tmp_path / "paperwatch.sqlite3"
    database_path.write_bytes(b"not a database, just some bytes" * 100)
    with pytest.raises(UnrecognizedDatabaseFile) as refusal:
        initialize_database(database_path)
    assert "not a SQLite database" in str(refusal.value) and "state` directory" not in (
        refusal.value.operator_hint or ""
    )
    assert database_path.read_bytes() == b"not a database, just some bytes" * 100


def test_init_refuses_an_old_database_and_names_the_file(initialized_home):
    database_path = initialized_home.home_dir / "state" / "paperwatch.sqlite3"
    for leftover in database_path.parent.glob("paperwatch.sqlite3*"):
        leftover.unlink()
    write_foreign_database(database_path, user_version=12)
    digest_before = file_sha256(database_path)

    init_result = initialized_home.run_cli("init")
    assert init_result.exit_code == UnrecognizedDatabaseFile.process_exit_code
    assert str(database_path) in init_result.stderr and "paperwatch init" in init_result.stderr
    assert file_sha256(database_path) == digest_before


def test_schema_version_counts_the_baseline_and_every_migration():
    assert SCHEMA_VERSION == len(SCHEMA_MIGRATIONS) + 1


def test_every_schema_statement_creates_a_table_or_an_index_and_each_area_has_some():
    assert all(area.STATEMENTS for area in SCHEMA_AREAS)
    for statement in SCHEMA_STATEMENTS:
        assert statement.lstrip().startswith(("CREATE TABLE ", "CREATE INDEX ", "CREATE UNIQUE INDEX ")), statement


def schema_digest(statements: Iterable[str]) -> str:
    """A digest of schema statements that ignores their comments and layout."""
    normalized = [" ".join(re.sub(r"--[^\n]*", "", statement).split()) for statement in statements]
    return hashlib.sha256("\n".join(normalized).encode("utf-8")).hexdigest()


# The digest of each schema version. A schema change is a migration and a higher SCHEMA_VERSION with a new line here;
# the line of a version that is on the main branch never changes (CONTRIBUTING.md, "A store or a schema change").
SCHEMA_DIGEST_BY_VERSION = {
    1: "9da9139c6d7983936eb4588ff03f87ddfb051860c5d6a4ead9ff668889b33a45",
    2: "52ca37674cf2ebbcadc8b6fa94bf961e6875e4e4e45bcb8c704ff3ff08e7c669",
}


def test_a_changed_schema_is_a_deliberate_change_of_the_recorded_digest():
    assert schema_digest(SCHEMA_STATEMENTS) == SCHEMA_DIGEST_BY_VERSION.get(SCHEMA_VERSION), (
        "The schema statements changed (comments and layout do not count), so a database made before this change no "
        "longer matches the code. Append the change to a migration for a new version, raise SCHEMA_VERSION and record "
        f"the new version's digest in SCHEMA_DIGEST_BY_VERSION. The digest now: {schema_digest(SCHEMA_STATEMENTS)}"
    )


def test_the_frozen_first_version_is_never_changed():
    statements = re.sub(r"--[^\n]*", "", read_version_1_schema()).split(";")
    assert schema_digest(statement for statement in statements if statement.strip()) == SCHEMA_DIGEST_BY_VERSION[1]


def test_a_migration_runs_in_one_transaction_with_its_version_bump(tmp_path, monkeypatch):
    database_path = tmp_path / "paperwatch.sqlite3"
    initialize_database(database_path)
    adds_a_table = SchemaMigration("adds a table", ("CREATE TABLE added_later (value TEXT)",))
    fails_halfway = SchemaMigration("fails halfway", ("CREATE TABLE half_done (value TEXT)", "NOT VALID SQL"))
    for module in (migrations_module, database_module):
        monkeypatch.setattr(module, "SCHEMA_VERSION", SCHEMA_VERSION + 2, raising=False)
    monkeypatch.setattr(migrations_module, "SCHEMA_MIGRATIONS", (*SCHEMA_MIGRATIONS, adds_a_table, fails_halfway))

    with pytest.raises(DatabaseError, match="fails halfway") as failure:
        initialize_database(database_path)
    (backup_path,) = (tmp_path / "backups").iterdir()
    assert str(backup_path) in (failure.value.operator_hint or "")
    connection = sqlite3.connect(database_path)
    table_names = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert "added_later" in table_names and "half_done" not in table_names
    assert read_schema_version(connection) == SCHEMA_VERSION + 1
    connection.close()

    connection = sqlite3.connect(database_path, isolation_level=None)
    assert apply_schema_migrations(connection, SCHEMA_VERSION + 2) == SCHEMA_VERSION + 2  # nothing left to apply
    connection.close()


def _insert_job(connection: sqlite3.Connection, kind: str, input_json: str) -> None:
    connection.execute(
        """INSERT INTO jobs (job_id, job_key, kind, input_version, input_json, priority, within_class_order_primary,
                             within_class_order_secondary, status, max_attempts, due_at, created_at, updated_at)
           VALUES (?, ?, ?, 'v', ?, 1, 0, 0, 'queued', 3, 't', 't', 't')""",
        (f"j_{kind}_{len(input_json)}", f"{kind}:{input_json}", kind, input_json),
    )


def test_the_schema_refuses_a_reading_job_that_does_not_name_its_text_kind_and_generation(tmp_path):
    database_path = tmp_path / "paperwatch.sqlite3"
    initialize_database(database_path)
    connection = open_initialized_database(database_path)
    _insert_job(
        connection, "review_paper", '{"edition_id": "e_1", "reading_generation": "initial", "text_kind": "abstract"}'
    )
    for incomplete_input in ('{"edition_id": "e_1", "reading_generation": "initial"}', '{"edition_id": "e_1"}'):
        with pytest.raises(sqlite3.IntegrityError):
            _insert_job(connection, "review_paper", incomplete_input)
    _insert_job(connection, "compare_reviews", '{"review_id_a": "r_1", "review_id_b": "r_2"}')  # other kinds: free
    connection.close()


def test_the_schema_refuses_a_topic_assessment_on_any_scale_but_the_0_to_100_priority(tmp_path):
    database_path = tmp_path / "paperwatch.sqlite3"
    initialize_database(database_path)
    connection = open_initialized_database(database_path)
    connection.execute("PRAGMA foreign_keys = OFF")  # only the assessment row is under test
    insert = """INSERT INTO review_topic_assessments (review_id, topic_id, topic_profile_sha256,
                    topic_relevance_sha256, topic_score, score_scale, assessment_json, role_name, prompt_version,
                    assessed_at)
                VALUES ('r_1', ?, 'h', 'h', 3, ?, '{}', 'topic_assessor', 'v1', 't')"""
    connection.execute(insert, ("accepted", "priority_0_to_100"))
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(insert, ("refused", "rating_0_to_4"))
    connection.close()


def test_queueing_a_malformed_reading_job_raises_instead_of_being_ignored(tmp_path):
    database_path = tmp_path / "paperwatch.sqlite3"
    initialize_database(database_path)
    connection = open_initialized_database(database_path)
    with pytest.raises(sqlite3.IntegrityError):
        enqueue_job_if_absent(
            connection,
            job_key="malformed",
            kind="review_paper",
            paper_id=None,
            input_version="v",
            input_payload={"edition_id": "e_1"},
            dispatch_order=dispatch_order_for_operator_request(),
            max_attempts=3,
        )
    connection.close()


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_a_database_in_a_directory_this_account_cannot_write_is_a_permission_problem_not_an_old_database(tmp_path):
    database_path = tmp_path / "state" / "paperwatch.sqlite3"
    database_path.parent.mkdir()
    initialize_database(database_path)
    for leftover in database_path.parent.glob("paperwatch.sqlite3-*"):
        leftover.unlink()
    database_path.parent.chmod(0o500)
    try:
        with pytest.raises(DatabaseError) as failure:
            open_initialized_database(database_path)
    finally:
        database_path.parent.chmod(0o700)
    assert not isinstance(failure.value, UnrecognizedDatabaseFile)
    assert "permissions" in (failure.value.operator_hint or "")
    assert "move the `state`" not in (failure.value.operator_hint or "")


def test_a_database_locked_by_another_process_is_reported_as_busy_with_a_hint_to_wait(tmp_path):
    failure = database_failure(tmp_path / "paperwatch.sqlite3", "read", sqlite3.OperationalError("database is locked"))
    assert not isinstance(failure, UnrecognizedDatabaseFile)
    assert "holds the database" in (failure.operator_hint or "") and "database is locked" in str(failure)
