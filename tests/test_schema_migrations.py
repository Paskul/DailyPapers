"""Migrations between schema versions: a migrated database is structured like a new one and keeps its rows. A migration
may rebuild a table that other rows refer to, never leaves a row that refers to nothing, and leaves the database as it
was when it fails."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from conftest import open_test_database

from paperwatch.core.errors import DatabaseError
from paperwatch.storage.database import (
    MAXIMUM_DIFFERENCES_SHOWN,
    connect_database,
    initialize_database,
    read_schema_version,
)
from paperwatch.storage.schema import APPLICATION_ID, SCHEMA_VERSION, jobs
from paperwatch.storage.schema import migrations as migrations_module
from paperwatch.storage.schema.migrations import SCHEMA_MIGRATIONS, SchemaMigration, apply_schema_migrations
from paperwatch.storage.schema.structure import (
    DatabaseStructure,
    describe_structure_differences,
    read_structure,
    read_version_1_schema,
    structure_of_version,
)

VERSION_1_ROWS = Path(__file__).parent / "fixtures" / "schema_version_1_rows.sql"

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


def create_version_1_database(database_path: Path) -> None:
    """A database as version 1 of the schema made it, with a row in every table."""
    with closing(sqlite3.connect(database_path)) as connection:
        connection.executescript(read_version_1_schema())
        connection.executescript("PRAGMA foreign_keys = ON;" + VERSION_1_ROWS.read_text("utf-8"))
        connection.execute(f"PRAGMA application_id = {APPLICATION_ID}")
        connection.execute("PRAGMA user_version = 1")


def rows_of_version_1(database_path: Path) -> dict[str, list[tuple[object, ...]]]:
    """Every row of the tables of version 1, without the columns that a later version added."""
    with closing(sqlite3.connect(database_path)) as connection:
        return {
            table_name: connection.execute(
                f"SELECT {', '.join(part.split()[1] for part in parts if part.startswith('column '))} FROM {table_name}"  # noqa: S608  # names from the frozen schema
            ).fetchall()
            for table_name, parts in structure_of_version(1).items()
        }


def names_of_tables_and_indexes(connection: sqlite3.Connection) -> set[str]:
    return {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE sql IS NOT NULL")}


def test_a_migrated_version_1_database_is_structured_like_a_new_one_and_keeps_its_rows(tmp_path):
    migrated_path, new_path = tmp_path / "migrated.sqlite3", tmp_path / "new.sqlite3"
    create_version_1_database(migrated_path)
    rows_before = rows_of_version_1(migrated_path)
    assert all(rows_before.values())  # the fixture has a row for every table

    assert initialize_database(migrated_path).version_before == 1
    initialize_database(new_path)

    with closing(connect_database(migrated_path)) as migrated, closing(connect_database(new_path)) as new:
        assert describe_structure_differences(read_structure(migrated), read_structure(new)) == [], (
            "The migrations do not lead to the schema of the area modules. Append the missing statements to the last "
            "migration in storage/schema/migrations.py, or to a new one if that is on the main branch already."
        )
        assert names_of_tables_and_indexes(migrated) == names_of_tables_and_indexes(new)
        assert read_schema_version(migrated) == SCHEMA_VERSION
    assert rows_of_version_1(migrated_path) == rows_before


@pytest.mark.parametrize("schema_version", [1, SCHEMA_VERSION])
def test_init_names_what_a_database_lacks_of_its_version_and_leaves_it_unchanged(tmp_path, schema_version):
    """As a development state would leave it: `init` called such a database current, and a command failed later."""
    database_path = tmp_path / "paperwatch.sqlite3"
    create_version_1_database(database_path)
    if schema_version == SCHEMA_VERSION:
        initialize_database(database_path)
    with closing(sqlite3.connect(database_path)) as connection:
        connection.execute("ALTER TABLE jobs DROP COLUMN new_release_fresh_until")
        connection.execute("DROP INDEX papers_by_discovery_time")
        connection.commit()
        contents_before = contents(connection)

    with pytest.raises(
        DatabaseError, match=f"says that it has schema version {schema_version}.* in 2 points"
    ) as refusal:
        initialize_database(database_path)

    assert refusal.value.detail_lines == (
        "jobs: column new_release_fresh_until is missing",
        "papers: index papers_by_discovery_time is missing",
    )
    assert "move the `state` directory" in (refusal.value.operator_hint or "")
    with closing(sqlite3.connect(database_path)) as connection:
        assert contents(connection) == contents_before and read_schema_version(connection) == schema_version


def test_a_refusal_of_another_structure_lists_the_first_differences_only(tmp_path):
    database_path = tmp_path / "paperwatch.sqlite3"
    with closing(sqlite3.connect(database_path)) as connection:
        connection.execute("CREATE TABLE papers (paper_id TEXT PRIMARY KEY)")
        connection.execute(f"PRAGMA application_id = {APPLICATION_ID}")
        connection.execute("PRAGMA user_version = 1")
    with pytest.raises(DatabaseError) as refusal:
        initialize_database(database_path)
    assert len(refusal.value.detail_lines) == MAXIMUM_DIFFERENCES_SHOWN + 1
    assert refusal.value.detail_lines[-1].endswith(" more")


NOTES_SCHEMA = """
CREATE TABLE papers (paper_id TEXT NOT NULL PRIMARY KEY);
CREATE TABLE notes (
    note_id  INTEGER PRIMARY KEY,
    paper_id TEXT REFERENCES papers(paper_id),
    kind     TEXT NOT NULL DEFAULT 'own' CHECK (kind IN ('own', 'other')),  -- a comment's text doesn't count
    UNIQUE (paper_id, kind)
);
CREATE INDEX notes_by_kind ON notes(kind) WHERE kind != 'own';
"""


def structure_of(schema: str) -> DatabaseStructure:
    with closing(sqlite3.connect(":memory:")) as connection:
        connection.executescript(schema)
        return read_structure(connection)


@pytest.mark.parametrize(
    ("statement", "without_the_change", "difference"),
    [
        ("CREATE INDEX notes_by_kind ON notes(kind) WHERE kind != 'own';", "", "index notes_by_kind is missing"),
        ("note_id  INTEGER PRIMARY KEY,", "", "column note_id is missing"),
        ("paper_id TEXT REF", "paper_id BLOB REF", "column paper_id is BLOB REFERENCES papers(paper_id), not TEXT REF"),
        (" REFERENCES papers(paper_id)", "", "column paper_id is TEXT, not TEXT REFERENCES papers(paper_id)"),
        ("NOT NULL DEFAULT", "DEFAULT", "column kind is TEXT DEFAULT 'own', not TEXT NOT NULL DEFAULT 'own'"),
        ("DEFAULT 'own'", "DEFAULT 'other'", "column kind is TEXT NOT NULL DEFAULT 'other', not TEXT NOT NULL DEFAULT"),
        ("'own', 'other'", "'own'", "CHECK (kind IN ('own', 'other')) is missing"),
        (",  -- a comment's text doesn't count\n    UNIQUE (paper_id, kind)", "", "UNIQUE (paper_id, kind) is missing"),
        (" WHERE kind != 'own'", "", "index notes_by_kind is CREATE INDEX notes_by_kind ON notes (kind), not CREATE"),
        ("papers(paper_id),", "papers(paper_id), extra TEXT NOT NULL,", "column extra is extra"),
    ],
)
def test_a_change_that_the_migrated_database_lacks_is_named(statement, without_the_change, difference):
    assert statement in NOTES_SCHEMA
    migrated = structure_of(NOTES_SCHEMA.replace(statement, without_the_change))
    differences = describe_structure_differences(migrated, structure_of(NOTES_SCHEMA))
    assert differences and differences[0].startswith(f"notes: {difference}")


def test_a_missing_table_and_another_order_of_the_columns_are_named():
    new = structure_of(NOTES_SCHEMA + "CREATE TABLE ratings (paper_id TEXT, rating INTEGER);")
    migrated = structure_of(NOTES_SCHEMA + "CREATE TABLE ratings (rating INTEGER, paper_id TEXT);")
    assert describe_structure_differences(structure_of(NOTES_SCHEMA), new) == ["table ratings is missing"]
    assert describe_structure_differences(migrated, new) == [
        "ratings: the columns stand in the order rating, paper_id, not paper_id, rating"
    ]


def test_the_same_structure_made_by_other_statements_has_no_differences():
    migrated = structure_of("""
        CREATE TABLE papers (paper_id TEXT NOT NULL PRIMARY KEY);
        CREATE TABLE new_notes (note_id INTEGER PRIMARY KEY, paper_id TEXT REFERENCES papers (paper_id),
                                kind TEXT NOT NULL DEFAULT 'own' CHECK(kind IN ('own','other')), UNIQUE(paper_id,kind));
        ALTER TABLE new_notes RENAME TO notes;
        ALTER TABLE notes ADD COLUMN rating INTEGER;
        CREATE INDEX notes_by_kind ON notes (kind)
            WHERE kind != 'own';
        """)
    new = structure_of(NOTES_SCHEMA.replace("doesn't count\n", "doesn't count\n    rating INTEGER,  -- added last\n"))
    assert describe_structure_differences(migrated, new) == []


def test_only_an_addition_that_can_make_a_statement_fail_is_a_difference():
    expected = structure_of(NOTES_SCHEMA)
    harmless = "CREATE INDEX notes_by_paper ON notes(paper_id); CREATE TABLE scratch (value TEXT NOT NULL);"
    assert describe_structure_differences(structure_of(NOTES_SCHEMA + harmless), expected) == []
    blocks_an_insert = "CREATE UNIQUE INDEX one_note_per_paper ON notes(paper_id);"
    assert describe_structure_differences(structure_of(NOTES_SCHEMA + blocks_an_insert), expected) == [
        "notes: index one_note_per_paper is extra"
    ]
    blocks_a_delete = "CREATE TABLE marks (paper_id TEXT REFERENCES papers(paper_id));"
    assert describe_structure_differences(structure_of(NOTES_SCHEMA + blocks_a_delete), expected) == [
        "table marks is extra, and refers to another table"
    ]
