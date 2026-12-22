"""SQLite connection settings, creating and recognising the database, and the write-transaction helper.

Rules used throughout the code base:
  * Connections run in autocommit mode; multi-statement writes use `write_transaction()` (BEGIN IMMEDIATE).
  * Never make a network or model call while a write transaction is open.
  * Columns used for joins, ordering, uniqueness, and recovery are real indexed columns; variable review content is
    validated JSON in a TEXT column.

The schema lives in `paperwatch.storage.schema`. `PRAGMA application_id` marks a paperwatch database and
`PRAGMA user_version` holds its schema version. A file that holds tables but is not a paperwatch database of a
supported version is refused and never modified. `initialize_database` also refuses a file whose tables are not those
of the version it names; the other commands trust the version.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from paperwatch.core.clock import utc_now
from paperwatch.core.errors import DatabaseError, UnrecognizedDatabaseFile
from paperwatch.core.plurals import count_noun
from paperwatch.storage.database_failures import database_failure
from paperwatch.storage.database_snapshot import back_up_before_migration, open_database_read_only
from paperwatch.storage.schema import APPLICATION_ID, SCHEMA_STATEMENTS, SCHEMA_VERSION
from paperwatch.storage.schema.migrations import apply_schema_migrations
from paperwatch.storage.schema.structure import (
    describe_structure_differences,
    read_structure,
    structure_of_version,
)

BUSY_TIMEOUT_MILLISECONDS = 10_000
MAXIMUM_DIFFERENCES_SHOWN = 10


class DatabaseFileState(StrEnum):
    """What a database file holds, as far as opening it is concerned."""

    EMPTY = "empty"  # missing, zero bytes, or a SQLite file without tables: gets the schema
    CURRENT = "current"  # a paperwatch database of this code's schema version
    OLDER = "older"  # a paperwatch database that `paperwatch init` can migrate
    NEWER = "newer"  # a paperwatch database written by a newer paperwatch
    UNRECOGNIZED = "unrecognized"  # holds tables of another layout or program, or is not SQLite at all


@dataclass(frozen=True)
class DatabaseFileInspection:
    """`application_id` is None when the file could not be read as a SQLite database."""

    state: DatabaseFileState
    schema_version: int
    application_id: int | None = None


def unrecognized_database_error(database_path: Path, inspection: DatabaseFileInspection) -> UnrecognizedDatabaseFile:
    return UnrecognizedDatabaseFile(
        database_path,
        found_schema_version=inspection.schema_version,
        found_application_id=inspection.application_id,
        expected_schema_version=SCHEMA_VERSION,
        expected_application_id=APPLICATION_ID,
    )


@dataclass(frozen=True)
class DatabaseInitialization:
    """What `initialize_database` did: `version_before` is 0 when it created the schema. `backup_path` is the copy it
    made before a migration."""

    version_before: int
    version_after: int
    backup_path: Path | None = None

    @property
    def created_schema(self) -> bool:
        return self.version_before == 0


def connect_database(database_path: Path) -> sqlite3.Connection:
    """Open a connection with WAL mode, foreign keys, and a busy timeout. Does not create or migrate tables."""
    try:
        connection = sqlite3.connect(
            database_path, timeout=BUSY_TIMEOUT_MILLISECONDS / 1000, isolation_level=None
        )  # autocommit; explicit BEGIN where needed
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MILLISECONDS}")
        connection.execute("PRAGMA synchronous = NORMAL")
        return connection
    except sqlite3.Error as sqlite_error:
        raise database_failure(database_path, "open", sqlite_error) from sqlite_error


def database_file_of(connection: sqlite3.Connection) -> Path:
    """The file `connection` has open, so another thread can open its own connection to it (a SQLite connection is
    never shared between threads). Call it in the thread that owns `connection`."""
    database_file = connection.execute("PRAGMA database_list").fetchone()[2]
    if not database_file:
        raise DatabaseError("an in-memory database cannot be opened from another thread")
    return Path(database_file)


def read_schema_version(connection: sqlite3.Connection) -> int:
    return int(connection.execute("PRAGMA user_version").fetchone()[0])


def read_journal_mode(connection: sqlite3.Connection) -> str:
    """The journal mode the connection runs in, in lower case (`wal` for a normal paperwatch database)."""
    return str(connection.execute("PRAGMA journal_mode").fetchone()[0])


def read_application_id(connection: sqlite3.Connection) -> int:
    return int(connection.execute("PRAGMA application_id").fetchone()[0])


def inspect_database_file(database_path: Path) -> DatabaseFileInspection:
    """Say what the file holds, through a read-only connection: never changes the file, not even its journal mode."""
    if not database_path.exists() or database_path.stat().st_size == 0:
        return DatabaseFileInspection(DatabaseFileState.EMPTY, 0)
    try:
        connection = sqlite3.connect(
            f"{database_path.resolve().as_uri()}?mode=ro", uri=True, timeout=BUSY_TIMEOUT_MILLISECONDS / 1000
        )
    except sqlite3.Error as sqlite_error:
        raise database_failure(database_path, "open", sqlite_error) from sqlite_error
    try:
        application_id = read_application_id(connection)
        schema_version = read_schema_version(connection)
        table_count = int(connection.execute("SELECT count(*) FROM sqlite_master").fetchone()[0])
    except sqlite3.DatabaseError as sqlite_error:
        if "not a database" in str(sqlite_error).lower():  # SQLITE_NOTADB: the file is not SQLite at all
            return DatabaseFileInspection(DatabaseFileState.UNRECOGNIZED, 0)
        raise database_failure(database_path, "read", sqlite_error) from sqlite_error
    finally:
        connection.close()
    if application_id == 0 and schema_version == 0 and table_count == 0:
        return DatabaseFileInspection(DatabaseFileState.EMPTY, 0)
    if application_id != APPLICATION_ID or schema_version < 1:
        return DatabaseFileInspection(DatabaseFileState.UNRECOGNIZED, schema_version, application_id)
    if schema_version > SCHEMA_VERSION:
        return DatabaseFileInspection(DatabaseFileState.NEWER, schema_version)
    if schema_version < SCHEMA_VERSION:
        return DatabaseFileInspection(DatabaseFileState.OLDER, schema_version)
    return DatabaseFileInspection(DatabaseFileState.CURRENT, schema_version)


def _refuse_newer_database(database_path: Path, schema_version: int) -> DatabaseError:
    return DatabaseError(
        f"database {database_path} has schema version {schema_version}, newer than this code supports "
        f"({SCHEMA_VERSION})",
        operator_hint="upgrade paperwatch to the version that wrote this database",
    )


def _refuse_other_structure(database_path: Path, schema_version: int) -> None:
    """Raise `DatabaseError` when the tables, columns, keys or indexes of the file are not those of the version it
    names: a command would fail later, in the middle of its work. Never changes the file."""
    try:
        with closing(open_database_read_only(database_path)) as connection:
            found = read_structure(connection)
    except sqlite3.Error as sqlite_error:
        raise database_failure(database_path, "read", sqlite_error) from sqlite_error
    differences = describe_structure_differences(found, structure_of_version(schema_version))
    if not differences:
        return
    refusal = DatabaseError(
        f"database {database_path} says that it has schema version {schema_version}, but it differs from that "
        f"version in {count_noun(len(differences), 'point')}:",
        operator_hint="a development state of paperwatch made this database, or somebody changed its tables; "
        "paperwatch cannot use or migrate it. Restore a backup, or move the `state` directory out of the paperwatch "
        "home (keep it if you need its data) and run `paperwatch init` to create a new database",
    )
    refusal.detail_lines = tuple(differences[:MAXIMUM_DIFFERENCES_SHOWN])
    if len(differences) > MAXIMUM_DIFFERENCES_SHOWN:
        refusal.detail_lines += (f"and {len(differences) - MAXIMUM_DIFFERENCES_SHOWN} more",)
    raise refusal


def _create_schema(connection: sqlite3.Connection) -> bool:
    """Create every table in one transaction, unless another process created tables first. Returns whether it did."""
    with write_transaction(connection):
        if connection.execute("SELECT count(*) FROM sqlite_master").fetchone()[0]:
            return False
        for statement in SCHEMA_STATEMENTS:
            connection.execute(statement)
        connection.execute(f"PRAGMA application_id = {APPLICATION_ID}")
        connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    return True


def initialize_database(database_path: Path) -> DatabaseInitialization:
    """Create the schema in an empty file, or migrate an older paperwatch database to the current version after a copy
    of it was written (`storage.database_snapshot.back_up_before_migration`).

    Refuses, without modifying the file, a database from a newer paperwatch, any file that holds tables but is not a
    paperwatch database (`UnrecognizedDatabaseFile`), and a database whose structure is not that of its version."""
    inspection = inspect_database_file(database_path)
    if inspection.state is DatabaseFileState.UNRECOGNIZED:
        raise unrecognized_database_error(database_path, inspection)
    if inspection.state is DatabaseFileState.NEWER:
        raise _refuse_newer_database(database_path, inspection.schema_version)
    if inspection.state is not DatabaseFileState.EMPTY:
        _refuse_other_structure(database_path, inspection.schema_version)
    if inspection.state is DatabaseFileState.CURRENT:
        return DatabaseInitialization(inspection.schema_version, inspection.schema_version)
    if inspection.state is DatabaseFileState.OLDER:
        return _back_up_and_migrate(database_path, inspection.schema_version)
    connection = connect_database(database_path)
    try:
        if _create_schema(connection):
            return DatabaseInitialization(0, SCHEMA_VERSION)
    finally:
        connection.close()
    return initialize_database(database_path)  # another process initialized it meanwhile


def _back_up_and_migrate(database_path: Path, schema_version: int) -> DatabaseInitialization:
    backup_path = back_up_before_migration(database_path, schema_version, moment=utc_now())
    connection = connect_database(database_path)
    try:
        version_after = apply_schema_migrations(connection, schema_version)
    except DatabaseError as failure:
        unchanged = f"the failed migration changed nothing, and a copy of the database from before is {backup_path}"
        failure.operator_hint = f"{failure.operator_hint}; {unchanged}" if failure.operator_hint else unchanged
        raise
    finally:
        connection.close()
    return DatabaseInitialization(schema_version, version_after, backup_path)


def open_initialized_database(database_path: Path) -> sqlite3.Connection:
    """Open the database for normal commands; refuse if `init` has not created or migrated it."""
    if not database_path.is_file():
        raise DatabaseError(f"database {database_path} does not exist", operator_hint="run `paperwatch init`")
    inspection = inspect_database_file(database_path)
    if inspection.state is DatabaseFileState.UNRECOGNIZED:
        raise unrecognized_database_error(database_path, inspection)
    if inspection.state is DatabaseFileState.NEWER:
        raise _refuse_newer_database(database_path, inspection.schema_version)
    if inspection.state is DatabaseFileState.EMPTY:
        raise DatabaseError(f"database {database_path} has no tables yet", operator_hint="run `paperwatch init`")
    if inspection.state is DatabaseFileState.OLDER:
        raise DatabaseError(
            f"database schema version is {inspection.schema_version}, this code expects {SCHEMA_VERSION}",
            operator_hint="run `paperwatch init` to migrate",
        )
    return connect_database(database_path)


@contextmanager
def write_transaction(connection: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """BEGIN IMMEDIATE ... COMMIT, rolling back on any exception and raising that exception. Keep the body short and
    free of network calls."""
    connection.execute("BEGIN IMMEDIATE")
    try:
        yield connection
        connection.execute("COMMIT")
    except BaseException:
        if connection.in_transaction:  # after some errors, such as a full disk, SQLite has rolled back by itself
            connection.execute("ROLLBACK")
        raise


@contextmanager
def write_transaction_unless_open(connection: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """`write_transaction`, or nothing when the caller already holds a transaction: then the caller's transaction
    makes the change part of a larger one, and commits or rolls it back."""
    if connection.in_transaction:
        yield connection
        return
    with write_transaction(connection):
        yield connection
