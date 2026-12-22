"""The structure of a database as data: its tables with their columns, keys and checks, and its indexes.

`paperwatch init` compares a database file with the structure that its schema version should have, before it uses or
migrates the file. The migration test compares a migrated version-1 database with a new one in the same way.

A structure is not the SQL text: a column added with `ALTER TABLE` or a table that was rebuilt gives another text for
the same structure. Only what no PRAGMA shows in full (CHECK constraints and index definitions) is taken from the text,
without its comments and layout.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from importlib import resources

from paperwatch.storage.schema import SCHEMA_STATEMENTS, SCHEMA_VERSION, migrations

# Table name -> part of the table -> its definition. A part is "column <name>", "index <name>", or a whole UNIQUE or
# CHECK constraint (which needs no further definition). The columns stand in their order in the table.
DatabaseStructure = dict[str, dict[str, str]]

_SQL_TOKEN = re.compile(r"""--[^\n]*|/\*.*?\*/|'(?:[^']|'')*'|"(?:[^"]|"")*"|\w+|[<>=!]+|[^\w\s]""", re.DOTALL)


def read_version_1_schema() -> str:
    """The SQL script that creates schema version 1, frozen when version 2 came."""
    return resources.files("paperwatch.storage.schema").joinpath("version_1.sql").read_text("utf-8")


def structure_of_version(schema_version: int) -> DatabaseStructure:
    """What a database of `schema_version` should hold: for the current version what the area modules say, for an
    earlier one version 1 with the migrations that lead to it."""
    if schema_version == SCHEMA_VERSION:
        statements = SCHEMA_STATEMENTS
    else:
        applied_migrations = migrations.SCHEMA_MIGRATIONS[: schema_version - 1]
        statements = (read_version_1_schema(), *(text for step in applied_migrations for text in step.statements))
    with closing(sqlite3.connect(":memory:")) as connection:
        for statement in statements:
            connection.executescript(statement)
        return read_structure(connection)


def read_structure(connection: sqlite3.Connection) -> DatabaseStructure:
    """The structure of the open database, without SQLite's own tables."""
    structure = {
        table_name: dict(_parts_of_table(connection, table_name, create_statement))
        for table_name, create_statement in connection.execute(
            "SELECT name, sql FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
    }
    for table_name, index_name, create_statement in connection.execute(
        "SELECT tbl_name, name, sql FROM sqlite_master WHERE type = 'index' AND sql IS NOT NULL ORDER BY name"
    ):
        structure[table_name][f"index {index_name}"] = _in_one_line(_tokens_of(create_statement))
    return structure


def describe_structure_differences(found: DatabaseStructure, expected: DatabaseStructure) -> list[str]:
    """What is missing in `found`, different, or extra, one line each; empty when paperwatch can work with it.

    An extra index that is not unique and an extra table that refers to no other table are not reported: somebody
    added them, and they cannot make a statement of paperwatch fail."""
    lines = []
    for table_name, expected_parts in expected.items():
        if table_name not in found:
            lines.append(f"table {table_name} is missing")
            continue
        lines += [f"{table_name}: {line}" for line in _differences_of_table(found[table_name], expected_parts)]
    for table_name in sorted(found.keys() - expected.keys()):
        if any(" REFERENCES " in definition for definition in found[table_name].values()):
            lines.append(f"table {table_name} is extra, and refers to another table")
    return lines


def _differences_of_table(found: dict[str, str], expected: dict[str, str]) -> Iterator[str]:
    for part, definition in expected.items():
        if part not in found:
            yield f"{part} is missing"
        elif found[part] != definition:
            yield f"{part} is {found[part]}, not {definition}"
    for part, definition in found.items():
        if part not in expected and not definition.startswith("CREATE INDEX "):
            yield f"{part} is extra"
    found_order, expected_order = (
        [part.removeprefix("column ") for part in one if part.startswith("column ") and part in other]
        for one, other in ((found, expected), (expected, found))
    )
    if found_order != expected_order:
        yield f"the columns stand in the order {', '.join(found_order)}, not {', '.join(expected_order)}"


def _parts_of_table(
    connection: sqlite3.Connection, table_name: str, create_statement: str
) -> Iterator[tuple[str, str]]:
    references = {
        column: f"REFERENCES {parent_table}({parent_column})"
        + (f" ON UPDATE {on_update}" if on_update != "NO ACTION" else "")
        + (f" ON DELETE {on_delete}" if on_delete != "NO ACTION" else "")
        for column, parent_table, parent_column, on_update, on_delete in connection.execute(
            'SELECT "from", "table", "to", on_update, on_delete FROM pragma_foreign_key_list(?)', (table_name,)
        )
    }
    for column, declared_type, not_null, default, key_position in connection.execute(
        'SELECT name, type, "notnull", dflt_value, pk FROM pragma_table_info(?) ORDER BY cid', (table_name,)
    ).fetchall():
        definition = [declared_type]
        if not_null:
            definition.append("NOT NULL")
        if default is not None:
            definition.append(f"DEFAULT {default}")
        if key_position:
            definition.append(f"PRIMARY KEY (column {key_position} of it)")
        if column in references:
            definition.append(references[column])
        yield f"column {column}", " ".join(definition)
    for (unique_index_name,) in connection.execute(
        "SELECT name FROM pragma_index_list(?) WHERE origin = 'u'", (table_name,)
    ).fetchall():
        columns = connection.execute("SELECT name FROM pragma_index_info(?) ORDER BY seqno", (unique_index_name,))
        yield f"UNIQUE ({', '.join(name for (name,) in columns)})", ""
    for constraint in _check_constraints_of(create_statement):
        yield constraint, ""


def _check_constraints_of(create_statement: str) -> Iterator[str]:
    tokens = _tokens_of(create_statement)
    for start, token in enumerate(tokens):
        if token.upper() != "CHECK":
            continue
        depth = 0
        for end, sign in enumerate(tokens[start + 1 :], start + 2):
            depth += (sign == "(") - (sign == ")")
            if depth == 0:
                yield _in_one_line(tokens[start:end])
                break


def _tokens_of(statement: str) -> list[str]:
    """The words, literals and signs of an SQL statement, without comments. A quoted name reads like the bare one:
    SQLite quotes the name of a table that was renamed."""
    return [token.strip('"') for token in _SQL_TOKEN.findall(statement) if not token.startswith(("--", "/*"))]


def _in_one_line(tokens: list[str]) -> str:
    return " ".join(tokens).replace("( ", "(").replace(" )", ")").replace(" ,", ",")
