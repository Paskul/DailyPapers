"""Statements that run every few seconds or over months of rows find their rows through an index."""

from __future__ import annotations

import sqlite3

import pytest
from conftest import open_test_database

from paperwatch.storage.dashboard_plan_queries import load_model_seconds_of_reviews_completed_since

# Tables that refer to papers, have no index for it, and hold few rows after a year.
TABLES_THAT_STAY_SMALL = {"paper_possible_matches", "paper_promotion_exclusions", "topic_queries"}


@pytest.fixture
def connection(tmp_path):
    connection = open_test_database(tmp_path / "paperwatch.sqlite3")
    yield connection
    connection.close()


def tables_read_from_first_to_last(connection: sqlite3.Connection, statement: str) -> set[str]:
    """The names (or aliases) of the tables that SQLite reads as a whole for the statement."""
    plan = [row["detail"] for row in connection.execute(f"EXPLAIN QUERY PLAN {statement}")]
    return {step.split()[1] for step in plan if step.startswith("SCAN ")}


@pytest.mark.parametrize(
    "statement", ["DELETE FROM papers WHERE paper_id = 'p_1'", "DELETE FROM paper_editions WHERE edition_id = 'e_1'"]
)
def test_deleting_an_expired_candidate_reads_no_table_that_grows_as_a_whole(connection, statement):
    """SQLite looks for rows that refer to a deleted one in every table with such a column. Without an index on that
    column, expiry (storage/candidate_retention.py) read the whole table once for each deleted row."""
    assert tables_read_from_first_to_last(connection, statement) <= TABLES_THAT_STAY_SMALL


def test_the_dashboard_finds_the_model_calls_of_a_reading_through_an_index(connection):
    statements: list[str] = []
    connection.set_trace_callback(statements.append)
    load_model_seconds_of_reviews_completed_since(connection, "2026-11-20T08:00:00Z")
    connection.set_trace_callback(None)
    assert len(statements) == 1 and tables_read_from_first_to_last(connection, statements[0]) == set()
