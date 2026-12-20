"""Gap searches the research role asked for (`research_branches`): recording a request, counting today's requests,
listing the requested ones, and settling them after they ran.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass

from paperwatch.core.clock import utc_now_timestamp


def count_research_branches_requested_since(connection: sqlite3.Connection, since_timestamp: str) -> int:
    """How many gap searches were requested at or after the timestamp."""
    return int(
        connection.execute(
            "SELECT COUNT(*) FROM research_branches WHERE requested_at >= ?", (since_timestamp,)
        ).fetchone()[0]
    )


def load_requested_research_branch_keys(connection: sqlite3.Connection) -> set[str]:
    """The keys of every gap search ever requested, whatever its status."""
    return {row["branch_key"] for row in connection.execute("SELECT branch_key FROM research_branches")}


@dataclass(frozen=True)
class ResearchBranchRequest:
    branch_key: str
    topic_id: str
    query_id: str
    window_first_date: str  # ISO date
    window_last_date: str  # ISO date
    result_order: str
    parent_review_id: str
    gap_statement: str
    branch_status: str


def record_research_branch_request(connection: sqlite3.Connection, request: ResearchBranchRequest) -> bool:
    """Store the request unless its key exists (INSERT OR IGNORE). Returns True if a row was added. Call inside a
    write transaction."""
    insert_cursor = connection.execute(
        """INSERT OR IGNORE INTO research_branches (branch_key, topic_id, query_id, window_first_date,
               window_last_date, result_order, parent_review_id, gap_statement, branch_status, requested_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            request.branch_key,
            request.topic_id,
            request.query_id,
            request.window_first_date,
            request.window_last_date,
            request.result_order,
            request.parent_review_id,
            request.gap_statement,
            request.branch_status,
            utc_now_timestamp(),
        ),
    )
    return insert_cursor.rowcount == 1


@dataclass(frozen=True)
class StoredResearchBranch:
    branch_key: str
    topic_id: str
    query_id: str
    window_first_date: str  # ISO date
    window_last_date: str  # ISO date
    result_order: str


def list_research_branches_with_status(
    connection: sqlite3.Connection, branch_status: str
) -> list[StoredResearchBranch]:
    """The gap searches in the given status, earliest request first."""
    rows = connection.execute(
        "SELECT * FROM research_branches WHERE branch_status = ? ORDER BY requested_at, branch_key", (branch_status,)
    ).fetchall()
    return [
        StoredResearchBranch(
            branch_key=row["branch_key"],
            topic_id=row["topic_id"],
            query_id=row["query_id"],
            window_first_date=row["window_first_date"],
            window_last_date=row["window_last_date"],
            result_order=row["result_order"],
        )
        for row in rows
    ]


def settle_research_branch(
    connection: sqlite3.Connection,
    branch_key: str,
    branch_status: str,
    *,
    stop_reason: str | None,
    returned_record_count: int,
    new_paper_count: int,
    returned_paper_ids: list[str],
) -> None:
    """Record how the gap search ended. `stop_reason` is stored as given (empty becomes NULL). Call inside a write
    transaction."""
    connection.execute(
        """UPDATE research_branches SET branch_status = ?, stop_reason = ?, returned_record_count = ?,
               new_paper_count = ?, returned_paper_ids_json = ?, completed_at = ? WHERE branch_key = ?""",
        (
            branch_status,
            stop_reason,
            returned_record_count,
            new_paper_count,
            json.dumps(returned_paper_ids),
            utc_now_timestamp(),
            branch_key,
        ),
    )
