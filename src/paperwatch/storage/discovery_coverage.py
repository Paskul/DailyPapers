"""Discovery coverage (read-only): per topic and per route or phrase, when it last ran, how many records it returned,
how many were new, how much of its historical plan is done, and why it stopped or stayed idle.

`paperwatch status` prints it, and the dashboard can show the same rows. Routes shared by every topic (the arXiv
category feeds) have no topic. Topic keys and phrases are untrusted text: callers escape them where they show them.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field

from paperwatch.core.plurals import choose_by_count

HISTORY_PLAN_CHECKPOINT_PREFIX = "history-plan:"
HISTORY_ROUTE_FAMILY = "history"


@dataclass(frozen=True)
class HistoricalPlanProgress:
    candidates_admitted: int
    candidate_budget: int | None
    coverage_status: str
    stop_reason: str | None

    def describe(self) -> str:
        done = (
            f"{self.candidates_admitted} of {self.candidate_budget}"
            if self.candidate_budget
            else f"{self.candidates_admitted}"
        )
        return f"plan {done} {choose_by_count(self.candidate_budget or self.candidates_admitted, 'candidate', 'candidates')}, {self.coverage_status}"


@dataclass(frozen=True)
class RouteCoverage:
    coverage_key: str
    route_family: str
    topic_id: str | None
    query_id: str | None
    public_value: str | None  # the approved phrase or category of a phrase route, if known
    last_run_at: str
    records_returned: int
    new_records: int
    outcome: str  # ran | idle | blocked | off
    stop_reason: str | None
    plan_progress: HistoricalPlanProgress | None = None  # for the historical search of a phrase
    left_out_by_reason: dict[str, int] = field(default_factory=dict)  # new records the admission filter left out


def load_discovery_coverage(
    connection: sqlite3.Connection, topic_ids: tuple[str, ...] | None = None
) -> list[RouteCoverage]:
    """Every route's latest run, shared routes first, then by topic, route family and key. `topic_ids` limits the
    topic rows to those topics (shared routes are always included)."""
    plan_progress_by_query = _historical_plan_progress_by_query(connection)
    public_value_by_query = _public_values_by_query(connection)
    rows = connection.execute(
        """SELECT * FROM discovery_route_runs
           ORDER BY topic_id IS NOT NULL, topic_id, route_family, coverage_key"""
    ).fetchall()
    coverage = []
    for row in rows:
        if topic_ids is not None and row["topic_id"] is not None and row["topic_id"] not in topic_ids:
            continue
        query_id = row["query_id"]
        coverage.append(
            RouteCoverage(
                coverage_key=row["coverage_key"],
                route_family=row["route_family"],
                topic_id=row["topic_id"],
                query_id=query_id,
                public_value=public_value_by_query.get(query_id) if query_id else None,
                last_run_at=row["run_started_at"],
                records_returned=row["records_returned"],
                new_records=row["new_records"],
                outcome=row["outcome"],
                stop_reason=row["stop_reason"],
                left_out_by_reason=_left_out_counts(row["left_out_json"]),
                plan_progress=plan_progress_by_query.get(query_id)
                if query_id and row["route_family"] == HISTORY_ROUTE_FAMILY
                else None,
            )
        )
    return coverage


def _historical_plan_progress_by_query(connection: sqlite3.Connection) -> dict[str, HistoricalPlanProgress]:
    progress: dict[str, HistoricalPlanProgress] = {}
    for row in connection.execute(
        """SELECT query_json, candidates_admitted, candidate_budget, coverage_status, stop_reason
           FROM source_checkpoints WHERE search_key LIKE ? || '%' ORDER BY updated_at""",
        (HISTORY_PLAN_CHECKPOINT_PREFIX,),
    ):
        plan_progress = HistoricalPlanProgress(
            row["candidates_admitted"], row["candidate_budget"], row["coverage_status"], row["stop_reason"]
        )
        for query_id in _json_list(row["query_json"], "query_ids"):
            progress[query_id] = plan_progress  # the most recently updated plan of a query wins
    return progress


def _public_values_by_query(connection: sqlite3.Connection) -> dict[str, str]:
    """The approved public value each checkpointed search stored with its query id."""
    values: dict[str, str] = {}
    for row in connection.execute("SELECT query_json FROM source_checkpoints WHERE query_json LIKE '%query_id%'"):
        try:
            parameters = json.loads(row["query_json"])
        except json.JSONDecodeError:
            continue
        if isinstance(parameters, dict) and isinstance(parameters.get("query_id"), str):
            public_value = parameters.get("public_value")
            if isinstance(public_value, str):
                values[parameters["query_id"]] = public_value
    return values


def _left_out_counts(left_out_json: str) -> dict[str, int]:
    try:
        stored = json.loads(left_out_json)
    except json.JSONDecodeError:
        return {}
    return (
        {str(key): value for key, value in stored.items() if isinstance(value, int)} if isinstance(stored, dict) else {}
    )


def _json_list(json_text: str, key: str) -> list[str]:
    try:
        parameters = json.loads(json_text)
    except json.JSONDecodeError:
        return []
    values = parameters.get(key) if isinstance(parameters, dict) else None
    return [value for value in values if isinstance(value, str)] if isinstance(values, list) else []
