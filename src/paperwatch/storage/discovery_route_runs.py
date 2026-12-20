"""The latest run of each discovery route (`discovery_route_runs`), written by the discovery stages.

A row describes ONE collect run: a route that runs several searches in one run (the historical search's windows) adds
them up; a row from an earlier run is replaced. The coverage report (storage/discovery_coverage.py) reads it.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum

from paperwatch.core.clock import utc_now_timestamp
from paperwatch.storage.database import write_transaction

MAXIMUM_STORED_STOP_REASON_CHARACTERS = 300


class RouteRunOutcome(StrEnum):
    RAN = "ran"  # requests were sent (or the route's checkpoint said there was nothing new to ask)
    IDLE = "idle"  # nothing was sent, by design (not due yet, no eligible input, a privacy rule)
    BLOCKED = "blocked"  # nothing more could be sent: an outage, a used-up budget, a refusal
    OFF = "off"  # the route's switch is off


@dataclass(frozen=True)
class RouteRun:
    coverage_key: str
    route_family: str
    run_started_at: str
    outcome: RouteRunOutcome
    topic_id: str | None = None
    query_id: str | None = None
    records_returned: int = 0
    new_records: int = 0
    stop_reason: str | None = None
    # new records the admission filter left out, by reason ("dataset", "language sv"): pipeline/admission_filter.py
    left_out_by_reason: Mapping[str, int] = field(default_factory=dict)


def record_route_run(connection: sqlite3.Connection, route_run: RouteRun) -> None:
    """Store the route's latest run in its own transaction; counts of the same run are added up."""
    with write_transaction(connection):
        record_route_run_in_transaction(connection, route_run)


def record_route_run_in_transaction(connection: sqlite3.Connection, route_run: RouteRun) -> None:
    stop_reason = route_run.stop_reason[:MAXIMUM_STORED_STOP_REASON_CHARACTERS] if route_run.stop_reason else None
    left_out: Counter[str] = Counter(route_run.left_out_by_reason)
    earlier = connection.execute(
        "SELECT run_started_at, left_out_json FROM discovery_route_runs WHERE coverage_key = ?",
        (route_run.coverage_key,),
    ).fetchone()
    if earlier is not None and earlier["run_started_at"] == route_run.run_started_at:
        left_out.update(_left_out_from_json(earlier["left_out_json"]))
    connection.execute(
        """INSERT INTO discovery_route_runs (coverage_key, route_family, topic_id, query_id, run_started_at,
               records_returned, new_records, outcome, stop_reason, left_out_json, updated_at)
           VALUES (:coverage_key, :route_family, :topic_id, :query_id, :run_started_at, :records_returned,
               :new_records, :outcome, :stop_reason, :left_out_json, :updated_at)
           ON CONFLICT (coverage_key) DO UPDATE SET
               route_family = excluded.route_family, topic_id = excluded.topic_id, query_id = excluded.query_id,
               records_returned = CASE WHEN discovery_route_runs.run_started_at = excluded.run_started_at
                   THEN discovery_route_runs.records_returned + excluded.records_returned
                   ELSE excluded.records_returned END,
               new_records = CASE WHEN discovery_route_runs.run_started_at = excluded.run_started_at
                   THEN discovery_route_runs.new_records + excluded.new_records
                   ELSE excluded.new_records END,
               run_started_at = excluded.run_started_at, outcome = excluded.outcome,
               stop_reason = excluded.stop_reason, left_out_json = excluded.left_out_json,
               updated_at = excluded.updated_at""",
        {
            "coverage_key": route_run.coverage_key,
            "route_family": route_run.route_family,
            "topic_id": route_run.topic_id,
            "query_id": route_run.query_id,
            "run_started_at": route_run.run_started_at,
            "records_returned": route_run.records_returned,
            "new_records": route_run.new_records,
            "outcome": str(route_run.outcome),
            "stop_reason": stop_reason,
            "left_out_json": json.dumps(dict(sorted(left_out.items())), separators=(",", ":")),
            "updated_at": utc_now_timestamp(),
        },
    )


def load_route_run(connection: sqlite3.Connection, coverage_key: str) -> RouteRun | None:
    row = connection.execute("SELECT * FROM discovery_route_runs WHERE coverage_key = ?", (coverage_key,)).fetchone()
    if row is None:
        return None
    return RouteRun(
        coverage_key=row["coverage_key"],
        route_family=row["route_family"],
        run_started_at=row["run_started_at"],
        outcome=RouteRunOutcome(row["outcome"]),
        topic_id=row["topic_id"],
        query_id=row["query_id"],
        records_returned=row["records_returned"],
        new_records=row["new_records"],
        stop_reason=row["stop_reason"],
        left_out_by_reason=_left_out_from_json(row["left_out_json"]),
    )


def _left_out_from_json(left_out_json: str) -> dict[str, int]:
    try:
        stored = json.loads(left_out_json)
    except json.JSONDecodeError:
        return {}
    if not isinstance(stored, dict):
        return {}
    return {str(reason): count for reason, count in stored.items() if isinstance(count, int)}
