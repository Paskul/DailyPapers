"""Read models for the dashboard's models view: calls, tokens, cost, hosted spend reservations and outcomes per
model and role by UTC day, and duration percentiles. Every query is a range over `model_calls_by_start` and groups in SQLite, so the result
size depends on days x models x roles, never on the number of calls."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelUsageDay:
    day: str  # UTC date, YYYY-MM-DD
    model_name: str
    role_name: str
    calls: int
    hosted_calls: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    cost_usd: float
    fallback_calls: int
    duration_seconds: float
    # Counted in the hosted spend at their worst case, beside cost_usd (models/spend_limits.py), by stored state.
    reserved_running_usd: float = 0.0
    reserved_unknown_usd: float = 0.0


@dataclass(frozen=True)
class ModelOutcomeCount:
    model_name: str
    role_name: str
    outcome: str  # ok | unavailable | invalid_output | truncated | refused | ...
    calls: int


@dataclass(frozen=True)
class ModelDurationPercentiles:
    """Nearest-rank percentiles of the duration of successful calls."""

    model_name: str
    role_name: str
    successful_calls: int
    p50_seconds: float | None
    p90_seconds: float | None
    p99_seconds: float | None
    max_seconds: float | None


def load_model_usage_by_day(connection: sqlite3.Connection, since_timestamp: str) -> list[ModelUsageDay]:
    """Per day, model and role: the logged calls, and the hosted spend reservations (a group may have only those,
    e.g. a call stopped while its request was out)."""
    reserved_by_group: dict[tuple[str, str, str], tuple[float, float]] = {
        (row["day"], row["model_name"], row["role_name"]): (float(row["running"]), float(row["unknown"]))
        for row in connection.execute(
            """SELECT substr(reserved_at, 1, 10) AS day, model_name, role_name,
                      TOTAL(CASE WHEN state = 'running' THEN reserved_usd END) AS running,
                      TOTAL(CASE WHEN state = 'unknown' THEN reserved_usd END) AS unknown
               FROM hosted_call_reservations WHERE reserved_at >= ?
               GROUP BY day, model_name, role_name""",
            (since_timestamp,),
        )
    }
    usage_days = []
    for row in connection.execute(
        """SELECT substr(started_at, 1, 10) AS day, model_name, role_name, COUNT(*) AS calls,
                  SUM(hosted) AS hosted_calls, TOTAL(input_tokens) AS input_tokens,
                  TOTAL(output_tokens) AS output_tokens, TOTAL(cache_read_tokens) AS cache_read_tokens,
                  TOTAL(cache_write_tokens) AS cache_write_tokens, TOTAL(cost_usd) AS cost_usd,
                  SUM(fallback_used) AS fallback_calls, TOTAL(duration_seconds) AS duration_seconds
           FROM model_calls WHERE started_at >= ?
           GROUP BY day, model_name, role_name ORDER BY day, model_name, role_name""",
        (since_timestamp,),
    ):
        running_usd, unknown_usd = reserved_by_group.pop((row["day"], row["model_name"], row["role_name"]), (0.0, 0.0))
        usage_days.append(
            ModelUsageDay(
                day=row["day"],
                model_name=row["model_name"],
                role_name=row["role_name"],
                calls=int(row["calls"]),
                hosted_calls=int(row["hosted_calls"]),
                input_tokens=int(row["input_tokens"]),
                output_tokens=int(row["output_tokens"]),
                cache_read_tokens=int(row["cache_read_tokens"]),
                cache_write_tokens=int(row["cache_write_tokens"]),
                cost_usd=float(row["cost_usd"]),
                fallback_calls=int(row["fallback_calls"]),
                duration_seconds=float(row["duration_seconds"]),
                reserved_running_usd=running_usd,
                reserved_unknown_usd=unknown_usd,
            )
        )
    usage_days.extend(
        ModelUsageDay(day, model_name, role_name, 0, 0, 0, 0, 0, 0, 0.0, 0, 0.0, running_usd, unknown_usd)
        for (day, model_name, role_name), (running_usd, unknown_usd) in reserved_by_group.items()
    )
    return sorted(usage_days, key=lambda usage_day: (usage_day.day, usage_day.model_name, usage_day.role_name))


def count_model_outcomes(connection: sqlite3.Connection, since_timestamp: str) -> list[ModelOutcomeCount]:
    return [
        ModelOutcomeCount(row["model_name"], row["role_name"], row["outcome"], int(row["calls"]))
        for row in connection.execute(
            """SELECT model_name, role_name, outcome, COUNT(*) AS calls FROM model_calls WHERE started_at >= ?
               GROUP BY model_name, role_name, outcome ORDER BY model_name, role_name, outcome""",
            (since_timestamp,),
        )
    ]


def load_model_duration_percentiles(
    connection: sqlite3.Connection, since_timestamp: str
) -> list[ModelDurationPercentiles]:
    return [
        ModelDurationPercentiles(
            model_name=row["model_name"],
            role_name=row["role_name"],
            successful_calls=int(row["successful_calls"]),
            p50_seconds=row["p50_seconds"],
            p90_seconds=row["p90_seconds"],
            p99_seconds=row["p99_seconds"],
            max_seconds=row["max_seconds"],
        )
        for row in connection.execute(
            """WITH ranked AS (
                   SELECT model_name, role_name, duration_seconds,
                          ROW_NUMBER() OVER (PARTITION BY model_name, role_name ORDER BY duration_seconds) AS position,
                          COUNT(*) OVER (PARTITION BY model_name, role_name) AS call_count
                   FROM model_calls WHERE started_at >= ? AND outcome = 'ok')
               SELECT model_name, role_name, MAX(call_count) AS successful_calls,
                      MAX(CASE WHEN position = (call_count * 50 + 99) / 100 THEN duration_seconds END) AS p50_seconds,
                      MAX(CASE WHEN position = (call_count * 90 + 99) / 100 THEN duration_seconds END) AS p90_seconds,
                      MAX(CASE WHEN position = (call_count * 99 + 99) / 100 THEN duration_seconds END) AS p99_seconds,
                      MAX(duration_seconds) AS max_seconds
               FROM ranked GROUP BY model_name, role_name ORDER BY model_name, role_name""",
            (since_timestamp,),
        )
    ]
