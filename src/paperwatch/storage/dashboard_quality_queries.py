"""Read models for the dashboard's quality view: ranking benchmark runs over time with their mean metrics.

The dashboard reads databases of other paperwatch versions, so a table may be missing: `existing_table_names` lets
the caller answer with an empty result instead of an error.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class EvaluationRunSummary:
    run_id: str
    run_at: str
    label_source: str  # graded_corpus | held_out_seeds | assessor_ratings | operator_grades
    label_source_detail: str
    embedder_identity: str
    settings_fingerprint: str
    relevance_threshold: float
    topic_count: int


@dataclass(frozen=True)
class EvaluationScore:
    run_id: str
    configuration_name: str  # e.g. 'full', 'only:seed_similarity'
    metric_name: str  # e.g. 'ndcg@10'
    metric_value: float


def existing_table_names(connection: sqlite3.Connection, table_names: Iterable[str]) -> frozenset[str]:
    wanted = sorted(set(table_names))
    placeholders = ",".join("?" * len(wanted))
    return frozenset(
        str(row[0])
        for row in connection.execute(
            f"SELECT name FROM sqlite_master WHERE type = 'table' AND name IN ({placeholders})",  # noqa: S608  # only ? placeholders are interpolated
            wanted,
        )
    )


def load_evaluation_run_page(
    connection: sqlite3.Connection,
    *,
    label_source: str | None,
    before_run_at: str | None,
    before_run_id: str | None,
    limit: int,
) -> list[EvaluationRunSummary]:
    """Runs newest first (index `ranking_evaluation_runs_by_time` when a label source is given), `limit + 1` rows."""
    has_cursor = before_run_at is not None and before_run_id is not None
    return [
        EvaluationRunSummary(
            run_id=row["run_id"],
            run_at=row["run_at"],
            label_source=row["label_source"],
            label_source_detail=row["label_source_detail"],
            embedder_identity=row["embedder_identity"],
            settings_fingerprint=row["settings_fingerprint"],
            relevance_threshold=float(row["relevance_threshold"]),
            topic_count=int(row["topic_count"]),
        )
        for row in connection.execute(
            """SELECT run_id, run_at, label_source, label_source_detail, embedder_identity, settings_fingerprint,
                      relevance_threshold, topic_count
               FROM ranking_evaluation_runs
               WHERE (? IS NULL OR label_source = ?)
                 AND (? = 0 OR run_at < ? OR (run_at = ? AND run_id < ?))
               ORDER BY run_at DESC, run_id DESC LIMIT ?""",
            (label_source, label_source, int(has_cursor), before_run_at, before_run_at, before_run_id, limit + 1),
        )
    ]


def load_evaluation_scores(connection: sqlite3.Connection, run_ids: Iterable[str]) -> list[EvaluationScore]:
    wanted = sorted(set(run_ids))
    if not wanted:
        return []
    placeholders = ",".join("?" * len(wanted))
    return [
        EvaluationScore(row["run_id"], row["configuration_name"], row["metric_name"], float(row["metric_value"]))
        for row in connection.execute(
            f"""SELECT * FROM ranking_evaluation_scores WHERE run_id IN ({placeholders})
                ORDER BY run_id, configuration_name, metric_name""",  # noqa: S608  # only ? placeholders are interpolated
            wanted,
        )
    ]
