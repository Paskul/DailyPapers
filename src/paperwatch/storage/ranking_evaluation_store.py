"""Stored runs of the ranking benchmark (tables `ranking_evaluation_runs` and `ranking_evaluation_scores`).

A run is appended once and never changed. The full result of a run is kept as JSON (its structure belongs to
`paperwatch.pipeline.evaluation.ranking_benchmark`); the mean metrics of each configuration are also kept one per row,
so a chart of quality over time needs no JSON parsing. Call the write helper inside a write transaction.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass


@dataclass(frozen=True)
class StoredRankingRun:
    run_id: str
    run_at: str
    label_source: str
    label_source_detail: str
    embedder_identity: str
    settings_fingerprint: str
    cutoffs_json: str
    relevance_threshold: float
    topic_count: int
    result_json: str


def insert_ranking_evaluation_run(
    connection: sqlite3.Connection,
    run: StoredRankingRun,
    mean_metrics_by_configuration: dict[str, dict[str, float]],
) -> None:
    """Store the run and the mean metrics of every configuration. Call inside a write transaction."""
    connection.execute(
        """INSERT INTO ranking_evaluation_runs (run_id, run_at, label_source, label_source_detail, embedder_identity,
               settings_fingerprint, cutoffs_json, relevance_threshold, topic_count, result_json)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            run.run_id,
            run.run_at,
            run.label_source,
            run.label_source_detail,
            run.embedder_identity,
            run.settings_fingerprint,
            run.cutoffs_json,
            run.relevance_threshold,
            run.topic_count,
            run.result_json,
        ),
    )
    connection.executemany(
        """INSERT INTO ranking_evaluation_scores (run_id, configuration_name, metric_name, metric_value)
           VALUES (?, ?, ?, ?)""",
        [
            (run.run_id, configuration_name, metric_name, metric_value)
            for configuration_name, metrics in mean_metrics_by_configuration.items()
            for metric_name, metric_value in metrics.items()
        ],
    )


def _run_from_row(row: sqlite3.Row) -> StoredRankingRun:
    return StoredRankingRun(
        run_id=row["run_id"],
        run_at=row["run_at"],
        label_source=row["label_source"],
        label_source_detail=row["label_source_detail"],
        embedder_identity=row["embedder_identity"],
        settings_fingerprint=row["settings_fingerprint"],
        cutoffs_json=row["cutoffs_json"],
        relevance_threshold=row["relevance_threshold"],
        topic_count=row["topic_count"],
        result_json=row["result_json"],
    )


def load_latest_comparable_run(
    connection: sqlite3.Connection, label_source: str, label_source_detail: str, embedder_identity: str
) -> StoredRankingRun | None:
    """The newest stored run on the same labels and the same embedder (numbers from another embedder or other
    labels would not be comparable), or None."""
    row = connection.execute(
        """SELECT * FROM ranking_evaluation_runs
           WHERE label_source = ? AND label_source_detail = ? AND embedder_identity = ?
           ORDER BY run_at DESC, run_id DESC LIMIT 1""",
        (label_source, label_source_detail, embedder_identity),
    ).fetchone()
    return None if row is None else _run_from_row(row)
