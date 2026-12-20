"""Stored runs of the ranking benchmark (`paperwatch evaluate ranking`), so quality can be followed over time."""

from __future__ import annotations

STATEMENTS: tuple[str, ...] = (
    """
CREATE TABLE ranking_evaluation_runs (                      -- one run of the ranking benchmark
    run_id                TEXT NOT NULL PRIMARY KEY,
    run_at                TEXT NOT NULL,
    label_source          TEXT NOT NULL,                    -- graded_corpus | held_out_seeds | assessor_ratings
    label_source_detail   TEXT NOT NULL,                    -- what the labels are: the corpus file's sha256, or the
                                                            -- fold count; runs compare only when it is the same
    embedder_identity     TEXT NOT NULL,                    -- e.g. 'hashing-test-v1:256' or the pinned model's identity
    settings_fingerprint  TEXT NOT NULL,                    -- hash of the screening settings, the configurations
                                                            -- measured, the cutoffs and the relevance threshold
    cutoffs_json          TEXT NOT NULL,                    -- the k of recall@k, precision@k and nDCG@k
    relevance_threshold   REAL NOT NULL,                    -- the grade from which an item counts as relevant
    topic_count           INTEGER NOT NULL,                 -- topics that entered the means
    result_json           TEXT NOT NULL                     -- every configuration's metrics, per topic and mean
)""",
    "CREATE INDEX ranking_evaluation_runs_by_time ON ranking_evaluation_runs(label_source, run_at)",
    """
CREATE TABLE ranking_evaluation_scores (                    -- the mean metrics of each configuration, for plotting
    run_id              TEXT NOT NULL REFERENCES ranking_evaluation_runs(run_id),
    configuration_name  TEXT NOT NULL,                      -- e.g. 'full', 'only:seed_similarity'
    metric_name         TEXT NOT NULL,                      -- e.g. 'ndcg@10', 'mrr', 'recall@30'
    metric_value        REAL NOT NULL,
    PRIMARY KEY (run_id, configuration_name, metric_name)
)""",
)
