"""Reporting tables: one daily report and its ranked entries.

A report is first `writing` (snapshot and selection frozen, no bytes yet), then `pending` (the exact bytes are saved),
then `published`. The scheduled cutoff and the eligibility cutoff differ only for an operator's early publication.
"""

from __future__ import annotations

STATEMENTS: tuple[str, ...] = (
    """
CREATE TABLE reports (                                      -- one report per local reporting date
    report_date          TEXT NOT NULL PRIMARY KEY,         -- YYYY-MM-DD in the report timezone
    scheduled_cutoff_at  TEXT NOT NULL,                     -- publish_time on report_date, as UTC
    cutoff_at            TEXT NOT NULL,                     -- eligibility cutoff (the scheduled one, or the
                                                            -- moment of an early publication)
    published_early      INTEGER NOT NULL DEFAULT 0,
    status               TEXT NOT NULL CHECK (status IN ('writing', 'pending', 'published')),
    output_path          TEXT NOT NULL,
    snapshot_json        TEXT NOT NULL DEFAULT '{}',        -- frozen statistics, comparisons, corrections
    synthesis_status     TEXT CHECK (synthesis_status IN ('model', 'fallback', 'not_needed')),
    synthesis_json       TEXT,                              -- validated writer output (model synthesis only)
    fallback_reason      TEXT,
    rendered_sha256      TEXT,
    rendered_bytes       BLOB,                              -- exact bytes, so a rerun republishes identically
    created_at           TEXT NOT NULL,
    published_at         TEXT,
    CHECK (status = 'writing' OR rendered_bytes IS NOT NULL)
)""",
    """
CREATE TABLE report_items (
    report_date            TEXT NOT NULL REFERENCES reports(report_date),
    rank                   INTEGER NOT NULL,
    paper_id               TEXT NOT NULL REFERENCES papers(paper_id),
    review_id              TEXT NOT NULL REFERENCES reviews(review_id),
    entry_label            TEXT NOT NULL
        CHECK (entry_label IN ('new_release', 'older', 'reference', 'update', 'undated', 'reassessed')),
    reading_priority       INTEGER,                         -- frozen best score (0-100) at the snapshot
    best_topic_id          TEXT REFERENCES topics(topic_id),
    previous_review_id     TEXT REFERENCES reviews(review_id),  -- update: the review an earlier report used
    previous_report_date   TEXT,
    revision_changes_json  TEXT NOT NULL DEFAULT '[]',      -- update: what changed (host-computed)
    PRIMARY KEY (report_date, rank),
    UNIQUE (report_date, paper_id)
)""",
    "CREATE INDEX report_items_by_paper ON report_items(paper_id)",
)
