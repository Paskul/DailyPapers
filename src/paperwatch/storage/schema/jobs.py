"""The job queue: one row per logical unit of model work, claimed under a lease by one worker at a time.

Jobs are claimed by priority class (1 is most urgent), then by the two within-class order values (higher first).
"""

from __future__ import annotations

STATEMENTS: tuple[str, ...] = (
    """
CREATE TABLE jobs (
    job_id                       TEXT NOT NULL PRIMARY KEY,
    job_key                      TEXT NOT NULL UNIQUE,     -- one row per logical job, e.g. kind:paper:input
    kind                         TEXT NOT NULL,
    paper_id                     TEXT REFERENCES papers(paper_id),
    input_version                TEXT NOT NULL,
    input_json                   TEXT NOT NULL DEFAULT '{}',
    priority                     INTEGER NOT NULL,         -- priority class; 1 = most urgent
    within_class_order_primary   REAL NOT NULL,            -- higher is claimed first
    within_class_order_secondary REAL NOT NULL,            -- tie-breaker, higher first
    new_release_fresh_until      TEXT,                     -- class 1 only: after this it is claimed as class 2
    status                       TEXT NOT NULL
        CHECK (status IN ('queued', 'running', 'waiting_for_batch', 'done', 'failed')),
                                                           -- waiting_for_batch: parked, no lease, until every
                                                           -- batch request of the job has a result
    attempts                     INTEGER NOT NULL DEFAULT 0,
    max_attempts                 INTEGER NOT NULL,
    due_at                       TEXT NOT NULL,
    lease_token                  TEXT,
    lease_expires_at             TEXT,
    last_error_component         TEXT,
    last_error                   TEXT,
    created_at                   TEXT NOT NULL,
    updated_at                   TEXT NOT NULL,
    -- A reading names the text it reads and its generation (storage.reading_queue.ReadingJobInput). IFNULL: a
    -- missing key must fail the check, and a NULL check result would pass.
    CHECK (kind != 'review_paper'
           OR (IFNULL(json_extract(input_json, '$.text_kind'), '') IN ('abstract', 'extracted_text')
               AND IFNULL(json_type(input_json, '$.reading_generation'), '') = 'text'))
)""",
    "CREATE INDEX jobs_by_claim_order ON jobs(status, priority, due_at)",
    "CREATE INDEX jobs_by_status_and_priority ON jobs(status, priority, within_class_order_primary DESC, created_at)",
    "CREATE INDEX jobs_by_paper ON jobs(paper_id)",
    # The dashboard's job list: the latest changes first, of every status or of one (e.g. the failures).
    "CREATE INDEX jobs_by_update_time ON jobs(updated_at, job_id)",
    "CREATE INDEX jobs_by_status_and_update_time ON jobs(status, updated_at, job_id)",
)
