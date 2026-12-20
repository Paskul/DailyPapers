"""The batch route of a hosted model: role calls that wait for the provider's half-price batch interface, and the
batches they were submitted in.

A row of `model_batches` is written BEFORE the provider is asked to create the batch (the intent), so a crash between
"submitted" and "recorded" is noticed and reconciled against the provider's list instead of submitting twice.
"""

from __future__ import annotations

STATEMENTS: tuple[str, ...] = (
    """
CREATE TABLE model_batches (                                -- one submission of requests to a provider's batch API
    submission_id         TEXT NOT NULL PRIMARY KEY,        -- ours, written before the provider is asked
    model_name            TEXT NOT NULL,                    -- the configured model the batch runs on
    status                TEXT NOT NULL
        CHECK (status IN ('submitting', 'in_progress', 'ended', 'abandoned', 'not_ours')),
                                                            -- submitting: intent recorded, provider id not yet;
                                                            -- abandoned: the provider never created it, or which
                                                            -- of its batches is ours cannot be told;
                                                            -- not_ours: an adopted batch whose results carried
                                                            -- request ids of somebody else
    provider_batch_id     TEXT UNIQUE,                      -- NULL until the provider's answer is recorded
    request_count         INTEGER NOT NULL,
    intended_at           TEXT NOT NULL,                    -- when the intent was recorded
    provider_created_at   TEXT,
    provider_expires_at   TEXT,                             -- the provider ends unfinished requests then (24 h)
    last_polled_at        TEXT,
    ended_at              TEXT,                             -- when its results were stored
    possibly_paid_usd     REAL,                             -- set when its requests were sent again although the
                                                            -- provider may have run (and billed) them: their
                                                            -- estimate, counted as hosted_call_reservations
    note                  TEXT,                             -- why it was abandoned or not ours
    CHECK (status IN ('submitting', 'abandoned') OR provider_batch_id IS NOT NULL)
)""",
    "CREATE INDEX model_batches_by_status ON model_batches(status, model_name)",
    """
CREATE TABLE batch_requests (                               -- one role call that waits for a batch
    request_id            TEXT NOT NULL PRIMARY KEY,        -- the batch custom_id: from job, request body, sequence
    job_id                TEXT NOT NULL REFERENCES jobs(job_id),
    request_sha256        TEXT NOT NULL,                    -- of the exact request body: the stage and the repair
    sequence_number       INTEGER NOT NULL,                 -- 1, then +1 for each re-send after a failed result
    model_name            TEXT NOT NULL,
    role_name             TEXT NOT NULL,
    request_json          TEXT NOT NULL,                    -- the exact body the direct call would send, minus
                                                            -- what the batch interface does not accept
    estimated_max_cost_usd REAL NOT NULL,                   -- at the batch price: estimated prompt + output limit
    status                TEXT NOT NULL
        CHECK (status IN ('pending', 'submitted', 'succeeded', 'errored', 'canceled', 'expired')),
    submission_id         TEXT REFERENCES model_batches(submission_id),
    result_json           TEXT,                             -- untrusted: the provider's message, validated by the
                                                            -- role when it is used
    error_message         TEXT,                             -- why an errored, canceled or expired result failed
    cost_usd              REAL,                             -- at the batch price; counted in the spend from
                                                            -- result_at until a model_calls row carries it
    created_at            TEXT NOT NULL,
    submitted_at          TEXT,
    result_at             TEXT,
    consumed_at           TEXT,                             -- when a role first used the result (model_calls row)
    UNIQUE (job_id, request_sha256, sequence_number)
)""",
    "CREATE INDEX batch_requests_by_status ON batch_requests(status, model_name, created_at)",
    "CREATE INDEX batch_requests_by_job ON batch_requests(job_id, status)",
    "CREATE INDEX batch_requests_by_submission ON batch_requests(submission_id)",
    "CREATE INDEX batch_requests_unconsumed_results ON batch_requests(result_at) WHERE consumed_at IS NULL",
)
