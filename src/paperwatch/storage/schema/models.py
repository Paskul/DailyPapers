"""Model tables: every model call with its tokens and cost, hosted calls counted at their worst case, reservations of
the next inference slot, and back-off state per service."""

from __future__ import annotations

STATEMENTS: tuple[str, ...] = (
    """
CREATE TABLE model_calls (                                  -- one row per inference request, success or not
    call_id               TEXT NOT NULL PRIMARY KEY,
    role_name             TEXT NOT NULL,
    prompt_version        TEXT NOT NULL,
    job_id                TEXT,
    model_name            TEXT NOT NULL DEFAULT 'default',  -- the configured model: 'default' is [model]
    backend               TEXT,                             -- llama_cpp | anthropic | fake
    hosted                INTEGER NOT NULL DEFAULT 0 CHECK (hosted IN (0, 1)),  -- 1: the request left this machine
    model_identity        TEXT,                             -- the model that answered, as the backend reported it
    requested_model       TEXT,                             -- the model asked, when a fallback model answered
    backend_build         TEXT,                             -- server build or API version, as reported
    started_at            TEXT NOT NULL,
    duration_seconds      REAL NOT NULL,
    outcome               TEXT NOT NULL,                    -- ok | unavailable | invalid_output | truncated | refused | ...
    input_tokens          INTEGER,                          -- prompt tokens processed without a cache
    output_tokens         INTEGER,                          -- generated tokens, reasoning included
    cache_read_tokens     INTEGER,                          -- prompt tokens served from the backend's cache
    cache_write_tokens    INTEGER,                          -- prompt tokens written to the backend's cache
    cost_usd              REAL,                             -- NULL for a backend without a price (a local model)
    refusal_category      TEXT,                             -- set when the model refused, if the backend named why
    fallback_used         INTEGER NOT NULL DEFAULT 0 CHECK (fallback_used IN (0, 1)),  -- 1: the provider's
                                                            -- fallback ran (outcome ok: a fallback model answered)
    fallback_category     TEXT,                             -- the refusal category that triggered the fallback
    price_assumed         INTEGER NOT NULL DEFAULT 0 CHECK (price_assumed IN (0, 1)),  -- 1: an answering model
                                                            -- had no known price; priced as the configured model
    prompt_seconds        REAL,                             -- llama.cpp timings: the uncached prompt's processing
    generation_seconds    REAL,                             -- generating the answer, reasoning included
    draft_tokens          INTEGER,                          -- speculative decoding: drafted tokens ...
    draft_tokens_accepted INTEGER,                          -- ... and how many the model accepted
    error_message         TEXT,
    batch_request_id      TEXT,                             -- set when the answer came from a batch: the request
                                                            -- (batch_requests) whose result this call used
    answer_text           TEXT                              -- untrusted model output, kept only when the host
                                                            -- rejected or corrected it, so checks can be replayed
)""",
    "CREATE INDEX model_calls_by_start ON model_calls(started_at)",
    # Hosted spend per day and month (storage.model_calls.sum_hosted_cost_usd).
    "CREATE INDEX model_calls_hosted_by_start ON model_calls(hosted, started_at)",
    # The model time of one reading (storage.dashboard_plan_queries).
    "CREATE INDEX model_calls_by_job ON model_calls(job_id)",
    # A hosted call is recorded here at its worst-case cost, in the same write transaction that checked the [spend]
    # limits, before its request is sent (paperwatch.storage.hosted_call_reservations). An answered call or a failure
    # that certainly cost nothing removes its row; a call whose outcome is unknown keeps it, so it is counted.
    """
CREATE TABLE hosted_call_reservations (                     -- spend counted for hosted calls without a known cost
    reservation_id    TEXT NOT NULL PRIMARY KEY,
    model_name        TEXT NOT NULL,
    role_name         TEXT NOT NULL,
    job_id            TEXT,
    reserved_at       TEXT NOT NULL,                        -- counts in this day and month, like a call's cost
    reserved_usd      REAL NOT NULL,                        -- the call's worst case
    state             TEXT NOT NULL CHECK (state IN ('running', 'unknown')),
                                                            -- running: the request is out (or its process died);
                                                            -- unknown: it timed out, broke off or was stopped
    process_token     TEXT,                                 -- the process that sent it (storage.process_liveness)
    note              TEXT                                  -- why the outcome is unknown
)""",
    "CREATE INDEX hosted_call_reservations_by_time ON hosted_call_reservations(reserved_at)",
    # The report reserves the next inference slot at its cutoff; the worker checks for an unexpired reservation before
    # it takes the inference lock for another call.
    """
CREATE TABLE inference_reservations (                       -- a holder that gets the next inference slot
    reservation_name  TEXT NOT NULL PRIMARY KEY,            -- e.g. 'report:2026-11-20'
    purpose           TEXT NOT NULL,
    reserved_at       TEXT NOT NULL,
    reserved_until    TEXT NOT NULL                         -- expires by itself if the holder crashed
)""",
    """
CREATE TABLE service_state (                                -- pause and back-off bookkeeping per external service
    service              TEXT NOT NULL PRIMARY KEY,
    paused_until         TEXT,
    consecutive_failures INTEGER NOT NULL DEFAULT 0,
    last_error           TEXT,
    last_failure_at      TEXT,
    last_success_at      TEXT
)""",
)
