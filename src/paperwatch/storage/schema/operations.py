"""Operations: the activity log (what each collect, work, and report process is doing now, and its recent history),
and the dashboard requests that were applied."""

from __future__ import annotations

STATEMENTS: tuple[str, ...] = (
    """
CREATE TABLE activity_log (                                 -- one row per step of a collect, work, or report run
    activity_id         TEXT NOT NULL PRIMARY KEY,
    parent_activity_id  TEXT,                               -- the enclosing step (NULL for a whole run)
    component           TEXT NOT NULL,                      -- collect | work | report | other
    step                TEXT NOT NULL,                      -- e.g. 'run', 'screening', 'job', 'model_call'
    detail_json         TEXT NOT NULL DEFAULT '{}',         -- ids and counts only, never paper text
    process_id          INTEGER NOT NULL,
    process_token       TEXT,                               -- names state/run/<token>.lock: held while the writer lives
    started_at          TEXT NOT NULL,
    finished_at         TEXT,                               -- NULL while the step runs (or after a crash)
    outcome             TEXT,                               -- ok | failed | stopped | retry | ...
    note                TEXT                                -- short, redacted reason for the outcome
)""",
    "CREATE INDEX activity_log_by_start ON activity_log(started_at)",
    "CREATE INDEX activity_log_unfinished ON activity_log(finished_at) WHERE finished_at IS NULL",
    "CREATE INDEX activity_log_by_parent ON activity_log(parent_activity_id)",
    # A dashboard request (state/inbox/requests.sqlite3) is recorded here in the same transaction as the change it
    # made, so a request is applied once even when the process stops before the inbox learns the outcome.
    """
CREATE TABLE applied_operator_requests (                    -- dashboard requests whose change was made
    request_uid     TEXT NOT NULL PRIMARY KEY,              -- the inbox row's random uid
    kind            TEXT NOT NULL,
    requested_by    TEXT NOT NULL,                          -- 'dashboard:<login>' | 'dashboard:token'
    result_message  TEXT NOT NULL,
    applied_at      TEXT NOT NULL
)""",
)
