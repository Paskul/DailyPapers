"""Discovery tables: search checkpoints, the latest run of each discovery route, the outbound request ledger and
budgets, the citation graph, and the reference and gap searches the research role chose.

A missed-release recovery search is its own checkpoint row, so an open gap in coverage is simply a recovery
checkpoint that is not yet exhausted.
"""

from __future__ import annotations

STATEMENTS: tuple[str, ...] = (
    """
CREATE TABLE source_checkpoints (                           -- one cursor and budget per search
    search_key                  TEXT NOT NULL PRIMARY KEY,  -- e.g. 'arxiv-feed:cs.RO'
    source_name                 TEXT NOT NULL,              -- 'arxiv' | 'openalex' | 'zotero' | ...
    topic_id                    TEXT REFERENCES topics(topic_id),  -- NULL for searches shared by all topics
    query_json                  TEXT NOT NULL DEFAULT '{}', -- approved public parameters only
    cursor                      TEXT,
    coverage_status             TEXT NOT NULL DEFAULT 'active'
        CHECK (coverage_status IN ('active', 'capped', 'exhausted', 'blocked')),
    stop_reason                 TEXT,
    candidates_admitted         INTEGER NOT NULL DEFAULT 0,
    candidate_budget            INTEGER,
    last_completed_interval_end TEXT,
    updated_at                  TEXT NOT NULL
)""",
    # The latest run of each discovery route (per phrase, per feed, or per topic for routes that follow papers), for
    # the coverage report: what it returned, what was new, and why it stopped or stayed idle.
    """
CREATE TABLE discovery_route_runs (                         -- what one discovery route did in its latest run
    coverage_key      TEXT NOT NULL PRIMARY KEY,            -- e.g. 'openalex-semantic:<query id>', 'openalex-citing@<topic id>'
    route_family      TEXT NOT NULL,                        -- e.g. 'openalex-citing', 'history', 'arxiv-feed'
    topic_id          TEXT REFERENCES topics(topic_id),     -- NULL for a route shared by all topics (a category feed)
    query_id          TEXT,                                 -- the approved catalog query, for a phrase route
    run_started_at    TEXT NOT NULL,                        -- the collect run this row describes
    records_returned  INTEGER NOT NULL DEFAULT 0,
    new_records       INTEGER NOT NULL DEFAULT 0,           -- papers the catalog did not know before
    outcome           TEXT NOT NULL CHECK (outcome IN ('ran', 'idle', 'blocked', 'off')),
    stop_reason       TEXT,                                 -- why it stopped, or why it stayed idle
    left_out_json     TEXT NOT NULL DEFAULT '{}',           -- new records the admission filter left out, by reason
    updated_at        TEXT NOT NULL
)""",
    "CREATE INDEX discovery_route_runs_by_topic ON discovery_route_runs(topic_id)",
    """
CREATE TABLE outbound_requests (                            -- one row per HTTPS hop the collector attempted
    request_id        TEXT NOT NULL PRIMARY KEY,
    provider_name     TEXT NOT NULL,                        -- 'arxiv' | 'openalex' | 'semanticscholar' | ...
    operation         TEXT NOT NULL,                        -- 'search' | 'get_work' | 'get_text' | ...
    hop_number        INTEGER NOT NULL DEFAULT 0,           -- 0 = first request, 1+ = an allowed redirect
    method            TEXT NOT NULL,                        -- GET, or POST where an operation allows it
    host              TEXT NOT NULL,
    path              TEXT NOT NULL,
    query_json        TEXT NOT NULL DEFAULT '[]',           -- [[name, value], ...]; credentials are redacted
    request_body      TEXT,                                 -- JSON body of a POST (identifiers only); NULL for GET
    outcome           TEXT NOT NULL,                        -- ok | redirect | blocked | not_found | unavailable | ...
    status_code       INTEGER,
    response_bytes    INTEGER,
    error_message     TEXT,
    started_at        TEXT NOT NULL,
    duration_seconds  REAL NOT NULL,
    estimated_cost    REAL,                                 -- cost reserved before sending (provider's currency)
    reported_cost     REAL                                  -- cost the provider reported for this hop, if any
)""",
    "CREATE INDEX outbound_requests_by_provider_and_start ON outbound_requests(provider_name, started_at)",
    # The dashboard's provider summary and alerts: every provider's requests since a moment.
    "CREATE INDEX outbound_requests_by_start ON outbound_requests(started_at)",
    """
CREATE TABLE provider_request_budgets (                     -- daily request budget and spacing per provider
    provider_name                 TEXT NOT NULL,
    budget_date                   TEXT NOT NULL,            -- UTC date, YYYY-MM-DD
    requests_reserved             INTEGER NOT NULL DEFAULT 0,
    next_request_allowed_epoch    REAL NOT NULL DEFAULT 0,  -- enforces minimum spacing across processes
    PRIMARY KEY (provider_name, budget_date)
)""",
    """
CREATE TABLE provider_operation_spacing (                   -- an operation's own spacing, kept across processes
    provider_name                 TEXT NOT NULL,
    operation                     TEXT NOT NULL,            -- e.g. 'semantic_search' (provider_rules.toml)
    next_request_allowed_epoch    REAL NOT NULL,            -- earliest start of its next request
    PRIMARY KEY (provider_name, operation)
)""",
    """
CREATE TABLE provider_cost_spending (                       -- daily cost spent per provider and cost pool
    provider_name  TEXT NOT NULL,
    budget_date    TEXT NOT NULL,                           -- UTC date, YYYY-MM-DD
    cost_pool      TEXT NOT NULL,                           -- e.g. 'searches', 'lists' (provider_rules.toml)
    cost_spent     REAL NOT NULL DEFAULT 0,                 -- reserved estimates, corrected by reported costs
    PRIMARY KEY (provider_name, budget_date, cost_pool)
)""",
    """
CREATE TABLE citation_edges (                               -- directed: citing paper -> cited work
    citing_paper_id  TEXT NOT NULL REFERENCES papers(paper_id),
    cited_scheme     TEXT NOT NULL,                         -- normalized identifier of the cited work
    cited_value      TEXT NOT NULL,
    cited_paper_id   TEXT REFERENCES papers(paper_id),      -- NULL while the cited work is not in the catalog
    provenance       TEXT NOT NULL,                         -- e.g. 'openalex:referenced_works'
    citation_context TEXT,
    recorded_at      TEXT NOT NULL,
    PRIMARY KEY (citing_paper_id, cited_scheme, cited_value, provenance)
)""",
    "CREATE INDEX citation_edges_by_cited_paper ON citation_edges(cited_paper_id)",
    "CREATE INDEX citation_edges_by_cited_identifier ON citation_edges(cited_scheme, cited_value)",
    # A DOI or arXiv id found in a paper's own bibliography becomes a citation edge only after a provider record
    # confirms the match; until then, or when it does not match, it stays here.
    """
CREATE TABLE bibliography_identifiers (                     -- identifiers in a paper's own bibliography text
    citing_paper_id     TEXT NOT NULL REFERENCES papers(paper_id),
    identifier_scheme   TEXT NOT NULL,                      -- doi | arxiv (normalized, version-free)
    identifier_value    TEXT NOT NULL,
    passage_id          TEXT NOT NULL,                      -- the bibliography passage it was found in
    entry_excerpt       TEXT NOT NULL,                      -- untrusted, bounded
    confirmation_status TEXT NOT NULL
        CHECK (confirmation_status IN ('pending', 'confirmed', 'mismatch', 'not_found', 'refused')),
    confirmed_paper_id  TEXT REFERENCES papers(paper_id),
    checked_at          TEXT,
    recorded_at         TEXT NOT NULL,
    PRIMARY KEY (citing_paper_id, identifier_scheme, identifier_value)
)""",
    """CREATE INDEX bibliography_identifiers_by_identifier
    ON bibliography_identifiers(identifier_scheme, identifier_value)""",
    # Expiry deletes papers (storage.candidate_retention), and SQLite then looks for the rows that refer to each. The
    # same holds for the two indexes by parent paper below.
    "CREATE INDEX bibliography_identifiers_by_confirmed_paper ON bibliography_identifiers(confirmed_paper_id)",
    """
CREATE TABLE reference_fetches (                            -- outgoing references of one reviewed paper, fetched once
    citing_paper_id               TEXT NOT NULL PRIMARY KEY REFERENCES papers(paper_id),
    parent_review_id              TEXT NOT NULL REFERENCES reviews(review_id),
    citation_hop_depth            INTEGER NOT NULL,         -- 0: the paper itself was not reached as a reference
    fetch_status                  TEXT NOT NULL CHECK (fetch_status IN ('fetched', 'no_provider_record', 'blocked')),
    openalex_work_id              TEXT,
    referenced_work_count         INTEGER NOT NULL DEFAULT 0,  -- ids OpenAlex lists for the paper
    catalogued_reference_count    INTEGER NOT NULL DEFAULT 0,  -- cited works now in the catalog
    bibliography_identifier_count INTEGER NOT NULL DEFAULT 0,
    attempts                      INTEGER NOT NULL DEFAULT 0,
    last_error                    TEXT,
    fetched_at                    TEXT,
    updated_at                    TEXT NOT NULL
)""",
    # The core-references route (pipeline/discovery/core_references_stage.py): whose reference list is stored (its
    # ids are citation edges with provenance 'openalex:referenced_works'), each topic's latest parents, and every work
    # the route asked for, so a work retention removed is not asked for again.
    """
CREATE TABLE reference_list_fetches (                       -- a paper whose OpenAlex reference list was asked for
    paper_id               TEXT NOT NULL PRIMARY KEY REFERENCES papers(paper_id),
    openalex_work_id       TEXT NOT NULL,                   -- the alias the list was asked for
    -- not_returned: an answer did not hold the work; asked again until answers_without_record reaches the limit,
    -- then no_provider_record (never asked again)
    fetch_status           TEXT NOT NULL CHECK (fetch_status IN ('fetched', 'not_returned', 'no_provider_record')),
    referenced_work_count  INTEGER NOT NULL DEFAULT 0,      -- ids OpenAlex lists for the paper
    answers_without_record INTEGER NOT NULL DEFAULT 0,      -- successful answers that did not hold the work
    fetched_at             TEXT NOT NULL
)""",
    """
CREATE TABLE core_reference_parents (                       -- a topic's best candidates (and seeds) of its latest run
    topic_id     TEXT NOT NULL REFERENCES topics(topic_id),
    paper_id     TEXT NOT NULL REFERENCES papers(paper_id),
    parent_kind  TEXT NOT NULL CHECK (parent_kind IN ('candidate', 'seed')),
    parent_rank  INTEGER,                                   -- 1-based rank by fused score; NULL for a seed
    chosen_at    TEXT NOT NULL,
    PRIMARY KEY (topic_id, paper_id)
)""",
    "CREATE INDEX core_reference_parents_by_paper ON core_reference_parents(paper_id)",
    """
CREATE TABLE core_reference_lookups (                       -- a work the core-references route asked OpenAlex for
    openalex_work_id  TEXT NOT NULL PRIMARY KEY,            -- never a paper id: the row outlives retention
    topic_id          TEXT NOT NULL REFERENCES topics(topic_id),  -- the topic that selected it first
    citing_parents    INTEGER NOT NULL,                     -- parents citing it when it was selected
    looked_up_at      TEXT NOT NULL
)""",
    "CREATE INDEX core_reference_lookups_by_topic ON core_reference_lookups(topic_id)",
    """
CREATE TABLE reference_selection_runs (                     -- one research-role decision per parent review
    parent_review_id         TEXT NOT NULL PRIMARY KEY REFERENCES reviews(review_id),
    parent_paper_id          TEXT NOT NULL REFERENCES papers(paper_id),
    job_id                   TEXT,
    offered_candidate_count  INTEGER NOT NULL,
    offered_branch_count     INTEGER NOT NULL,
    research_output_json     TEXT NOT NULL,                 -- validated role output ('{}' when no call was needed)
    role_name                TEXT,
    prompt_version           TEXT,
    model_identity           TEXT,
    backend_build             TEXT,
    completed_at             TEXT NOT NULL
)""",
    "CREATE INDEX reference_selection_runs_by_parent_paper ON reference_selection_runs(parent_paper_id)",
    """
CREATE TABLE reference_selections (                         -- a cited work the research role chose to read
    parent_review_id   TEXT NOT NULL REFERENCES reviews(review_id),
    cited_paper_id     TEXT NOT NULL REFERENCES papers(paper_id),
    parent_paper_id    TEXT NOT NULL REFERENCES papers(paper_id),
    citation_hop_depth INTEGER NOT NULL,                    -- the parent's depth + 1
    role_in_parent     TEXT NOT NULL,                       -- method | theorem | data | baseline
    importance         INTEGER NOT NULL,                    -- 1-4: how much the parent's argument depends on it
    explanation        TEXT NOT NULL,
    admission_status   TEXT NOT NULL CHECK (admission_status IN ('admitted', 'waiting_daily_cap', 'skipped')),
    skip_reason        TEXT,
    selected_at        TEXT NOT NULL,
    admitted_at        TEXT,
    PRIMARY KEY (parent_review_id, cited_paper_id)
)""",
    "CREATE INDEX reference_selections_by_admission ON reference_selections(admission_status, admitted_at)",
    "CREATE INDEX reference_selections_by_cited_paper ON reference_selections(cited_paper_id)",
    "CREATE INDEX reference_selections_by_parent_paper ON reference_selections(parent_paper_id)",
    # An approved search (query + year window) the research role chose to fill a gap it saw in a review.
    """
CREATE TABLE research_branches (                            -- a gap search chosen by the research role
    branch_key              TEXT NOT NULL PRIMARY KEY,      -- '<query id>@<first day>..<last day>'
    topic_id                TEXT NOT NULL REFERENCES topics(topic_id),
    query_id                TEXT NOT NULL,                  -- an approved catalog id, never model text
    window_first_date       TEXT NOT NULL,
    window_last_date        TEXT NOT NULL,
    result_order            TEXT NOT NULL,                  -- as the historical search orders this window
    parent_review_id        TEXT NOT NULL REFERENCES reviews(review_id),
    gap_statement           TEXT NOT NULL,                  -- the model's description of the gap (untrusted)
    branch_status           TEXT NOT NULL CHECK (branch_status IN ('requested', 'done', 'blocked')),
    returned_record_count   INTEGER NOT NULL DEFAULT 0,
    new_paper_count         INTEGER NOT NULL DEFAULT 0,
    returned_paper_ids_json TEXT NOT NULL DEFAULT '[]',
    stop_reason             TEXT,
    requested_at            TEXT NOT NULL,
    completed_at            TEXT
)""",
    "CREATE INDEX research_branches_by_request_time ON research_branches(requested_at)",
)
