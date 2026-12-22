-- Schema version 1, frozen: the tables and indexes of every database made before version 2. Never edit this file.
-- `paperwatch init` compares a database that says version 1 with it before it migrates it. The area modules in
-- this directory describe the current version, with a comment for every table and column.

CREATE TABLE papers (
    paper_id              TEXT NOT NULL PRIMARY KEY,
    title                 TEXT NOT NULL,
    title_match_key       TEXT NOT NULL,
    authors_json          TEXT NOT NULL DEFAULT '[]',
    abstract              TEXT,
    first_published_date  TEXT,
    latest_revision_date  TEXT,
    source_version        TEXT,
    origin_route          TEXT NOT NULL,
    discovered_at         TEXT NOT NULL,
    status                TEXT NOT NULL DEFAULT 'waiting_input'
        CHECK (status IN ('screened_out', 'waiting_input', 'queued', 'reviewing', 'complete', 'failed')),
    updated_at            TEXT NOT NULL,
    work_type             TEXT CHECK (work_type IS NULL OR length(work_type) <= 40),
    work_type_provider    TEXT,
    language              TEXT CHECK (language IS NULL OR length(language) <= 3),
    language_provider     TEXT
);

CREATE INDEX papers_by_title_match_key ON papers(title_match_key);

CREATE INDEX papers_by_discovery_time ON papers(discovered_at, paper_id);

CREATE INDEX papers_by_status_and_discovery_time ON papers(status, discovered_at, paper_id);

CREATE TABLE paper_aliases (
    provider          TEXT NOT NULL,
    provider_paper_id TEXT NOT NULL,
    paper_id          TEXT NOT NULL REFERENCES papers(paper_id),
    asserted_by_route TEXT NOT NULL,
    first_seen_at     TEXT NOT NULL,
    link_kind         TEXT NOT NULL DEFAULT 'own'
        CHECK (link_kind IN ('own', 'linked', 'library', 'claimed', 'disputed')),
    PRIMARY KEY (provider, provider_paper_id)
);

CREATE INDEX paper_aliases_by_paper ON paper_aliases(paper_id);

CREATE TABLE paper_discoveries (
    paper_id                  TEXT NOT NULL REFERENCES papers(paper_id),
    route                     TEXT NOT NULL,
    discovered_at             TEXT NOT NULL,
    announcement_kind         TEXT,
    reported_publication_date TEXT,
    reported_rank             INTEGER,
    PRIMARY KEY (paper_id, route)
);

CREATE TABLE paper_citation_counts (
    paper_id        TEXT NOT NULL REFERENCES papers(paper_id),
    counted_by      TEXT NOT NULL,
    citation_count  INTEGER NOT NULL CHECK (citation_count >= 0),
    reported_route  TEXT NOT NULL,
    reported_at     TEXT NOT NULL,
    PRIMARY KEY (paper_id, counted_by)
);

CREATE TABLE paper_editions (
    edition_id         TEXT NOT NULL PRIMARY KEY,
    paper_id           TEXT NOT NULL REFERENCES papers(paper_id),
    edition_key        TEXT NOT NULL UNIQUE,
    version_label      TEXT,
    version_number     INTEGER,
    title              TEXT NOT NULL,
    authors_json       TEXT NOT NULL DEFAULT '[]',
    abstract           TEXT,
    published_date     TEXT,
    announcement_kind  TEXT,
    first_seen_route   TEXT NOT NULL,
    first_seen_at      TEXT NOT NULL,
    abstract_added_at  TEXT,
    stated_identifiers_json TEXT NOT NULL DEFAULT '[]',
    withdrawn_at       TEXT
);

CREATE INDEX paper_editions_by_paper ON paper_editions(paper_id, first_seen_at);

CREATE TABLE paper_withdrawals (
    paper_id                 TEXT NOT NULL PRIMARY KEY REFERENCES papers(paper_id),
    notice_kind              TEXT NOT NULL CHECK (notice_kind IN ('withdrawn', 'retracted')),
    reported_by_route        TEXT NOT NULL,
    evidence                 TEXT,
    detected_at              TEXT NOT NULL,
    correction_report_date   TEXT
);

CREATE TABLE paper_possible_matches (
    first_paper_id   TEXT NOT NULL REFERENCES papers(paper_id),
    second_paper_id  TEXT NOT NULL REFERENCES papers(paper_id),
    match_reason     TEXT NOT NULL,
    evidence_json    TEXT NOT NULL DEFAULT '{}',
    detected_at      TEXT NOT NULL,
    resolution       TEXT NOT NULL DEFAULT 'unresolved'
        CHECK (resolution IN ('unresolved', 'same_work', 'different_works')),
    PRIMARY KEY (first_paper_id, second_paper_id),
    CHECK (first_paper_id < second_paper_id)
);

CREATE TABLE topics (
    topic_id          TEXT NOT NULL PRIMARY KEY,
    topic_key         TEXT NOT NULL,
    status            TEXT NOT NULL CHECK (status IN ('active', 'paused', 'archived')),
    priority          REAL NOT NULL DEFAULT 1.0 CHECK (priority > 0),
    expires_on        TEXT,
    current_revision  INTEGER NOT NULL,
    replaces_topic_id TEXT REFERENCES topics(topic_id),
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL,
    archived_at       TEXT
);

CREATE UNIQUE INDEX topics_key_while_not_archived ON topics(topic_key) WHERE status != 'archived';

CREATE TABLE topic_revisions (
    topic_id                TEXT NOT NULL REFERENCES topics(topic_id),
    revision                INTEGER NOT NULL,
    question                TEXT NOT NULL DEFAULT '',
    arxiv_categories_json   TEXT NOT NULL DEFAULT '[]',
    zotero_collections_json TEXT NOT NULL DEFAULT '[]',
    csl_json_files_json     TEXT NOT NULL DEFAULT '[]',
    relevance_sha256        TEXT NOT NULL,
    change_note             TEXT NOT NULL,
    created_at              TEXT NOT NULL,
    created_by              TEXT NOT NULL,
    PRIMARY KEY (topic_id, revision)
);

CREATE TABLE topic_queries (
    query_id                TEXT NOT NULL PRIMARY KEY,
    topic_id                TEXT NOT NULL REFERENCES topics(topic_id),
    phrase                  TEXT NOT NULL,
    origin                  TEXT NOT NULL CHECK (origin IN ('operator', 'suggested')),
    status                  TEXT NOT NULL CHECK (status IN ('proposed', 'approved', 'rejected', 'retired')),
    suggestion_reason       TEXT,
    suggested_from_paper_id TEXT REFERENCES papers(paper_id),
    created_at              TEXT NOT NULL,
    decided_at              TEXT,
    decided_by              TEXT,
    UNIQUE (topic_id, phrase)
);

CREATE INDEX topic_queries_by_status ON topic_queries(status, topic_id);

CREATE TABLE topic_seed_papers (
    topic_id    TEXT NOT NULL REFERENCES topics(topic_id),
    identifier  TEXT NOT NULL,
    added_at    TEXT NOT NULL,
    added_by    TEXT NOT NULL,
    PRIMARY KEY (topic_id, identifier)
);

CREATE TABLE paper_seed_memberships (
    paper_id            TEXT NOT NULL REFERENCES papers(paper_id),
    seed_source         TEXT NOT NULL,
    seed_item_key       TEXT NOT NULL,
    seed_collection_key TEXT NOT NULL DEFAULT '',
    first_seen_at       TEXT NOT NULL,
    removed_at          TEXT,
    PRIMARY KEY (seed_source, seed_item_key, seed_collection_key)
);

CREATE INDEX paper_seed_memberships_by_paper ON paper_seed_memberships(paper_id);

CREATE INDEX paper_seed_memberships_by_collection
    ON paper_seed_memberships(seed_source, seed_collection_key, removed_at);

CREATE TABLE seed_items (
    seed_source         TEXT NOT NULL CHECK (seed_source IN ('zotero', 'csl_json')),
    seed_item_key       TEXT NOT NULL,
    paper_id            TEXT NOT NULL REFERENCES papers(paper_id),
    item_type           TEXT NOT NULL,
    item_version        INTEGER,
    title               TEXT NOT NULL,
    authors_json        TEXT NOT NULL DEFAULT '[]',
    abstract            TEXT,
    publication_year    INTEGER,
    identifiers_json    TEXT NOT NULL DEFAULT '[]',
    matching_text_kind  TEXT NOT NULL CHECK (matching_text_kind IN ('title_and_abstract', 'title_only')),
    metadata_sha256     TEXT NOT NULL,
    first_seen_at       TEXT NOT NULL,
    last_synced_at      TEXT NOT NULL,
    PRIMARY KEY (seed_source, seed_item_key)
);

CREATE INDEX seed_items_by_paper ON seed_items(paper_id);

CREATE TABLE jobs (
    job_id                       TEXT NOT NULL PRIMARY KEY,
    job_key                      TEXT NOT NULL UNIQUE,
    kind                         TEXT NOT NULL,
    paper_id                     TEXT REFERENCES papers(paper_id),
    input_version                TEXT NOT NULL,
    input_json                   TEXT NOT NULL DEFAULT '{}',
    priority                     INTEGER NOT NULL,
    within_class_order_primary   REAL NOT NULL,
    within_class_order_secondary REAL NOT NULL,
    new_release_fresh_until      TEXT,
    status                       TEXT NOT NULL
        CHECK (status IN ('queued', 'running', 'waiting_for_batch', 'done', 'failed')),
    attempts                     INTEGER NOT NULL DEFAULT 0,
    max_attempts                 INTEGER NOT NULL,
    due_at                       TEXT NOT NULL,
    lease_token                  TEXT,
    lease_expires_at             TEXT,
    last_error_component         TEXT,
    last_error                   TEXT,
    created_at                   TEXT NOT NULL,
    updated_at                   TEXT NOT NULL,
    CHECK (kind != 'review_paper'
           OR (IFNULL(json_extract(input_json, '$.text_kind'), '') IN ('abstract', 'extracted_text')
               AND IFNULL(json_type(input_json, '$.reading_generation'), '') = 'text'))
);

CREATE INDEX jobs_by_claim_order ON jobs(status, priority, due_at);

CREATE INDEX jobs_by_status_and_priority ON jobs(status, priority, within_class_order_primary DESC, created_at);

CREATE INDEX jobs_by_paper ON jobs(paper_id);

CREATE INDEX jobs_by_update_time ON jobs(updated_at, job_id);

CREATE INDEX jobs_by_status_and_update_time ON jobs(status, updated_at, job_id);

CREATE TABLE model_batches (
    submission_id         TEXT NOT NULL PRIMARY KEY,
    model_name            TEXT NOT NULL,
    status                TEXT NOT NULL
        CHECK (status IN ('submitting', 'in_progress', 'ended', 'abandoned', 'not_ours')),
    provider_batch_id     TEXT UNIQUE,
    request_count         INTEGER NOT NULL,
    intended_at           TEXT NOT NULL,
    provider_created_at   TEXT,
    provider_expires_at   TEXT,
    last_polled_at        TEXT,
    ended_at              TEXT,
    possibly_paid_usd     REAL,
    note                  TEXT,
    CHECK (status IN ('submitting', 'abandoned') OR provider_batch_id IS NOT NULL)
);

CREATE INDEX model_batches_by_status ON model_batches(status, model_name);

CREATE TABLE batch_requests (
    request_id            TEXT NOT NULL PRIMARY KEY,
    job_id                TEXT NOT NULL REFERENCES jobs(job_id),
    request_sha256        TEXT NOT NULL,
    sequence_number       INTEGER NOT NULL,
    model_name            TEXT NOT NULL,
    role_name             TEXT NOT NULL,
    request_json          TEXT NOT NULL,
    estimated_max_cost_usd REAL NOT NULL,
    status                TEXT NOT NULL
        CHECK (status IN ('pending', 'submitted', 'succeeded', 'errored', 'canceled', 'expired')),
    submission_id         TEXT REFERENCES model_batches(submission_id),
    result_json           TEXT,
    error_message         TEXT,
    cost_usd              REAL,
    created_at            TEXT NOT NULL,
    submitted_at          TEXT,
    result_at             TEXT,
    consumed_at           TEXT,
    UNIQUE (job_id, request_sha256, sequence_number)
);

CREATE INDEX batch_requests_by_status ON batch_requests(status, model_name, created_at);

CREATE INDEX batch_requests_by_job ON batch_requests(job_id, status);

CREATE INDEX batch_requests_by_submission ON batch_requests(submission_id);

CREATE INDEX batch_requests_unconsumed_results ON batch_requests(result_at) WHERE consumed_at IS NULL;

CREATE TABLE edition_source_texts (
    edition_id                TEXT NOT NULL PRIMARY KEY REFERENCES paper_editions(edition_id),
    paper_id                  TEXT NOT NULL REFERENCES papers(paper_id),
    acquisition_status        TEXT NOT NULL CHECK (acquisition_status IN ('acquired', 'unavailable', 'failed')),
    text_route                TEXT,
    source_file_name          TEXT,
    source_sha256             TEXT,
    content_type              TEXT,
    source_bytes              INTEGER,
    extraction_status         TEXT NOT NULL DEFAULT 'pending'
        CHECK (extraction_status IN ('pending', 'extracted', 'failed', 'not_configured')),
    extracted_text_file_name  TEXT,
    extracted_text_sha256     TEXT,
    normalized_text_sha256    TEXT,
    extracted_text_characters INTEGER,
    extractor_image           TEXT,
    attempts                  INTEGER NOT NULL DEFAULT 0,
    last_error                TEXT,
    acquired_at               TEXT,
    downloaded_from_network   INTEGER NOT NULL DEFAULT 0,
    updated_at                TEXT NOT NULL
);

CREATE INDEX edition_source_texts_by_paper ON edition_source_texts(paper_id);

CREATE INDEX edition_source_texts_by_acquisition ON edition_source_texts(acquired_at);

CREATE TABLE text_embeddings (
    embedding_model_identity TEXT NOT NULL,
    text_sha256              TEXT NOT NULL,
    dimensions               INTEGER NOT NULL,
    vector_float32           BLOB NOT NULL,
    created_at               TEXT NOT NULL,
    PRIMARY KEY (embedding_model_identity, text_sha256)
);

CREATE TABLE candidate_topic_scores (
    paper_id                TEXT NOT NULL REFERENCES papers(paper_id),
    topic_id                TEXT NOT NULL REFERENCES topics(topic_id),
    edition_id              TEXT NOT NULL REFERENCES paper_editions(edition_id),
    unnormalized_score      REAL NOT NULL,
    question_similarity     REAL,
    seed_similarity         REAL,
    phrase_match_fraction   REAL,
    feedback_similarity     REAL,
    lexical_relevance       REAL,
    discovery_evidence      REAL,
    citation_prior          REAL,
    fused_score             REAL,
    fusion                  TEXT,
    ranked_at               TEXT,
    closest_seed_ids_json   TEXT NOT NULL DEFAULT '[]',
    matched_phrases_json    TEXT NOT NULL DEFAULT '[]',
    title_only              INTEGER NOT NULL DEFAULT 0,
    screening_input_sha256  TEXT NOT NULL,
    topic_relevance_sha256  TEXT NOT NULL,
    scored_at               TEXT NOT NULL,
    PRIMARY KEY (paper_id, topic_id)
);

CREATE INDEX candidate_topic_scores_by_topic ON candidate_topic_scores(topic_id, unnormalized_score DESC);

CREATE INDEX candidate_topic_scores_by_fused_score ON candidate_topic_scores(topic_id, fused_score DESC);

CREATE INDEX candidate_topic_scores_by_scoring_time ON candidate_topic_scores(scored_at);

CREATE INDEX candidate_topic_scores_by_ranking_time ON candidate_topic_scores(ranked_at);

CREATE TABLE paper_promotions (
    paper_id                 TEXT NOT NULL PRIMARY KEY REFERENCES papers(paper_id),
    promotion_reason         TEXT NOT NULL
        CHECK (promotion_reason IN ('new_release', 'topic_share', 'spare_slot', 'near_cutoff', 'direct', 'reference')),
    topic_id                 TEXT REFERENCES topics(topic_id),
    best_topic_id            TEXT REFERENCES topics(topic_id),
    screening_score          REAL,
    unnormalized_score       REAL,
    normalization_pool_size  INTEGER,
    priority_class           INTEGER NOT NULL,
    promoted_at              TEXT NOT NULL,
    fusion                   TEXT,
    explanation_json         TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX paper_promotions_by_time ON paper_promotions(promoted_at);

CREATE TABLE paper_feedback (
    feedback_id  INTEGER PRIMARY KEY,
    paper_id     TEXT NOT NULL REFERENCES papers(paper_id),
    topic_id     TEXT REFERENCES topics(topic_id),
    verdict      TEXT NOT NULL CHECK (verdict IN ('relevant', 'not_relevant', 'seed')),
    note         TEXT,
    given_by     TEXT NOT NULL,
    given_at     TEXT NOT NULL,
    CHECK (verdict != 'seed' OR topic_id IS NOT NULL)
);

CREATE INDEX paper_feedback_by_paper ON paper_feedback(paper_id, topic_id, given_at);

CREATE TABLE topic_fusion_fits (
    topic_id             TEXT NOT NULL PRIMARY KEY REFERENCES topics(topic_id),
    labels_sha256        TEXT NOT NULL,
    decision             TEXT NOT NULL CHECK (decision IN ('learned', 'weighted')),
    decision_reason      TEXT NOT NULL,
    weights_json         TEXT NOT NULL,
    relevant_labels      INTEGER NOT NULL,
    not_relevant_labels  INTEGER NOT NULL,
    weak_negatives       INTEGER NOT NULL,
    learned_quality      REAL,
    default_quality      REAL,
    fitted_at            TEXT NOT NULL
);

CREATE TABLE paper_promotion_exclusions (
    paper_id          TEXT NOT NULL PRIMARY KEY REFERENCES papers(paper_id),
    kind              TEXT NOT NULL,
    reason            TEXT NOT NULL,
    related_paper_id  TEXT REFERENCES papers(paper_id),
    recorded_at       TEXT NOT NULL
);

CREATE TABLE abstract_triage_ratings (
    paper_id                TEXT NOT NULL REFERENCES papers(paper_id),
    topic_id                TEXT NOT NULL REFERENCES topics(topic_id),
    topic_relevance_sha256  TEXT NOT NULL,
    prompt_version          TEXT NOT NULL,
    rating                  INTEGER CHECK (rating BETWEEN 0 AND 4),
    reason                  TEXT CHECK (reason IS NULL OR length(reason) <= 300),
    model_name              TEXT,
    model_identity          TEXT,
    job_id                  TEXT,
    rated_at                TEXT,
    unanswered_offers       INTEGER NOT NULL DEFAULT 0,
    last_offered_at         TEXT,
    CHECK ((rating IS NULL) = (reason IS NULL) AND (rating IS NULL) = (rated_at IS NULL)),
    PRIMARY KEY (paper_id, topic_id)
);

CREATE INDEX abstract_triage_ratings_by_topic ON abstract_triage_ratings(topic_id, rating);

CREATE TABLE abstract_triage_shortlist (
    topic_id                TEXT NOT NULL REFERENCES topics(topic_id),
    paper_id                TEXT NOT NULL REFERENCES papers(paper_id),
    inclusion               TEXT NOT NULL CHECK (inclusion IN ('top', 'new_release', 'exploration')),
    fused_rank              INTEGER NOT NULL,
    topic_relevance_sha256  TEXT NOT NULL,
    first_shortlisted_at    TEXT NOT NULL,
    marked_at               TEXT NOT NULL,
    PRIMARY KEY (topic_id, paper_id)
);

CREATE INDEX abstract_triage_shortlist_by_paper ON abstract_triage_shortlist(paper_id);

CREATE TABLE abstract_triage_topic_runs (
    topic_id                TEXT NOT NULL PRIMARY KEY REFERENCES topics(topic_id),
    marked_at               TEXT NOT NULL,
    pool_size               INTEGER NOT NULL,
    shortlist_size          INTEGER NOT NULL,
    new_release_count       INTEGER NOT NULL,
    exploration_count       INTEGER NOT NULL,
    empty_slots             INTEGER NOT NULL,
    fell_back               INTEGER NOT NULL CHECK (fell_back IN (0, 1)),
    slots_awaiting_ratings  INTEGER NOT NULL DEFAULT 0,
    last_fallback_at        TEXT
);

CREATE TABLE title_only_notes (
    paper_id           TEXT NOT NULL PRIMARY KEY REFERENCES papers(paper_id),
    topic_id           TEXT REFERENCES topics(topic_id),
    note_reason        TEXT NOT NULL CHECK (note_reason IN ('no_text_to_read', 'text_did_not_arrive')),
    fused_score        REAL,
    rank_in_topic      INTEGER,
    pool_size          INTEGER,
    triage_rating      INTEGER CHECK (triage_rating IS NULL OR triage_rating BETWEEN 0 AND 4),
    explanation_json   TEXT NOT NULL DEFAULT '{}',
    noted_at           TEXT NOT NULL
);

CREATE INDEX title_only_notes_by_time ON title_only_notes(noted_at, topic_id);

CREATE TABLE reviews (
    review_id           TEXT NOT NULL PRIMARY KEY,
    paper_id            TEXT NOT NULL REFERENCES papers(paper_id),
    edition_id          TEXT NOT NULL REFERENCES paper_editions(edition_id),
    job_id              TEXT REFERENCES jobs(job_id),
    review_input_key    TEXT NOT NULL,
    source_text_sha256  TEXT NOT NULL,
    reading_generation  TEXT NOT NULL,
    coverage            TEXT NOT NULL CHECK (coverage IN ('full_text', 'partial_text', 'abstract_only')),
    review_json         TEXT NOT NULL
        CHECK (IFNULL(json_type(review_json, '$.method'), '') = 'object'),
    reading_record_json TEXT NOT NULL,
    role_name           TEXT NOT NULL,
    prompt_version      TEXT NOT NULL,
    model_identity      TEXT NOT NULL,
    backend_build        TEXT NOT NULL,
    completed_at        TEXT NOT NULL,
    UNIQUE (paper_id, review_input_key)
);

CREATE INDEX reviews_by_completion ON reviews(completed_at);

CREATE INDEX reviews_by_paper_and_text ON reviews(paper_id, source_text_sha256);

CREATE TABLE review_stage_results (
    paper_id             TEXT NOT NULL REFERENCES papers(paper_id),
    review_input_key     TEXT NOT NULL,
    reading_plan_sha256  TEXT NOT NULL,
    stage_key            TEXT NOT NULL,
    prompt_version       TEXT NOT NULL,
    role_name            TEXT NOT NULL,
    result_json          TEXT NOT NULL,
    model_identity       TEXT NOT NULL,
    backend_build         TEXT NOT NULL,
    job_id               TEXT,
    completed_at         TEXT NOT NULL,
    PRIMARY KEY (paper_id, review_input_key, reading_plan_sha256, stage_key, prompt_version)
);

CREATE TABLE review_evidence_passages (
    review_id     TEXT NOT NULL REFERENCES reviews(review_id),
    passage_id    TEXT NOT NULL,
    page_number   INTEGER,
    section_title TEXT NOT NULL,
    passage_text  TEXT NOT NULL,
    PRIMARY KEY (review_id, passage_id)
);

CREATE TABLE review_topic_assessments (
    review_id            TEXT NOT NULL REFERENCES reviews(review_id),
    topic_id             TEXT NOT NULL REFERENCES topics(topic_id),
    topic_profile_sha256 TEXT NOT NULL,
    topic_relevance_sha256 TEXT NOT NULL,
    reassessment         INTEGER NOT NULL DEFAULT 0 CHECK (reassessment IN (0, 1)),
    topic_score          INTEGER NOT NULL,
    score_scale          TEXT NOT NULL CHECK (score_scale = 'priority_0_to_100'),
    assessment_json      TEXT NOT NULL,
    role_name            TEXT NOT NULL,
    prompt_version       TEXT NOT NULL,
    assessed_at          TEXT NOT NULL,
    PRIMARY KEY (review_id, topic_id, topic_profile_sha256)
);

CREATE INDEX review_topic_assessments_by_topic ON review_topic_assessments(topic_id, topic_score);

CREATE TABLE comparisons (
    comparison_id         TEXT NOT NULL PRIMARY KEY,
    comparison_key        TEXT NOT NULL UNIQUE,
    topic_id              TEXT NOT NULL REFERENCES topics(topic_id),
    question_sha256       TEXT NOT NULL,
    lower_review_id       TEXT NOT NULL REFERENCES reviews(review_id),
    higher_review_id      TEXT NOT NULL REFERENCES reviews(review_id),
    comparison_json       TEXT NOT NULL,
    role_name             TEXT NOT NULL,
    prompt_version        TEXT NOT NULL,
    model_identity        TEXT NOT NULL,
    backend_build          TEXT NOT NULL,
    completed_at          TEXT NOT NULL,
    CHECK (lower_review_id < higher_review_id)
);

CREATE INDEX comparisons_by_lower_review ON comparisons(lower_review_id);

CREATE INDEX comparisons_by_higher_review ON comparisons(higher_review_id);

CREATE TABLE source_checkpoints (
    search_key                  TEXT NOT NULL PRIMARY KEY,
    source_name                 TEXT NOT NULL,
    topic_id                    TEXT REFERENCES topics(topic_id),
    query_json                  TEXT NOT NULL DEFAULT '{}',
    cursor                      TEXT,
    coverage_status             TEXT NOT NULL DEFAULT 'active'
        CHECK (coverage_status IN ('active', 'capped', 'exhausted', 'blocked')),
    stop_reason                 TEXT,
    candidates_admitted         INTEGER NOT NULL DEFAULT 0,
    candidate_budget            INTEGER,
    last_completed_interval_end TEXT,
    updated_at                  TEXT NOT NULL
);

CREATE TABLE discovery_route_runs (
    coverage_key      TEXT NOT NULL PRIMARY KEY,
    route_family      TEXT NOT NULL,
    topic_id          TEXT REFERENCES topics(topic_id),
    query_id          TEXT,
    run_started_at    TEXT NOT NULL,
    records_returned  INTEGER NOT NULL DEFAULT 0,
    new_records       INTEGER NOT NULL DEFAULT 0,
    outcome           TEXT NOT NULL CHECK (outcome IN ('ran', 'idle', 'blocked', 'off')),
    stop_reason       TEXT,
    left_out_json     TEXT NOT NULL DEFAULT '{}',
    updated_at        TEXT NOT NULL
);

CREATE INDEX discovery_route_runs_by_topic ON discovery_route_runs(topic_id);

CREATE TABLE outbound_requests (
    request_id        TEXT NOT NULL PRIMARY KEY,
    provider_name     TEXT NOT NULL,
    operation         TEXT NOT NULL,
    hop_number        INTEGER NOT NULL DEFAULT 0,
    method            TEXT NOT NULL,
    host              TEXT NOT NULL,
    path              TEXT NOT NULL,
    query_json        TEXT NOT NULL DEFAULT '[]',
    request_body      TEXT,
    outcome           TEXT NOT NULL,
    status_code       INTEGER,
    response_bytes    INTEGER,
    error_message     TEXT,
    started_at        TEXT NOT NULL,
    duration_seconds  REAL NOT NULL,
    estimated_cost    REAL,
    reported_cost     REAL
);

CREATE INDEX outbound_requests_by_provider_and_start ON outbound_requests(provider_name, started_at);

CREATE INDEX outbound_requests_by_start ON outbound_requests(started_at);

CREATE TABLE provider_request_budgets (
    provider_name                 TEXT NOT NULL,
    budget_date                   TEXT NOT NULL,
    requests_reserved             INTEGER NOT NULL DEFAULT 0,
    next_request_allowed_epoch    REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (provider_name, budget_date)
);

CREATE TABLE provider_operation_spacing (
    provider_name                 TEXT NOT NULL,
    operation                     TEXT NOT NULL,
    next_request_allowed_epoch    REAL NOT NULL,
    PRIMARY KEY (provider_name, operation)
);

CREATE TABLE provider_cost_spending (
    provider_name  TEXT NOT NULL,
    budget_date    TEXT NOT NULL,
    cost_pool      TEXT NOT NULL,
    cost_spent     REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (provider_name, budget_date, cost_pool)
);

CREATE TABLE citation_edges (
    citing_paper_id  TEXT NOT NULL REFERENCES papers(paper_id),
    cited_scheme     TEXT NOT NULL,
    cited_value      TEXT NOT NULL,
    cited_paper_id   TEXT REFERENCES papers(paper_id),
    provenance       TEXT NOT NULL,
    citation_context TEXT,
    recorded_at      TEXT NOT NULL,
    PRIMARY KEY (citing_paper_id, cited_scheme, cited_value, provenance)
);

CREATE INDEX citation_edges_by_cited_paper ON citation_edges(cited_paper_id);

CREATE INDEX citation_edges_by_cited_identifier ON citation_edges(cited_scheme, cited_value);

CREATE TABLE bibliography_identifiers (
    citing_paper_id     TEXT NOT NULL REFERENCES papers(paper_id),
    identifier_scheme   TEXT NOT NULL,
    identifier_value    TEXT NOT NULL,
    passage_id          TEXT NOT NULL,
    entry_excerpt       TEXT NOT NULL,
    confirmation_status TEXT NOT NULL
        CHECK (confirmation_status IN ('pending', 'confirmed', 'mismatch', 'not_found', 'refused')),
    confirmed_paper_id  TEXT REFERENCES papers(paper_id),
    checked_at          TEXT,
    recorded_at         TEXT NOT NULL,
    PRIMARY KEY (citing_paper_id, identifier_scheme, identifier_value)
);

CREATE INDEX bibliography_identifiers_by_identifier
    ON bibliography_identifiers(identifier_scheme, identifier_value);

CREATE TABLE reference_fetches (
    citing_paper_id               TEXT NOT NULL PRIMARY KEY REFERENCES papers(paper_id),
    parent_review_id              TEXT NOT NULL REFERENCES reviews(review_id),
    citation_hop_depth            INTEGER NOT NULL,
    fetch_status                  TEXT NOT NULL CHECK (fetch_status IN ('fetched', 'no_provider_record', 'blocked')),
    openalex_work_id              TEXT,
    referenced_work_count         INTEGER NOT NULL DEFAULT 0,
    catalogued_reference_count    INTEGER NOT NULL DEFAULT 0,
    bibliography_identifier_count INTEGER NOT NULL DEFAULT 0,
    attempts                      INTEGER NOT NULL DEFAULT 0,
    last_error                    TEXT,
    fetched_at                    TEXT,
    updated_at                    TEXT NOT NULL
);

CREATE TABLE reference_list_fetches (
    paper_id               TEXT NOT NULL PRIMARY KEY REFERENCES papers(paper_id),
    openalex_work_id       TEXT NOT NULL,
    fetch_status           TEXT NOT NULL CHECK (fetch_status IN ('fetched', 'not_returned', 'no_provider_record')),
    referenced_work_count  INTEGER NOT NULL DEFAULT 0,
    answers_without_record INTEGER NOT NULL DEFAULT 0,
    fetched_at             TEXT NOT NULL
);

CREATE TABLE core_reference_parents (
    topic_id     TEXT NOT NULL REFERENCES topics(topic_id),
    paper_id     TEXT NOT NULL REFERENCES papers(paper_id),
    parent_kind  TEXT NOT NULL CHECK (parent_kind IN ('candidate', 'seed')),
    parent_rank  INTEGER,
    chosen_at    TEXT NOT NULL,
    PRIMARY KEY (topic_id, paper_id)
);

CREATE INDEX core_reference_parents_by_paper ON core_reference_parents(paper_id);

CREATE TABLE core_reference_lookups (
    openalex_work_id  TEXT NOT NULL PRIMARY KEY,
    topic_id          TEXT NOT NULL REFERENCES topics(topic_id),
    citing_parents    INTEGER NOT NULL,
    looked_up_at      TEXT NOT NULL
);

CREATE INDEX core_reference_lookups_by_topic ON core_reference_lookups(topic_id);

CREATE TABLE reference_selection_runs (
    parent_review_id         TEXT NOT NULL PRIMARY KEY REFERENCES reviews(review_id),
    parent_paper_id          TEXT NOT NULL REFERENCES papers(paper_id),
    job_id                   TEXT,
    offered_candidate_count  INTEGER NOT NULL,
    offered_branch_count     INTEGER NOT NULL,
    research_output_json     TEXT NOT NULL,
    role_name                TEXT,
    prompt_version           TEXT,
    model_identity           TEXT,
    backend_build             TEXT,
    completed_at             TEXT NOT NULL
);

CREATE TABLE reference_selections (
    parent_review_id   TEXT NOT NULL REFERENCES reviews(review_id),
    cited_paper_id     TEXT NOT NULL REFERENCES papers(paper_id),
    parent_paper_id    TEXT NOT NULL REFERENCES papers(paper_id),
    citation_hop_depth INTEGER NOT NULL,
    role_in_parent     TEXT NOT NULL,
    importance         INTEGER NOT NULL,
    explanation        TEXT NOT NULL,
    admission_status   TEXT NOT NULL CHECK (admission_status IN ('admitted', 'waiting_daily_cap', 'skipped')),
    skip_reason        TEXT,
    selected_at        TEXT NOT NULL,
    admitted_at        TEXT,
    PRIMARY KEY (parent_review_id, cited_paper_id)
);

CREATE INDEX reference_selections_by_admission ON reference_selections(admission_status, admitted_at);

CREATE INDEX reference_selections_by_cited_paper ON reference_selections(cited_paper_id);

CREATE TABLE research_branches (
    branch_key              TEXT NOT NULL PRIMARY KEY,
    topic_id                TEXT NOT NULL REFERENCES topics(topic_id),
    query_id                TEXT NOT NULL,
    window_first_date       TEXT NOT NULL,
    window_last_date        TEXT NOT NULL,
    result_order            TEXT NOT NULL,
    parent_review_id        TEXT NOT NULL REFERENCES reviews(review_id),
    gap_statement           TEXT NOT NULL,
    branch_status           TEXT NOT NULL CHECK (branch_status IN ('requested', 'done', 'blocked')),
    returned_record_count   INTEGER NOT NULL DEFAULT 0,
    new_paper_count         INTEGER NOT NULL DEFAULT 0,
    returned_paper_ids_json TEXT NOT NULL DEFAULT '[]',
    stop_reason             TEXT,
    requested_at            TEXT NOT NULL,
    completed_at            TEXT
);

CREATE INDEX research_branches_by_request_time ON research_branches(requested_at);

CREATE TABLE model_calls (
    call_id               TEXT NOT NULL PRIMARY KEY,
    role_name             TEXT NOT NULL,
    prompt_version        TEXT NOT NULL,
    job_id                TEXT,
    model_name            TEXT NOT NULL DEFAULT 'default',
    backend               TEXT,
    hosted                INTEGER NOT NULL DEFAULT 0 CHECK (hosted IN (0, 1)),
    model_identity        TEXT,
    requested_model       TEXT,
    backend_build         TEXT,
    started_at            TEXT NOT NULL,
    duration_seconds      REAL NOT NULL,
    outcome               TEXT NOT NULL,
    input_tokens          INTEGER,
    output_tokens         INTEGER,
    cache_read_tokens     INTEGER,
    cache_write_tokens    INTEGER,
    cost_usd              REAL,
    refusal_category      TEXT,
    fallback_used         INTEGER NOT NULL DEFAULT 0 CHECK (fallback_used IN (0, 1)),
    fallback_category     TEXT,
    price_assumed         INTEGER NOT NULL DEFAULT 0 CHECK (price_assumed IN (0, 1)),
    prompt_seconds        REAL,
    generation_seconds    REAL,
    draft_tokens          INTEGER,
    draft_tokens_accepted INTEGER,
    error_message         TEXT,
    batch_request_id      TEXT,
    answer_text           TEXT
);

CREATE INDEX model_calls_by_start ON model_calls(started_at);

CREATE INDEX model_calls_hosted_by_start ON model_calls(hosted, started_at);

CREATE TABLE hosted_call_reservations (
    reservation_id    TEXT NOT NULL PRIMARY KEY,
    model_name        TEXT NOT NULL,
    role_name         TEXT NOT NULL,
    job_id            TEXT,
    reserved_at       TEXT NOT NULL,
    reserved_usd      REAL NOT NULL,
    state             TEXT NOT NULL CHECK (state IN ('running', 'unknown')),
    process_token     TEXT,
    note              TEXT
);

CREATE INDEX hosted_call_reservations_by_time ON hosted_call_reservations(reserved_at);

CREATE TABLE inference_reservations (
    reservation_name  TEXT NOT NULL PRIMARY KEY,
    purpose           TEXT NOT NULL,
    reserved_at       TEXT NOT NULL,
    reserved_until    TEXT NOT NULL
);

CREATE TABLE service_state (
    service              TEXT NOT NULL PRIMARY KEY,
    paused_until         TEXT,
    consecutive_failures INTEGER NOT NULL DEFAULT 0,
    last_error           TEXT,
    last_failure_at      TEXT,
    last_success_at      TEXT
);

CREATE TABLE reports (
    report_date          TEXT NOT NULL PRIMARY KEY,
    scheduled_cutoff_at  TEXT NOT NULL,
    cutoff_at            TEXT NOT NULL,
    published_early      INTEGER NOT NULL DEFAULT 0,
    status               TEXT NOT NULL CHECK (status IN ('writing', 'pending', 'published')),
    output_path          TEXT NOT NULL,
    snapshot_json        TEXT NOT NULL DEFAULT '{}',
    synthesis_status     TEXT CHECK (synthesis_status IN ('model', 'fallback', 'not_needed')),
    synthesis_json       TEXT,
    fallback_reason      TEXT,
    rendered_sha256      TEXT,
    rendered_bytes       BLOB,
    created_at           TEXT NOT NULL,
    published_at         TEXT,
    CHECK (status = 'writing' OR rendered_bytes IS NOT NULL)
);

CREATE TABLE report_items (
    report_date            TEXT NOT NULL REFERENCES reports(report_date),
    rank                   INTEGER NOT NULL,
    paper_id               TEXT NOT NULL REFERENCES papers(paper_id),
    review_id              TEXT NOT NULL REFERENCES reviews(review_id),
    entry_label            TEXT NOT NULL
        CHECK (entry_label IN ('new_release', 'older', 'reference', 'update', 'undated', 'reassessed')),
    reading_priority       INTEGER,
    best_topic_id          TEXT REFERENCES topics(topic_id),
    previous_review_id     TEXT REFERENCES reviews(review_id),
    previous_report_date   TEXT,
    revision_changes_json  TEXT NOT NULL DEFAULT '[]',
    PRIMARY KEY (report_date, rank),
    UNIQUE (report_date, paper_id)
);

CREATE INDEX report_items_by_paper ON report_items(paper_id);

CREATE TABLE activity_log (
    activity_id         TEXT NOT NULL PRIMARY KEY,
    parent_activity_id  TEXT,
    component           TEXT NOT NULL,
    step                TEXT NOT NULL,
    detail_json         TEXT NOT NULL DEFAULT '{}',
    process_id          INTEGER NOT NULL,
    process_token       TEXT,
    started_at          TEXT NOT NULL,
    finished_at         TEXT,
    outcome             TEXT,
    note                TEXT
);

CREATE INDEX activity_log_by_start ON activity_log(started_at);

CREATE INDEX activity_log_unfinished ON activity_log(finished_at) WHERE finished_at IS NULL;

CREATE INDEX activity_log_by_parent ON activity_log(parent_activity_id);

CREATE TABLE applied_operator_requests (
    request_uid     TEXT NOT NULL PRIMARY KEY,
    kind            TEXT NOT NULL,
    requested_by    TEXT NOT NULL,
    result_message  TEXT NOT NULL,
    applied_at      TEXT NOT NULL
);

CREATE TABLE ranking_evaluation_runs (
    run_id                TEXT NOT NULL PRIMARY KEY,
    run_at                TEXT NOT NULL,
    label_source          TEXT NOT NULL,
    label_source_detail   TEXT NOT NULL,
    embedder_identity     TEXT NOT NULL,
    settings_fingerprint  TEXT NOT NULL,
    cutoffs_json          TEXT NOT NULL,
    relevance_threshold   REAL NOT NULL,
    topic_count           INTEGER NOT NULL,
    result_json           TEXT NOT NULL
);

CREATE INDEX ranking_evaluation_runs_by_time ON ranking_evaluation_runs(label_source, run_at);

CREATE TABLE ranking_evaluation_scores (
    run_id              TEXT NOT NULL REFERENCES ranking_evaluation_runs(run_id),
    configuration_name  TEXT NOT NULL,
    metric_name         TEXT NOT NULL,
    metric_value        REAL NOT NULL,
    PRIMARY KEY (run_id, configuration_name, metric_name)
);
