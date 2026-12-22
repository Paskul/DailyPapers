"""Screening tables: the embedding cache, each candidate's score per topic, the papers chosen for a reading, the
user's feedback on papers, the per-topic fits of the learned fusion, and the model's abstract triage (each topic's
short list and the ratings of the abstracts on it).

Scores of candidates that were not promoted, and of papers that were already read, are recomputed whenever the topic's
screening profile or the paper's text changes; `screening_input_sha256` says which inputs a stored score belongs to,
and `topic_relevance_sha256` which definition of the topic it is valid for. The pool-dependent signals and the fused
score are written each time promotion ranks the pool.
"""

from __future__ import annotations

STATEMENTS: tuple[str, ...] = (
    """
CREATE TABLE text_embeddings (                              -- one vector per (pinned model, exact model input)
    embedding_model_identity TEXT NOT NULL,                 -- e.g. 'onnx:bge-base-en-v1.5@<revision>:<file hash>'
    text_sha256              TEXT NOT NULL,                 -- of the exact model input, query instruction included
    dimensions               INTEGER NOT NULL,
    vector_float32           BLOB NOT NULL,                 -- little-endian float32, L2-normalized
    created_at               TEXT NOT NULL,
    PRIMARY KEY (embedding_model_identity, text_sha256)
)""",
    """
CREATE TABLE candidate_topic_scores (                       -- screening score of one candidate for one topic
    paper_id                TEXT NOT NULL REFERENCES papers(paper_id),
    topic_id                TEXT NOT NULL REFERENCES topics(topic_id),
    edition_id              TEXT NOT NULL REFERENCES paper_editions(edition_id),  -- the text that was scored
    unnormalized_score      REAL NOT NULL,                  -- raw weighted mean; promotion ranks each signal
                                                            -- within the topic's pool first (not stored)
    question_similarity     REAL,                           -- NULL when the signal is unavailable for the topic
    seed_similarity         REAL,                           -- mean of the closest seeds (up to 3)
    phrase_match_fraction   REAL,                           -- fraction of the topic's approved phrases found
    feedback_similarity     REAL,                           -- toward papers marked relevant (NULL: no feedback)
    -- Written when promotion ranks the topic's pool (they depend on the pool and the catalog, not only the text):
    lexical_relevance       REAL,                           -- BM25 within the pool / the pool's best
    discovery_evidence      REAL,                           -- independent routes and routes tied to the topic
    citation_prior          REAL,                           -- citation percentile among papers of similar age
    fused_score             REAL,                           -- THE score promotion orders the topic's candidates by
                                                            -- (0-1, relative to the pool); NULL when not in the pool
    fusion                  TEXT,                           -- the fusion that produced it: weighted | rrf | learned
    ranked_at               TEXT,                           -- when fused_score was written
    closest_seed_ids_json   TEXT NOT NULL DEFAULT '[]',
    matched_phrases_json    TEXT NOT NULL DEFAULT '[]',
    title_only              INTEGER NOT NULL DEFAULT 0,     -- 1: the candidate had no abstract (a limitation)
    screening_input_sha256  TEXT NOT NULL,                  -- text + topic profile + scoring settings + model
    topic_relevance_sha256  TEXT NOT NULL,                  -- the topic's relevance hash this score is valid for
    scored_at               TEXT NOT NULL,
    PRIMARY KEY (paper_id, topic_id)
)""",
    "CREATE INDEX candidate_topic_scores_by_topic ON candidate_topic_scores(topic_id, unnormalized_score DESC)",
    "CREATE INDEX candidate_topic_scores_by_fused_score ON candidate_topic_scores(topic_id, fused_score DESC)",
    # The dashboard's funnel of a day: candidates scored, and candidates in a ranked pool, between two moments.
    "CREATE INDEX candidate_topic_scores_by_scoring_time ON candidate_topic_scores(scored_at)",
    "CREATE INDEX candidate_topic_scores_by_ranking_time ON candidate_topic_scores(ranked_at)",
    # Expiry deletes editions (storage.candidate_retention), and SQLite then looks for the rows that refer to each.
    "CREATE INDEX candidate_topic_scores_by_edition ON candidate_topic_scores(edition_id)",
    # 'direct' is a promotion by an operator tool or a test; 'reference' is a cited work the research role chose.
    # Neither counts against screening's daily promotion limit.
    """
CREATE TABLE paper_promotions (                             -- this paper was chosen for a reading
    paper_id                 TEXT NOT NULL PRIMARY KEY REFERENCES papers(paper_id),
    promotion_reason         TEXT NOT NULL
        CHECK (promotion_reason IN ('new_release', 'topic_share', 'spare_slot', 'near_cutoff', 'direct', 'reference')),
    topic_id                 TEXT REFERENCES topics(topic_id),  -- the topic whose share or score selected it
    best_topic_id            TEXT REFERENCES topics(topic_id),
    screening_score          REAL,                          -- pool-normalized best-topic score (NULL if direct)
    unnormalized_score       REAL,                          -- the same topic's raw weighted mean
    normalization_pool_size  INTEGER,                       -- candidates the percentiles were taken over
    priority_class           INTEGER NOT NULL,              -- class the reading was queued in
    promoted_at              TEXT NOT NULL,
    fusion                   TEXT,                          -- the selecting topic's fusion (NULL if not screened)
    explanation_json         TEXT NOT NULL DEFAULT '{}'     -- why this paper: signals, weights, rank, redundancy
)""",
    "CREATE INDEX paper_promotions_by_time ON paper_promotions(promoted_at)",
    """
CREATE TABLE paper_feedback (                               -- the user's verdict on a paper; never updated
    feedback_id  INTEGER PRIMARY KEY,                       -- rows are never deleted: also the order of verdicts
    paper_id     TEXT NOT NULL REFERENCES papers(paper_id),
    topic_id     TEXT REFERENCES topics(topic_id),          -- NULL: the verdict holds for every topic
    verdict      TEXT NOT NULL CHECK (verdict IN ('relevant', 'not_relevant', 'seed')),
    note         TEXT,                                      -- the user's own words, for people only
    given_by     TEXT NOT NULL,                             -- 'cli' | 'dashboard:<login>' | ...
    given_at     TEXT NOT NULL,
    CHECK (verdict != 'seed' OR topic_id IS NOT NULL)       -- a seed belongs to one topic
)""",
    # The latest verdict per paper and topic counts.
    "CREATE INDEX paper_feedback_by_paper ON paper_feedback(paper_id, topic_id, given_at)",
    """
CREATE TABLE topic_fusion_fits (                            -- the learned fusion's latest fit for one topic
    topic_id             TEXT NOT NULL PRIMARY KEY REFERENCES topics(topic_id),
    labels_sha256        TEXT NOT NULL,                     -- the labels and settings fitted on; refit on change
    decision             TEXT NOT NULL CHECK (decision IN ('learned', 'weighted')),  -- what the topic ranks by
    decision_reason      TEXT NOT NULL,                     -- why, for people
    weights_json         TEXT NOT NULL,                     -- fitted weight per signal ({} when not fitted)
    relevant_labels      INTEGER NOT NULL,
    not_relevant_labels  INTEGER NOT NULL,
    weak_negatives       INTEGER NOT NULL,                  -- low-scoring, never promoted candidates (small weight)
    learned_quality      REAL,                              -- mean cross-validated ROC AUC of the fitted weights
    default_quality      REAL,                              -- the same for the default weights, on the same folds
    fitted_at            TEXT NOT NULL
)""",
    """
CREATE TABLE paper_promotion_exclusions (                   -- kept out of the ranking pools at the last promotion
    paper_id          TEXT NOT NULL PRIMARY KEY REFERENCES papers(paper_id),
    kind              TEXT NOT NULL,                        -- the rule (storage/promotion_exclusions.py), e.g. possible_copy
    reason            TEXT NOT NULL,                        -- for people: "possible copy of p_... (seed or example paper)"
    related_paper_id  TEXT REFERENCES papers(paper_id),     -- the paper it may be a copy of, if any
    recorded_at       TEXT NOT NULL
)""",
    # A rating is current only under the topic's present relevance hash and the role's present prompt version
    # (storage/abstract_triage_store.py); otherwise the paper counts as unrated and may be offered again.
    """
CREATE TABLE abstract_triage_ratings (                      -- the model's rating of one abstract for one topic
    paper_id                TEXT NOT NULL REFERENCES papers(paper_id),
    topic_id                TEXT NOT NULL REFERENCES topics(topic_id),
    topic_relevance_sha256  TEXT NOT NULL,                  -- the topic definition the rating (or offer) was for
    prompt_version          TEXT NOT NULL,                  -- of the abstract_triage role
    rating                  INTEGER CHECK (rating BETWEEN 0 AND 4),  -- NULL: offered, not rated (yet)
    reason                  TEXT CHECK (reason IS NULL OR length(reason) <= 300),  -- model text, untrusted
    model_name              TEXT,                           -- the configured model that answered
    model_identity          TEXT,                           -- what the backend reported
    job_id                  TEXT,
    rated_at                TEXT,
    unanswered_offers       INTEGER NOT NULL DEFAULT 0,     -- calls that offered it and got no usable rating
    last_offered_at         TEXT,
    CHECK ((rating IS NULL) = (reason IS NULL) AND (rating IS NULL) = (rated_at IS NULL)),
    PRIMARY KEY (paper_id, topic_id)
)""",
    "CREATE INDEX abstract_triage_ratings_by_topic ON abstract_triage_ratings(topic_id, rating)",
    """
CREATE TABLE abstract_triage_shortlist (                    -- the papers of a topic the model rates before reading
    topic_id                TEXT NOT NULL REFERENCES topics(topic_id),
    paper_id                TEXT NOT NULL REFERENCES papers(paper_id),
    inclusion               TEXT NOT NULL CHECK (inclusion IN ('top', 'new_release', 'exploration')),
    fused_rank              INTEGER NOT NULL,               -- 1 = the best fused score of the topic's pool
    topic_relevance_sha256  TEXT NOT NULL,
    first_shortlisted_at    TEXT NOT NULL,                  -- since when it is on the list (for this definition)
    marked_at               TEXT NOT NULL,                  -- the promotion run that marked the list
    PRIMARY KEY (topic_id, paper_id)
)""",
    "CREATE INDEX abstract_triage_shortlist_by_paper ON abstract_triage_shortlist(paper_id)",
    """
CREATE TABLE abstract_triage_topic_runs (                   -- the last promotion run's triage summary per topic
    topic_id                TEXT NOT NULL PRIMARY KEY REFERENCES topics(topic_id),
    marked_at               TEXT NOT NULL,
    pool_size               INTEGER NOT NULL,
    shortlist_size          INTEGER NOT NULL,               -- the 'top' part: multiple x the topic's daily slots
    new_release_count       INTEGER NOT NULL,
    exploration_count       INTEGER NOT NULL,
    empty_slots             INTEGER NOT NULL,               -- slots of the topic's share no rated paper could fill
    fell_back               INTEGER NOT NULL CHECK (fell_back IN (0, 1)),  -- promoted by fused order (model away)
    slots_awaiting_ratings  INTEGER NOT NULL DEFAULT 0,     -- share kept open for a follow-up pass (unrated papers)
    last_fallback_at        TEXT                            -- the latest run that fell back, kept across runs
)""",
    # A candidate without an abstract and without a text to read is never read on its title: when the selection
    # reaches it, it is noted instead (storage/title_only_notes.py). A noted paper stays out of the pools while it
    # still has nothing to read; an abstract or a readable text brings it back as an ordinary candidate.
    """
CREATE TABLE title_only_notes (                             -- relevant by title, not read: nothing to read
    paper_id           TEXT NOT NULL PRIMARY KEY REFERENCES papers(paper_id),
    topic_id           TEXT REFERENCES topics(topic_id),    -- the topic whose selection reached it
    note_reason        TEXT NOT NULL CHECK (note_reason IN ('no_text_to_read', 'text_did_not_arrive')),
    fused_score        REAL,                                -- the topic's fused score when noted
    rank_in_topic      INTEGER,                             -- 1 = best of the topic's pool when noted
    pool_size          INTEGER,
    triage_rating      INTEGER CHECK (triage_rating IS NULL OR triage_rating BETWEEN 0 AND 4),
    explanation_json   TEXT NOT NULL DEFAULT '{}',          -- why it ranked: signals, closest seed, phrases
    noted_at           TEXT NOT NULL
)""",
    "CREATE INDEX title_only_notes_by_time ON title_only_notes(noted_at, topic_id)",
)
