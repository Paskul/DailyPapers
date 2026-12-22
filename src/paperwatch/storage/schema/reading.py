"""Reading tables: reviews, the steps of a reading, the passages a review cites, topic assessments, and comparisons.

A review is immutable once written and is identified by what the model read (`review_input_key`). Topic assessments
are kept apart from the review, so a changed topic question or seed set gets a new assessment of the same reading.
"""

from __future__ import annotations

STATEMENTS: tuple[str, ...] = (
    """
CREATE TABLE reviews (                                      -- immutable once written
    review_id           TEXT NOT NULL PRIMARY KEY,
    paper_id            TEXT NOT NULL REFERENCES papers(paper_id),
    edition_id          TEXT NOT NULL REFERENCES paper_editions(edition_id),
    job_id              TEXT REFERENCES jobs(job_id),
    review_input_key    TEXT NOT NULL,                      -- fingerprint of exactly what the model read
    source_text_sha256  TEXT NOT NULL,                      -- normalized hash of the text that was read
    reading_generation  TEXT NOT NULL,                      -- 'initial', or 'g_...' for an operator's reread
    coverage            TEXT NOT NULL CHECK (coverage IN ('full_text', 'partial_text', 'abstract_only')),
    review_json         TEXT NOT NULL                       -- validated reviewer output: an evidence review, whose
        CHECK (IFNULL(json_type(review_json, '$.method'), '') = 'object'),  -- fields are statements with evidence
    reading_record_json TEXT NOT NULL,                      -- sections read and not read, why coverage is partial,
                                                            -- parser recovery
    role_name           TEXT NOT NULL,
    prompt_version      TEXT NOT NULL,
    model_identity      TEXT NOT NULL,
    backend_build        TEXT NOT NULL,
    completed_at        TEXT NOT NULL,
    UNIQUE (paper_id, review_input_key)
)""",
    "CREATE INDEX reviews_by_completion ON reviews(completed_at)",
    "CREATE INDEX reviews_by_paper_and_text ON reviews(paper_id, source_text_sha256)",
    # Expiry deletes editions (storage.candidate_retention), and SQLite then looks for the reviews of each.
    "CREATE INDEX reviews_by_edition ON reviews(edition_id)",
    # One validated result per step of a reading (each section, then the synthesis), so a reading interrupted by a
    # timeout resumes instead of restarting a long paper. Results of different reading plans are never mixed.
    """
CREATE TABLE review_stage_results (
    paper_id             TEXT NOT NULL REFERENCES papers(paper_id),
    review_input_key     TEXT NOT NULL,
    reading_plan_sha256  TEXT NOT NULL,                     -- section boundaries + limits
    stage_key            TEXT NOT NULL,                     -- 'section:003' | 'synthesis'
    prompt_version       TEXT NOT NULL,
    role_name            TEXT NOT NULL,
    result_json          TEXT NOT NULL,                     -- validated role output
    model_identity       TEXT NOT NULL,
    backend_build         TEXT NOT NULL,
    job_id               TEXT,
    completed_at         TEXT NOT NULL,
    PRIMARY KEY (paper_id, review_input_key, reading_plan_sha256, stage_key, prompt_version)
)""",
    # The passages a review cites, copied out of the source cache so the evidence survives when downloads are pruned.
    """
CREATE TABLE review_evidence_passages (
    review_id     TEXT NOT NULL REFERENCES reviews(review_id),
    passage_id    TEXT NOT NULL,                            -- A1.. abstract, T1 title, P1.. extracted text
    page_number   INTEGER,
    section_title TEXT NOT NULL,
    passage_text  TEXT NOT NULL,                            -- untrusted; escaped when rendered
    PRIMARY KEY (review_id, passage_id)
)""",
    """
CREATE TABLE review_topic_assessments (                     -- how well one reading answers one topic's question
    review_id            TEXT NOT NULL REFERENCES reviews(review_id),
    topic_id             TEXT NOT NULL REFERENCES topics(topic_id),
    topic_profile_sha256 TEXT NOT NULL,                     -- the topic profile the assessment was made against
    topic_relevance_sha256 TEXT NOT NULL,                   -- the topic definition (relevance hash) it answers
    reassessment         INTEGER NOT NULL DEFAULT 0 CHECK (reassessment IN (0, 1)),  -- 1: of a saved reading
    topic_score          INTEGER NOT NULL,
    score_scale          TEXT NOT NULL CHECK (score_scale = 'priority_0_to_100'),  -- the rubric's 0-100 priority
    assessment_json      TEXT NOT NULL,                     -- ratings, rationale, matched seed ids
    role_name            TEXT NOT NULL,
    prompt_version       TEXT NOT NULL,
    assessed_at          TEXT NOT NULL,
    PRIMARY KEY (review_id, topic_id, topic_profile_sha256)
)""",
    "CREATE INDEX review_topic_assessments_by_topic ON review_topic_assessments(topic_id, topic_score)",
    """
CREATE TABLE comparisons (                                  -- one per question and unordered pair of reviews
    comparison_id         TEXT NOT NULL PRIMARY KEY,
    comparison_key        TEXT NOT NULL UNIQUE,             -- topic + question hash + sorted pair of review ids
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
)""",
    "CREATE INDEX comparisons_by_lower_review ON comparisons(lower_review_id)",
    "CREATE INDEX comparisons_by_higher_review ON comparisons(higher_review_id)",
)
