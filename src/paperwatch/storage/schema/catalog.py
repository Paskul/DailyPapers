"""Catalog tables: one row per work, its identifiers, its published editions, and what providers said about it.

`paper_aliases.provider` is an identifier scheme (doi, arxiv, openalex, or a provider name) and `provider_paper_id`
its normalized, version-free value; `link_kind` says how the paper holds it: its own (a record's own id, or the id it
was requested by), linked (stated by a provider's clustering of the work: confirmed), library (stated by the user's
library), claimed (typed by a submitter: confirms nothing), or disputed (claimed by records of two papers, confirmed
by neither); storage/catalog.py has the rules. The catalog never merges two papers on its own: similar records that might be the
same work are kept apart and listed in `paper_possible_matches`.
"""

from __future__ import annotations

STATEMENTS: tuple[str, ...] = (
    """
CREATE TABLE papers (
    paper_id              TEXT NOT NULL PRIMARY KEY,       -- internal id, used for note paths
    title                 TEXT NOT NULL,
    title_match_key       TEXT NOT NULL,                   -- normalized title; flags possible duplicates only
    authors_json          TEXT NOT NULL DEFAULT '[]',
    abstract              TEXT,                            -- NULL when the provider supplied none (title-only)
    first_published_date  TEXT,                            -- as reported by the provider (precision varies)
    latest_revision_date  TEXT,
    source_version        TEXT,                            -- e.g. arXiv 'v2'
    origin_route          TEXT NOT NULL,                   -- the discovery route that found it first
    discovered_at         TEXT NOT NULL,                   -- local discovery time (UTC)
    status                TEXT NOT NULL DEFAULT 'waiting_input'
        CHECK (status IN ('screened_out', 'waiting_input', 'queued', 'reviewing', 'complete', 'failed')),
    updated_at            TEXT NOT NULL,
    -- the kind of work (OpenAlex work-type vocabulary) and its language (ISO 639), as a provider stated them, and
    -- which provider; NULL when no provider said (paperwatch.core.work_kinds has the rule when providers disagree)
    work_type             TEXT CHECK (work_type IS NULL OR length(work_type) <= 40),
    work_type_provider    TEXT,
    language              TEXT CHECK (language IS NULL OR length(language) <= 3),
    language_provider     TEXT
)""",
    "CREATE INDEX papers_by_title_match_key ON papers(title_match_key)",
    # The daily budget of new metadata candidates counts papers by discovery time; the dashboard pages through papers
    # newest first (paper_id breaks ties, so a page cursor is exact).
    "CREATE INDEX papers_by_discovery_time ON papers(discovered_at, paper_id)",
    "CREATE INDEX papers_by_status_and_discovery_time ON papers(status, discovered_at, paper_id)",
    """
CREATE TABLE paper_aliases (                                -- each trusted identifier maps to exactly one paper
    provider          TEXT NOT NULL,                        -- identifier scheme: doi | arxiv | openalex | provider
    provider_paper_id TEXT NOT NULL,                        -- normalized, version-free value
    paper_id          TEXT NOT NULL REFERENCES papers(paper_id),
    asserted_by_route TEXT NOT NULL,                        -- discovery route whose record supplied this id
    first_seen_at     TEXT NOT NULL,
    link_kind         TEXT NOT NULL DEFAULT 'own'           -- own | linked | library | claimed | disputed
        CHECK (link_kind IN ('own', 'linked', 'library', 'claimed', 'disputed')),
    PRIMARY KEY (provider, provider_paper_id)
)""",
    "CREATE INDEX paper_aliases_by_paper ON paper_aliases(paper_id)",
    """
CREATE TABLE paper_discoveries (                            -- every route that found a paper, first time per route
    paper_id                  TEXT NOT NULL REFERENCES papers(paper_id),
    route                     TEXT NOT NULL,
    discovered_at             TEXT NOT NULL,
    announcement_kind         TEXT,                         -- arXiv: new | cross_list | revision
    reported_publication_date TEXT,                         -- as reported; its length is its precision
    reported_rank             INTEGER,                      -- 1-based position in a relevance-ordered result list
    PRIMARY KEY (paper_id, route)
)""",
    """
CREATE TABLE paper_citation_counts (                        -- how many works cite a paper, per counting provider
    paper_id        TEXT NOT NULL REFERENCES papers(paper_id),
    counted_by      TEXT NOT NULL,                          -- provider whose index gave the count: openalex | ...
    citation_count  INTEGER NOT NULL CHECK (citation_count >= 0),
    reported_route  TEXT NOT NULL,                          -- discovery route of the record that carried it
    reported_at     TEXT NOT NULL,                          -- the latest report wins
    PRIMARY KEY (paper_id, counted_by)
)""",
    """
CREATE TABLE paper_editions (                               -- one row per distinct published version of a work
    edition_id         TEXT NOT NULL PRIMARY KEY,           -- internal id
    paper_id           TEXT NOT NULL REFERENCES papers(paper_id),
    edition_key        TEXT NOT NULL UNIQUE,                -- e.g. 'arxiv:2401.01234@v2', 'doi:10.1109/x'
    version_label      TEXT,                                -- 'v2'; NULL when the provider has no versions
    version_number     INTEGER,                             -- 2 for 'v2'; used to find the latest revision
    title              TEXT NOT NULL,                       -- text snapshot as this edition's provider gave it
    authors_json       TEXT NOT NULL DEFAULT '[]',
    abstract           TEXT,
    published_date     TEXT,
    announcement_kind  TEXT,                                -- how this edition was first announced
    first_seen_route   TEXT NOT NULL,
    first_seen_at      TEXT NOT NULL,
    abstract_added_at  TEXT,                                -- set when a title-only edition later got its abstract
    stated_identifiers_json TEXT NOT NULL DEFAULT '[]',     -- version-free ids the record stated: own, then links
    withdrawn_at       TEXT                                 -- its arXiv submission was withdrawn: no longer read
)""",
    "CREATE INDEX paper_editions_by_paper ON paper_editions(paper_id, first_seen_at)",
    """
CREATE TABLE paper_withdrawals (                            -- a provider reported the work withdrawn or retracted
    paper_id                 TEXT NOT NULL PRIMARY KEY REFERENCES papers(paper_id),
    notice_kind              TEXT NOT NULL CHECK (notice_kind IN ('withdrawn', 'retracted')),
    reported_by_route        TEXT NOT NULL,
    evidence                 TEXT,                          -- short provider text that carried the notice
    detected_at              TEXT NOT NULL,
    correction_report_date   TEXT                           -- report that announced the correction
)""",
    """
CREATE TABLE paper_possible_matches (                       -- similar records the catalog refused to merge
    first_paper_id   TEXT NOT NULL REFERENCES papers(paper_id),
    second_paper_id  TEXT NOT NULL REFERENCES papers(paper_id),
    match_reason     TEXT NOT NULL,                         -- kinds: storage/possible_matches.py
    evidence_json    TEXT NOT NULL DEFAULT '{}',
    detected_at      TEXT NOT NULL,
    resolution       TEXT NOT NULL DEFAULT 'unresolved'
        CHECK (resolution IN ('unresolved', 'same_work', 'different_works')),
    PRIMARY KEY (first_paper_id, second_paper_id),
    CHECK (first_paper_id < second_paper_id)
)""",
)
