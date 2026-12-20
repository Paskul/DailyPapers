"""Topic tables: the research topics, every revision of each, their public search phrases, and example papers.

The database is the source of truth for topics. A topic is never deleted: archiving keeps it, with everything that
refers to it, as history. Every table that names a topic stores the internal `topic_id`; the user's `topic_key` is
only for people and may be reused once the topic that held it is archived.
"""

from __future__ import annotations

STATEMENTS: tuple[str, ...] = (
    """
CREATE TABLE topics (                                       -- one research interest
    topic_id          TEXT NOT NULL PRIMARY KEY,            -- 'tpc_' + random hex; never reused, never shown as name
    topic_key         TEXT NOT NULL,                        -- the short name the user chose
    status            TEXT NOT NULL CHECK (status IN ('active', 'paused', 'archived')),
    priority          REAL NOT NULL DEFAULT 1.0 CHECK (priority > 0),  -- share of reading slots and search budget
    expires_on        TEXT,                                 -- YYYY-MM-DD; the day after it the topic pauses itself
    current_revision  INTEGER NOT NULL,
    replaces_topic_id TEXT REFERENCES topics(topic_id),     -- the archived topic this one took over from
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL,
    archived_at       TEXT
)""",
    # A key names at most one topic that is not archived; archived topics keep their key as history.
    "CREATE UNIQUE INDEX topics_key_while_not_archived ON topics(topic_key) WHERE status != 'archived'",
    """
CREATE TABLE topic_revisions (                              -- one row per change of a topic; never updated
    topic_id                TEXT NOT NULL REFERENCES topics(topic_id),
    revision                INTEGER NOT NULL,               -- 1, 2, ...
    question                TEXT NOT NULL DEFAULT '',       -- PRIVATE; never sent to a paper provider
    arxiv_categories_json   TEXT NOT NULL DEFAULT '[]',
    zotero_collections_json TEXT NOT NULL DEFAULT '[]',
    csl_json_files_json     TEXT NOT NULL DEFAULT '[]',
    relevance_sha256        TEXT NOT NULL,                  -- of the question and seed sources of this revision
    change_note             TEXT NOT NULL,                  -- what changed and why, for people
    created_at              TEXT NOT NULL,
    created_by              TEXT NOT NULL,                  -- 'cli' | 'file' | 'pipeline' | 'dashboard:<login>'
    PRIMARY KEY (topic_id, revision)
)""",
    """
CREATE TABLE topic_queries (                                -- public search phrases; only 'approved' ones are sent
    query_id                TEXT NOT NULL PRIMARY KEY,      -- 'tqp_' + random hex
    topic_id                TEXT NOT NULL REFERENCES topics(topic_id),
    phrase                  TEXT NOT NULL,                  -- whitespace-collapsed, as approved
    origin                  TEXT NOT NULL CHECK (origin IN ('operator', 'suggested')),
    status                  TEXT NOT NULL CHECK (status IN ('proposed', 'approved', 'rejected', 'retired')),
    suggestion_reason       TEXT,                           -- why it was suggested (suggested phrases only)
    suggested_from_paper_id TEXT REFERENCES papers(paper_id),
    created_at              TEXT NOT NULL,
    decided_at              TEXT,                           -- last change of status
    decided_by              TEXT,
    UNIQUE (topic_id, phrase)
)""",
    "CREATE INDEX topic_queries_by_status ON topic_queries(status, topic_id)",
    """
CREATE TABLE topic_seed_papers (                            -- PRIVATE example papers the user names for a topic
    topic_id    TEXT NOT NULL REFERENCES topics(topic_id),
    identifier  TEXT NOT NULL,                              -- 'arxiv:2401.01234' or 'doi:10.1/x', version-free
    added_at    TEXT NOT NULL,
    added_by    TEXT NOT NULL,
    PRIMARY KEY (topic_id, identifier)
)""",
)
