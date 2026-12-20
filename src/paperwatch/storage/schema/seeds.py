"""Seed tables: which catalog papers a Zotero or CSL JSON library holds, and each seed's last synced metadata.

A seed's metadata is cached apart from the catalog paper it maps to: the catalog never rewrites a title, while a seed
follows the library. The sync cursor of each seed source is a row in `source_checkpoints`.
"""

from __future__ import annotations

STATEMENTS: tuple[str, ...] = (
    """
CREATE TABLE paper_seed_memberships (                       -- a paper is in a seed library or collection
    paper_id            TEXT NOT NULL REFERENCES papers(paper_id),
    seed_source         TEXT NOT NULL,                      -- 'zotero' | 'csl_json'
    seed_item_key       TEXT NOT NULL,                      -- Zotero item key or export id
    seed_collection_key TEXT NOT NULL DEFAULT '',           -- '' for a whole library
    first_seen_at       TEXT NOT NULL,
    removed_at          TEXT,                               -- set when the item leaves the library or collection
    PRIMARY KEY (seed_source, seed_item_key, seed_collection_key)
)""",
    "CREATE INDEX paper_seed_memberships_by_paper ON paper_seed_memberships(paper_id)",
    """CREATE INDEX paper_seed_memberships_by_collection
    ON paper_seed_memberships(seed_source, seed_collection_key, removed_at)""",
    """
CREATE TABLE seed_items (                                   -- last successfully synced metadata of each seed
    seed_source         TEXT NOT NULL CHECK (seed_source IN ('zotero', 'csl_json')),
    seed_item_key       TEXT NOT NULL,                      -- Zotero item key, or '<csl file key>#<CSL id>'
    paper_id            TEXT NOT NULL REFERENCES papers(paper_id),
    item_type           TEXT NOT NULL,
    item_version        INTEGER,                            -- Zotero item version; NULL for CSL JSON
    title               TEXT NOT NULL,
    authors_json        TEXT NOT NULL DEFAULT '[]',
    abstract            TEXT,                               -- NULL: title-only seed (a recorded limitation)
    publication_year    INTEGER,
    identifiers_json    TEXT NOT NULL DEFAULT '[]',         -- ["doi:...", "arxiv:..."] as the library states them
    matching_text_kind  TEXT NOT NULL CHECK (matching_text_kind IN ('title_and_abstract', 'title_only')),
    metadata_sha256     TEXT NOT NULL,                      -- changes the topic profile hash when it changes
    first_seen_at       TEXT NOT NULL,
    last_synced_at      TEXT NOT NULL,
    PRIMARY KEY (seed_source, seed_item_key)
)""",
    "CREATE INDEX seed_items_by_paper ON seed_items(paper_id)",
)
