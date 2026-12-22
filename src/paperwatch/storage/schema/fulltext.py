"""Full text acquired for an edition: where the source file came from, and the state of its extraction.

The files themselves live in the source cache (`state/cache/sources/<edition_id>/`); this table names them by
internal ids and hashes only.
"""

from __future__ import annotations

STATEMENTS: tuple[str, ...] = (
    """
CREATE TABLE edition_source_texts (                         -- full text acquired for one edition
    edition_id                TEXT NOT NULL PRIMARY KEY REFERENCES paper_editions(edition_id),
    paper_id                  TEXT NOT NULL REFERENCES papers(paper_id),
    acquisition_status        TEXT NOT NULL CHECK (acquisition_status IN ('acquired', 'unavailable', 'failed')),
    text_route                TEXT,                         -- local_file | arxiv_html | arxiv_pdf | openalex_content
    source_file_name          TEXT,                         -- inside state/cache/sources/<edition_id>/
    source_sha256             TEXT,
    content_type              TEXT,
    source_bytes              INTEGER,
    extraction_status         TEXT NOT NULL DEFAULT 'pending'
        CHECK (extraction_status IN ('pending', 'extracted', 'failed', 'not_configured')),
    extracted_text_file_name  TEXT,                         -- inside the same cache directory
    extracted_text_sha256     TEXT,
    normalized_text_sha256    TEXT,                         -- the full-text reading identity; NULL until extracted
    extracted_text_characters INTEGER,                      -- whether the text is long enough to read
    extractor_image           TEXT,
    attempts                  INTEGER NOT NULL DEFAULT 0,
    last_error                TEXT,
    acquired_at               TEXT,                         -- set once, when the bytes were stored
    downloaded_from_network   INTEGER NOT NULL DEFAULT 0,   -- 1 if it used the daily source-text budget
    updated_at                TEXT NOT NULL
)""",
    "CREATE INDEX edition_source_texts_by_paper ON edition_source_texts(paper_id)",
    "CREATE INDEX edition_source_texts_by_acquisition ON edition_source_texts(acquired_at)",
)
