"""The text a stored review read, for the report's question "what did a newer version of the paper change?".

Reads the edition's abstract from the database, or the extracted text from the source cache. Nothing is downloaded.
"""

from __future__ import annotations

import sqlite3

from paperwatch.core.review_inputs import (
    COVERAGE_ABSTRACT_ONLY,
    INITIAL_READING_GENERATION,
    TEXT_KIND_EXTRACTED_TEXT,
    ReadingInputIdentity,
)
from paperwatch.core.text_normalization import build_screening_document_text
from paperwatch.pipeline.fulltext.paper_text import (
    ExtractedTextSettings,
    ExtractedTextUnavailable,
    load_verified_extracted_text,
)
from paperwatch.pipeline.reporting.report_selection import ReviewedTextReader
from paperwatch.storage.reviews import load_reviewed_text_source


def reviewed_text_reader(connection: sqlite3.Connection, text_settings: ExtractedTextSettings) -> ReviewedTextReader:
    """A function from a review id to exactly the text that review read, or None when it is not there any more (the
    cached file is gone, or the edition was extracted again with another result)."""

    def read_reviewed_text(review_id: str) -> str | None:
        source = load_reviewed_text_source(connection, review_id)
        if source.coverage == COVERAGE_ABSTRACT_ONLY:
            return build_screening_document_text(source.title, source.abstract)
        reading_input = ReadingInputIdentity(
            edition_id=source.edition_id,
            text_kind=TEXT_KIND_EXTRACTED_TEXT,
            source_text_sha256=source.source_text_sha256,
            reading_generation=INITIAL_READING_GENERATION,
            extracted_text_file_name=source.extracted_text_file_name,
        )
        try:
            return load_verified_extracted_text(text_settings, reading_input)
        except ExtractedTextUnavailable:
            return None

    return read_reviewed_text
