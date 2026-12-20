"""A paper's extracted full text from the source cache, verified, and its passages (shared by collector and worker).

`load_verified_extracted_text` reads the cached text a reading was queued under and checks it against the stored
fingerprint (the review packet uses it). `load_extracted_text_passages` rebuilds the passages to find bibliography
identifiers (collector) and citation contexts (worker); it returns None when the paper has no usable extracted text,
or when the cached file is gone or altered (the caller then works without the bibliography). Only text the collector
already extracted is used; nothing is downloaded.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from paperwatch.config import ExtractorSettings, ReadingSettings
from paperwatch.core.errors import SourceInputError
from paperwatch.core.review_inputs import (
    TEXT_KIND_EXTRACTED_TEXT,
    ReadingInputIdentity,
    fingerprint_extracted_reading_text,
)
from paperwatch.pipeline.fulltext.passages import Passage, SectionKind, segment_extracted_text
from paperwatch.pipeline.fulltext.sandboxed_extractor import BYTES_PER_MEGABYTE
from paperwatch.storage.reading_queue import select_reading_input
from paperwatch.storage.source_cache import cached_edition_directory

EXTRACTED_TEXT_FILE_NAME_PATTERN = re.compile(r"^[0-9a-f]{32}\.txt$")


class ExtractedTextUnavailable(SourceInputError):
    """The cached extracted text is missing, unreadable, or no longer matches the fingerprint it was queued under."""


@dataclass(frozen=True)
class ExtractedTextSettings:
    """Where extracted text is cached, the largest text the extractor may have written (extractor section), and how
    the text is cut into passages (reading section)."""

    source_cache_dir: Path
    extractor: ExtractorSettings
    reading: ReadingSettings


def load_verified_extracted_text(text_settings: ExtractedTextSettings, reading_input: ReadingInputIdentity) -> str:
    file_name = reading_input.extracted_text_file_name or ""
    if not EXTRACTED_TEXT_FILE_NAME_PATTERN.match(file_name):
        raise ExtractedTextUnavailable(f"edition {reading_input.edition_id}: '{file_name}' is not a cached text name")
    text_path: Path = cached_edition_directory(text_settings.source_cache_dir, reading_input.edition_id) / file_name
    if text_path.is_symlink() or not text_path.is_file():
        raise ExtractedTextUnavailable(
            f"extracted text of edition {reading_input.edition_id} is missing from the source cache"
        )
    maximum_bytes = text_settings.extractor.max_output_megabytes * BYTES_PER_MEGABYTE
    if text_path.stat().st_size > maximum_bytes:
        raise ExtractedTextUnavailable(
            f"extracted text of edition {reading_input.edition_id} exceeds extractor.max_output_megabytes"
        )
    try:
        extracted_text = text_path.read_text(encoding="utf-8", errors="replace")
    except OSError as read_error:
        raise ExtractedTextUnavailable(
            f"cannot read the extracted text of edition {reading_input.edition_id}: {read_error}"
        ) from None
    if fingerprint_extracted_reading_text(extracted_text) != reading_input.source_text_sha256:
        raise ExtractedTextUnavailable(
            f"extracted text of edition {reading_input.edition_id} no longer matches its stored fingerprint"
        )
    return extracted_text


def load_extracted_text_passages(
    connection: sqlite3.Connection, text_settings: ExtractedTextSettings, paper_id: str
) -> tuple[Passage, ...] | None:
    reading_input = select_reading_input(connection, paper_id)
    if reading_input is None or reading_input.text_kind != TEXT_KIND_EXTRACTED_TEXT:
        return None
    try:
        extracted_text = load_verified_extracted_text(text_settings, reading_input)
    except ExtractedTextUnavailable:
        return None
    return segment_extracted_text(
        extracted_text,
        passage_max_characters=text_settings.reading.passage_max_characters,
        passage_min_characters=text_settings.reading.passage_min_characters,
    )


def bibliography_passages(passages: tuple[Passage, ...]) -> list[Passage]:
    return [passage for passage in passages if passage.section_kind == SectionKind.REFERENCES]


def body_passages(passages: tuple[Passage, ...]) -> list[Passage]:
    """Passages that can cite something: everything but the bibliography and acknowledgments."""
    return [
        passage
        for passage in passages
        if passage.section_kind not in (SectionKind.REFERENCES, SectionKind.ACKNOWLEDGMENTS)
    ]
