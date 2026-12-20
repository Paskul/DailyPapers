"""Build the edition-specific packet the reviewer reads, from a ReadingInputIdentity.

    abstract input        passages A1.., one reading section, coverage abstract_only (an edition without an abstract
                          is refused: a title alone is never read)
    extracted-text input  the cached text file is read and verified against the stored normalized fingerprint, cut
                          into passages P1.., and planned into bounded reading sections (full_text or partial_text)

The worker never downloads anything: the collector stored the text in state/cache/sources/<edition id>/
during collection. If that file is missing, no longer matches its fingerprint, or holds no readable passage,
paperwatch.pipeline.fulltext.paper_text.ExtractedTextUnavailable is raised; the worker then marks the text failed
and queues the abstract reading instead.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from paperwatch.core.errors import SourceInputError
from paperwatch.core.review_inputs import (
    TEXT_KIND_ABSTRACT,
    ReadingInputIdentity,
    fingerprint_abstract_reading_text,
)
from paperwatch.pipeline.fulltext.paper_text import (
    ExtractedTextSettings,
    ExtractedTextUnavailable,
    load_verified_extracted_text,
)
from paperwatch.pipeline.fulltext.parser_recovery import ParserRecoveryAssessment, assess_parser_recovery
from paperwatch.pipeline.fulltext.passages import Passage, build_abstract_passages, segment_extracted_text
from paperwatch.pipeline.reading.reading_plan import (
    ReadingCapacity,
    ReadingPlan,
    plan_abstract_reading,
    plan_full_text_reading,
)
from paperwatch.storage.catalog import load_edition


@dataclass(frozen=True)
class ReviewPacket:
    paper_id: str
    reading_input: ReadingInputIdentity
    orientation: dict[str, Any]  # title, authors, abstract, first_published_date, version (untrusted)
    passages: tuple[Passage, ...]
    reading_plan: ReadingPlan
    parser_recovery: ParserRecoveryAssessment | None  # None for an abstract reading

    @property
    def review_input_key(self) -> str:
        return self.reading_input.review_input_key

    @property
    def edition_id(self) -> str:
        return self.reading_input.edition_id

    @property
    def coverage(self) -> str:
        return self.reading_plan.coverage

    @property
    def passage_by_id(self) -> dict[str, Passage]:
        return {passage.passage_id: passage for passage in self.passages}

    def citable_passage_texts(self) -> dict[str, str]:
        """{passage id: text} of every passage the plan reads: what any answer may cite."""
        read_passage_ids = self.reading_plan.read_passage_ids
        return {passage.passage_id: passage.text for passage in self.passages if passage.passage_id in read_passage_ids}


def build_review_packet(
    connection: sqlite3.Connection,
    text_settings: ExtractedTextSettings,
    paper_id: str,
    reading_input: ReadingInputIdentity,
    reading_capacity: ReadingCapacity | None = None,
) -> ReviewPacket:
    """The passages and reading plan of the text the job was queued for. `text_settings.reading` sizes both, within
    what the reading models can take (`reading_capacity`)."""
    edition_row = load_edition(connection, reading_input.edition_id)
    orientation = {
        "title": edition_row.title,
        "authors": json.loads(edition_row.authors_json),
        "abstract": edition_row.abstract or "(no abstract available: title-only record)",
        "first_published_date": edition_row.published_date,
        "version": edition_row.version_label,
    }
    if reading_input.text_kind == TEXT_KIND_ABSTRACT:
        if (
            fingerprint_abstract_reading_text(edition_row.title, edition_row.abstract)
            != reading_input.source_text_sha256
        ):
            raise SourceInputError(f"edition {reading_input.edition_id} no longer has the text this job was queued for")
        if not (edition_row.abstract and edition_row.abstract.strip()):
            # A bare title is never read (paperwatch.storage.reading_queue refuses to queue it). A job queued before
            # that rule fails here instead of spending a model call on one passage of a few words.
            raise SourceInputError(
                f"edition {reading_input.edition_id} has no abstract and no full text: a reading of the title alone "
                "is not made"
            )
        passages = build_abstract_passages(edition_row.title, edition_row.abstract)
        return ReviewPacket(paper_id, reading_input, orientation, passages, plan_abstract_reading(passages), None)

    extracted_text = load_verified_extracted_text(text_settings, reading_input)
    reading_settings = text_settings.reading
    passages = segment_extracted_text(
        extracted_text,
        passage_max_characters=reading_settings.passage_max_characters,
        passage_min_characters=reading_settings.passage_min_characters,
    )
    reading_plan = plan_full_text_reading(
        passages,
        section_max_characters=reading_settings.section_max_characters,
        max_sections_per_paper=reading_settings.max_sections_per_paper,
        capacity=reading_capacity,
    )
    if not reading_plan.sections_to_read:
        # Nothing a model could read (only references, or no text at all): the worker records why and reads the
        # next best input instead, without a model call.
        raise ExtractedTextUnavailable(
            f"the extracted text of edition {reading_input.edition_id} holds no readable passages"
        )
    return ReviewPacket(
        paper_id, reading_input, orientation, passages, reading_plan, assess_parser_recovery(extracted_text)
    )
