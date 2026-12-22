"""Which papers without an abstract have a text to read: decided before promotion, from what is already known.

A reading needs text; a title alone is never read (paperwatch.storage.reading_queue refuses to queue it). Promotion
therefore asks, for each candidate without an abstract, whether a text can be read for it, and notes the paper
instead of promoting it when none can (paperwatch.pipeline.screening.title_only_notes). The app builds the question
from this module and hands it to promotion, so screening needs nothing of the fulltext stage. A paper has a text to
read when any of these holds:
  * a usable full text was already extracted for one of its editions;
  * the sandboxed extractor can run (`describe_extractor_readiness`), and
      - a source file is already stored and waits for extraction, or
      - the local sources folder holds a file named by one of its identifiers (local_source_files.py);
  * it has an arXiv edition or an arXiv id, full-text downloads are allowed (`collection.daily_source_text_budget`
    above 0), and fewer than MAXIMUM_ACQUISITION_ATTEMPTS attempts to fetch its text have failed. arXiv's PDFs are
    open; without the extractor its HTML version is read, which few of its newer papers lack.
An OpenAlex content PDF does not count: OpenAlex has one for few of the works whose abstract it lacks, and nothing
in the catalog says which. Nothing here opens a network connection or reads a file; it lists the local folder only.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from paperwatch.config import CollectionSettings, ExtractorSettings
from paperwatch.core.scholarly_identifiers import ARXIV_SCHEME
from paperwatch.pipeline.fulltext.local_source_files import (
    LocalSourceFolder,
    file_stems_for_edition,
    file_stems_for_paper,
)
from paperwatch.pipeline.fulltext.sandboxed_extractor import describe_extractor_readiness
from paperwatch.pipeline.fulltext.source_text import MAXIMUM_ACQUISITION_ATTEMPTS
from paperwatch.storage.title_only_notes import PaperTextFacts, load_text_facts


@dataclass(frozen=True)
class TextProspects:
    """What this installation can do to get a paper's text now."""

    extractor_can_run: bool
    network_downloads_allowed: bool  # a download budget above 0 (the downloads themselves happen in `collect`)
    local_folder: LocalSourceFolder | None


def text_prospects_from_settings(
    collection_settings: CollectionSettings, extractor_settings: ExtractorSettings, local_sources_dir: Path
) -> TextProspects:
    return TextProspects(
        extractor_can_run=describe_extractor_readiness(extractor_settings).ready,
        network_downloads_allowed=collection_settings.daily_source_text_budget > 0,
        local_folder=LocalSourceFolder(local_sources_dir),
    )


def paper_has_text_to_read(facts: PaperTextFacts, prospects: TextProspects) -> bool:
    """The rule of the module docstring for one paper."""
    if facts.has_usable_extracted_text:
        return True
    if prospects.extractor_can_run and _has_a_file_to_extract(facts, prospects.local_folder):
        return True
    return (
        is_known_to_arxiv(facts)
        and prospects.network_downloads_allowed
        and facts.unsuccessful_attempts < MAXIMUM_ACQUISITION_ATTEMPTS
    )


def is_known_to_arxiv(facts: PaperTextFacts) -> bool:
    return any(key.startswith(f"{ARXIV_SCHEME}:") for key in facts.edition_keys) or any(
        scheme == ARXIV_SCHEME for scheme, _value in facts.aliases
    )


def _has_a_file_to_extract(facts: PaperTextFacts, local_folder: LocalSourceFolder | None) -> bool:
    if facts.has_acquired_text_to_extract:
        return True
    if local_folder is None or local_folder.is_empty:
        return False
    file_stems = [stem for edition_key in facts.edition_keys for stem in file_stems_for_edition(edition_key)]
    file_stems += file_stems_for_paper(list(facts.aliases))
    return local_folder.find(file_stems) is not None


def readable_text_finder(prospects: TextProspects) -> Callable[[sqlite3.Connection, Iterable[str]], frozenset[str]]:
    """A function that returns which of the given papers have a text to read under `prospects`."""

    def find_papers_with_text_to_read(connection: sqlite3.Connection, paper_ids: Iterable[str]) -> frozenset[str]:
        return frozenset(
            paper_id
            for paper_id, facts in load_text_facts(connection, paper_ids).items()
            if paper_has_text_to_read(facts, prospects)
        )

    return find_papers_with_text_to_read
