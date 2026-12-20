"""Parse Semantic Scholar recommendations (POST /recommendations/v1/papers/) into CollectedPaperRecords.

Fields used (the request selects only these, see provider_requests.SEMANTIC_SCHOLAR_SELECTED_FIELDS):
    paperId, externalIds (ArXiv, DOI), title, abstract, year, publicationDate, citationCount, authors[].name,
    publicationTypes (mapped to OpenAlex work types, paperwatch.core.work_kinds; Semantic Scholar states no language)
Each record's own id is the Semantic Scholar paperId (scheme `semanticscholar`). Its arXiv id and DOI are clear
identifier links stated by the provider, so the catalog may merge on them; many recommended papers carry neither
(only a CorpusId) and then stay Semantic Scholar papers in the catalog. Other fields the API adds unasked (for example
openAccessPdf) are ignored. Recommendations come best first, so each record keeps its 1-based rank.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

from paperwatch.core.errors import SourceResponseRejected
from paperwatch.core.paper_records import CollectedPaperRecord, ParsedSearchPage, RawIdentifier
from paperwatch.core.publication_dates import normalize_partial_date
from paperwatch.core.scholarly_identifiers import (
    ARXIV_SCHEME,
    DOI_SCHEME,
    SEMANTIC_SCHOLAR_PAPER_ID_PATTERN,
    SEMANTIC_SCHOLAR_SCHEME,
)
from paperwatch.core.work_kinds import work_type_from_semantic_scholar
from paperwatch.providers.record_cleaning import (
    MAXIMUM_ABSTRACT_CHARACTERS,
    MAXIMUM_AUTHORS_PER_RECORD,
    MAXIMUM_TITLE_CHARACTERS,
    clean_author_names,
    clean_provider_text,
    keep_valid_identifiers,
    read_citation_count,
)

MAXIMUM_RECOMMENDED_PAPERS_READ = 500  # the API's own maximum per request


def parse_recommendations(body_bytes: bytes, discovery_route: str) -> ParsedSearchPage:
    try:
        response_document = json.loads(body_bytes)
    except (json.JSONDecodeError, UnicodeDecodeError) as decode_error:
        raise SourceResponseRejected(f"Semantic Scholar: response is not valid JSON ({decode_error})") from None
    if not isinstance(response_document, dict) or not isinstance(response_document.get("recommendedPapers"), list):
        raise SourceResponseRejected("Semantic Scholar: response has no `recommendedPapers` list")
    raw_papers = response_document["recommendedPapers"][:MAXIMUM_RECOMMENDED_PAPERS_READ]
    records: list[CollectedPaperRecord] = []
    skipped_counts: Counter[str] = Counter()
    for position, raw_paper in enumerate(raw_papers, start=1):
        record, skip_reason = convert_semantic_scholar_paper(raw_paper, discovery_route, position)
        if record is None:
            skipped_counts[skip_reason] += 1
        else:
            records.append(record)
    return ParsedSearchPage(records, len(raw_papers), None, len(raw_papers), skipped_counts)


def convert_semantic_scholar_paper(
    raw_paper: Any, discovery_route: str, provider_rank: int | None = None
) -> tuple[CollectedPaperRecord | None, str]:
    if not isinstance(raw_paper, dict):
        return None, "not an object"
    paper_id = raw_paper.get("paperId")
    if not isinstance(paper_id, str) or not SEMANTIC_SCHOLAR_PAPER_ID_PATTERN.match(paper_id):
        return None, "invalid Semantic Scholar id"
    title = clean_provider_text(raw_paper.get("title"), MAXIMUM_TITLE_CHARACTERS)
    if title is None:
        return None, "no title"
    raw_authors = raw_paper.get("authors")
    author_names = [
        author.get("name")
        for author in (raw_authors if isinstance(raw_authors, list) else [])[:MAXIMUM_AUTHORS_PER_RECORD]
        if isinstance(author, dict)
    ]
    first_published_date = normalize_partial_date(raw_paper.get("publicationDate"))
    if first_published_date is None and isinstance(raw_paper.get("year"), int):
        first_published_date = normalize_partial_date(f"{raw_paper['year']:04d}")
    return CollectedPaperRecord(
        provider=SEMANTIC_SCHOLAR_SCHEME,
        provider_paper_id=paper_id,
        title=title,
        authors=clean_author_names(author_names),
        abstract=clean_provider_text(raw_paper.get("abstract"), MAXIMUM_ABSTRACT_CHARACTERS),
        first_published_date=first_published_date,
        latest_revision_date=None,
        source_version=None,
        discovery_route=discovery_route,
        linked_identifiers=keep_valid_identifiers(_stated_identifier_links(raw_paper)),
        citation_count=read_citation_count(raw_paper.get("citationCount")),
        provider_rank=provider_rank,
        work_type=work_type_from_semantic_scholar(raw_paper.get("publicationTypes")),
    ), ""


def _stated_identifier_links(raw_paper: dict[str, Any]) -> list[RawIdentifier]:
    raw_external_ids = raw_paper.get("externalIds")
    external_ids: dict[str, Any] = raw_external_ids if isinstance(raw_external_ids, dict) else {}
    stated_links: list[RawIdentifier] = []
    if isinstance(external_ids.get("ArXiv"), str):
        stated_links.append(RawIdentifier(ARXIV_SCHEME, external_ids["ArXiv"]))
    if isinstance(external_ids.get("DOI"), str):
        stated_links.append(RawIdentifier(DOI_SCHEME, external_ids["DOI"]))
    return stated_links
