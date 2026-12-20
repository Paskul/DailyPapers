"""Put a graded corpus (paperwatch.core.graded_corpus) into a database, the way the collector fills it.

Papers go through the catalog's own upsert (one edition and one discovery route each, identified by the corpus id and
the DOI, with the paper's citation count when the corpus gives one), citations become citation edges, and topics are
applied as a topics file would be, with each topic's seed papers named as its example papers. A paper's further
sightings (graded_corpus: "sightings") are then recorded through the same upsert under the discovery route a
collector would have used, so the discovery-evidence signal sees them exactly as it would see collected ones. Nothing here knows about ranking: the benchmark and the demo both call it.

Intended for a database that holds none of the corpus's topics yet (a new home or a scratch database). Loading the
same corpus twice adds no paper twice (the catalog recognises the identifiers) but does edit a topic of the same key.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, replace
from datetime import date, timedelta
from pathlib import Path
from xml.sax.saxutils import escape

from paperwatch.core.clock import utc_now
from paperwatch.core.discovery_routes import (
    ARXIV_FEED_ROUTE_PREFIX,
    FIXTURE_ROUTE_PREFIX,
    OPENALEX_CITING_ROUTE_PREFIX,
    OPENALEX_RECENT_ROUTE_PREFIX,
    OPENALEX_RELATED_ROUTE_PREFIX,
    SEMANTIC_SCHOLAR_RECOMMENDATION_ROUTE_PREFIX,
)
from paperwatch.core.errors import DatabaseError
from paperwatch.core.graded_corpus import CorpusPaper, CorpusSighting, GradedCorpus
from paperwatch.core.paper_records import CollectedPaperRecord, RawIdentifier
from paperwatch.core.scholarly_identifiers import normalize_identifier
from paperwatch.storage.catalog import record_collected_paper
from paperwatch.storage.database import write_transaction
from paperwatch.storage.research_graph import record_citation_edge, resolve_citation_edges
from paperwatch.storage.topic_store import load_unarchived_topic_by_key
from paperwatch.topics.topic_file import TopicFileEntry, apply_topic_entries

CORPUS_PROVIDER = "fixture"
CORPUS_DISCOVERY_ROUTE = f"{FIXTURE_ROUTE_PREFIX}graded-corpus"
CORPUS_CITATION_PROVENANCE = "graded-corpus:references"
CORPUS_TOPIC_CHANGE_SOURCE = "graded-corpus"
SAFE_FILE_STEM_PATTERN = re.compile(r"[A-Za-z0-9._-]+")
# A feed's category and a search's query id are not in the corpus; the discovery evidence counts only the route family.
CORPUS_ROUTE_DETAIL = "graded-corpus"


@dataclass(frozen=True)
class LoadedCorpus:
    """Where the corpus ended up: the database's own ids for its papers and topics."""

    paper_id_by_corpus_id: dict[str, str]  # corpus paper id -> catalog paper id
    topic_id_by_key: dict[str, str]  # corpus topic key -> topic id
    citation_edge_count: int

    def corpus_id_by_paper_id(self) -> dict[str, str]:
        return {paper_id: corpus_id for corpus_id, paper_id in self.paper_id_by_corpus_id.items()}


def load_corpus_into_database(
    connection: sqlite3.Connection, corpus: GradedCorpus, *, today: date | None = None
) -> LoadedCorpus:
    """Catalog every paper, record the citation edges, and add the topics with their seed papers.

    `today` is the day `published_days_ago` counts back from (default: the current UTC date). Opens its own write
    transactions, so call it outside one. Never makes a network request.
    """
    reference_day = today if today is not None else utc_now().date()
    paper_id_by_corpus_id = {
        corpus_paper.paper_id: record_collected_paper(
            connection, _collected_record_of(corpus_paper, reference_day)
        ).paper_id
        for corpus_paper in corpus.papers
    }
    doi_of_corpus_id = {corpus_paper.paper_id: corpus_paper.doi for corpus_paper in corpus.papers}
    citation_edge_count = 0
    with write_transaction(connection):
        for corpus_paper in corpus.papers:
            for cited_corpus_id in corpus_paper.references:
                citation_edge_count += record_citation_edge(
                    connection,
                    citing_paper_id=paper_id_by_corpus_id[corpus_paper.paper_id],
                    cited_identifier=normalize_identifier("doi", doi_of_corpus_id[cited_corpus_id]),
                    provenance=CORPUS_CITATION_PROVENANCE,
                )
        resolve_citation_edges(connection)
    apply_topic_entries(
        connection,
        tuple(
            TopicFileEntry(
                topic_key=corpus_topic.topic_key,
                question=corpus_topic.question,
                public_queries=corpus_topic.public_queries,
                arxiv_categories=corpus_topic.arxiv_categories,
                example_papers=tuple(
                    normalize_identifier("doi", doi_of_corpus_id[seed_id]).scheme_and_value
                    for seed_id in corpus_topic.seed_paper_ids
                ),
            )
            for corpus_topic in corpus.topics
        ),
        created_by=CORPUS_TOPIC_CHANGE_SOURCE,
    )
    topic_id_by_key = {}
    for corpus_topic in corpus.topics:
        stored_topic = load_unarchived_topic_by_key(connection, corpus_topic.topic_key)
        if stored_topic is None:  # apply_topic_entries just created or kept it
            raise DatabaseError(f"topic {corpus_topic.topic_key!r} is missing right after the corpus was applied")
        topic_id_by_key[corpus_topic.topic_key] = stored_topic.topic_id
    for corpus_paper in corpus.papers:
        for sighting in corpus_paper.sightings:
            record_collected_paper(
                connection,
                replace(
                    _collected_record_of(corpus_paper, reference_day),
                    discovery_route=_route_of(sighting, paper_id_by_corpus_id, topic_id_by_key),
                    provider_rank=sighting.rank,
                ),
            )
    return LoadedCorpus(paper_id_by_corpus_id, topic_id_by_key, citation_edge_count)


def _collected_record_of(corpus_paper: CorpusPaper, reference_day: date) -> CollectedPaperRecord:
    published_date = (reference_day - timedelta(days=corpus_paper.published_days_ago)).isoformat()
    return CollectedPaperRecord(
        provider=CORPUS_PROVIDER,
        provider_paper_id=corpus_paper.paper_id,
        title=corpus_paper.title,
        authors=corpus_paper.authors,
        abstract=corpus_paper.abstract,
        first_published_date=published_date,
        latest_revision_date=None,
        source_version=None,
        discovery_route=CORPUS_DISCOVERY_ROUTE,
        linked_identifiers=(RawIdentifier("doi", corpus_paper.doi),),
        citation_count=corpus_paper.citation_count,
    )


def write_local_source_files(corpus: GradedCorpus, local_sources_dir: Path) -> int:
    """Write the full text of the corpus papers that have sections as JATS-style XML files in the local sources folder
    (the folder `collect` looks in first), named by the paper's DOI the way the folder expects (`/` becomes `_`).
    Returns the number of files written. Never makes a network request; a paper whose DOI would not make a plain file
    name is skipped."""
    local_sources_dir.mkdir(parents=True, exist_ok=True)
    written_count = 0
    for corpus_paper in corpus.papers:
        file_stem = normalize_identifier("doi", corpus_paper.doi).value.replace("/", "_")
        if not corpus_paper.full_text_sections or not SAFE_FILE_STEM_PATTERN.fullmatch(file_stem):
            continue
        (local_sources_dir / f"{file_stem}.xml").write_text(_full_text_xml_of(corpus_paper), encoding="utf-8")
        written_count += 1
    return written_count


def _full_text_xml_of(corpus_paper: CorpusPaper) -> str:
    section_elements = "".join(
        f"<sec><title>{escape(section.heading)}</title>"
        + "".join(f"<p>{escape(paragraph)}</p>" for paragraph in section.paragraphs)
        + "</sec>"
        for section in corpus_paper.full_text_sections
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f"<article><front><article-meta><title-group><article-title>{escape(corpus_paper.title)}</article-title>"
        f"</title-group></article-meta></front><body>{section_elements}</body></article>\n"
    )


def _route_of(sighting: CorpusSighting, paper_id_by_corpus_id: dict[str, str], topic_id_by_key: dict[str, str]) -> str:
    """The discovery route a collector would have recorded for the sighting (graded_corpus.SIGHTING_ROUTES)."""
    if sighting.route == "citing":
        return OPENALEX_CITING_ROUTE_PREFIX + paper_id_by_corpus_id[sighting.of or ""]
    if sighting.route == "related":
        return OPENALEX_RELATED_ROUTE_PREFIX + paper_id_by_corpus_id[sighting.of or ""]
    if sighting.route == "recommended":
        return SEMANTIC_SCHOLAR_RECOMMENDATION_ROUTE_PREFIX + topic_id_by_key[sighting.of or ""]
    if sighting.route == "category-feed":
        return ARXIV_FEED_ROUTE_PREFIX + CORPUS_ROUTE_DETAIL
    return OPENALEX_RECENT_ROUTE_PREFIX + CORPUS_ROUTE_DETAIL
