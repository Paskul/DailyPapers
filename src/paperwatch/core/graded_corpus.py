"""The graded corpus: invented papers with an intended relevance per topic, for demos and the ranking benchmark.

The file (`paperwatch/demo/corpus.json`, shipped with the package) has this form:

    {"topics": [{"topic_key": "...", "question": "...", "public_queries": ["..."], "arxiv_categories": ["cs.LG"],
                 "seed_paper_ids": ["demo-0001"]}],
     "papers": [{"paper_id": "demo-0001", "title": "...", "authors": ["..."], "abstract": "...",
                 "published_days_ago": 77, "doi": "10.5555/demo.0001", "references": ["demo-0007"],
                 "relevant_to": {"topic-key": 3}, "seed": true,
                 "full_text_sections": [{"heading": "Introduction", "paragraphs": ["..."]}]}]}

Two optional paper fields feed the ranker's catalog signals, as a collector would have recorded them:
    "citation_count": 12                       a provider's citation count (the citation prior)
    "sightings": [{"route": "citing", "of": "demo-0001", "rank": 3}, ...]
                                               further routes that found the paper (the discovery evidence); `route`
                                               is one of SIGHTING_ROUTES: "citing" / "related" name a corpus paper in
                                               `of`, "recommended" a topic key, and "category-feed" and
                                               "phrase-search" take no `of`; `rank` (optional) is the 1-based place
                                               in a relevance-ordered list
The bundled corpus has neither: its references are written so that relevant papers cite the seeds, so routes derived
from them would hand the benchmark the answer.

`relevant_to` is the intended relevance on a scale of 0 to 4 and a missing topic means 0. It is read only by the
benchmark and by tests, never by the ranker. Papers, authors, and DOIs (under the `10.5555` test prefix) are invented.

`parse_graded_corpus` checks the whole structure and names the first problem; `load_graded_corpus` reads the bundled
file or one the caller names.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

from paperwatch.core.errors import SourceInputError

BUNDLED_CORPUS_PACKAGE = "paperwatch"
BUNDLED_CORPUS_RELATIVE_PATH = ("demo", "corpus.json")
MAXIMUM_GRADE = 4
# Sighting route -> what its `of` names ("paper", "topic"), or None when it takes no `of`.
SIGHTING_ROUTES: dict[str, str | None] = {
    "citing": "paper",
    "related": "paper",
    "recommended": "topic",
    "category-feed": None,
    "phrase-search": None,
}


@dataclass(frozen=True)
class CorpusTopic:
    topic_key: str
    question: str
    public_queries: tuple[str, ...]
    arxiv_categories: tuple[str, ...]
    seed_paper_ids: tuple[str, ...]  # corpus paper ids


@dataclass(frozen=True)
class CorpusSection:
    heading: str
    paragraphs: tuple[str, ...]


@dataclass(frozen=True)
class CorpusSighting:
    route: str  # a key of SIGHTING_ROUTES
    of: str | None = None
    rank: int | None = None


@dataclass(frozen=True)
class CorpusPaper:
    paper_id: str  # the corpus's own id, e.g. "demo-0001"
    title: str
    authors: tuple[str, ...]
    abstract: str
    published_days_ago: int
    doi: str
    references: tuple[str, ...]  # corpus paper ids this paper cites
    relevant_to: dict[str, int] = field(default_factory=dict)  # topic key -> intended relevance 1-4 (0 is omitted)
    is_seed: bool = False
    full_text_sections: tuple[CorpusSection, ...] = ()
    citation_count: int | None = None
    sightings: tuple[CorpusSighting, ...] = ()

    def grade_for(self, topic_key: str) -> int:
        return self.relevant_to.get(topic_key, 0)


@dataclass(frozen=True)
class GradedCorpus:
    topics: tuple[CorpusTopic, ...]
    papers: tuple[CorpusPaper, ...]
    sha256: str  # of the file's bytes: names the corpus a stored benchmark run was measured on

    def paper(self, paper_id: str) -> CorpusPaper:
        for corpus_paper in self.papers:
            if corpus_paper.paper_id == paper_id:
                return corpus_paper
        raise KeyError(paper_id)


def load_graded_corpus(corpus_path: Path | None = None) -> GradedCorpus:
    """The corpus in `corpus_path`, or the one shipped with the package. Raises SourceInputError when the file is
    missing, is not JSON, or breaks the format above."""
    if corpus_path is None:
        corpus_label = "the bundled graded corpus"
        resource = resources.files(BUNDLED_CORPUS_PACKAGE).joinpath(*BUNDLED_CORPUS_RELATIVE_PATH)
        try:
            corpus_bytes = resource.read_bytes()
        except OSError as read_error:
            raise SourceInputError(
                f"cannot read {corpus_label}: {read_error}", operator_hint="reinstall paperwatch"
            ) from read_error
    else:
        corpus_label = f"corpus file {corpus_path}"
        try:
            corpus_bytes = corpus_path.read_bytes()
        except OSError as read_error:
            raise SourceInputError(f"cannot read {corpus_label}: {read_error}") from read_error
    try:
        raw_corpus = json.loads(corpus_bytes)
    except json.JSONDecodeError as parse_error:
        raise SourceInputError(f"{corpus_label} is not valid JSON: {parse_error}") from parse_error
    return parse_graded_corpus(raw_corpus, corpus_label, hashlib.sha256(corpus_bytes).hexdigest())


def parse_graded_corpus(raw_corpus: Any, corpus_label: str, sha256: str = "") -> GradedCorpus:
    """Validate parsed JSON and build the corpus; every problem names `corpus_label` and the entry at fault."""
    if not isinstance(raw_corpus, dict) or set(raw_corpus) != {"topics", "papers"}:
        raise SourceInputError(f"{corpus_label} must be an object with exactly the keys 'topics' and 'papers'")
    topics = tuple(
        _parse_topic(corpus_label, index, raw) for index, raw in enumerate(_list(corpus_label, raw_corpus, "topics"))
    )
    papers = tuple(
        _parse_paper(corpus_label, index, raw) for index, raw in enumerate(_list(corpus_label, raw_corpus, "papers"))
    )
    corpus = GradedCorpus(topics=topics, papers=papers, sha256=sha256)
    _check_references_between_entries(corpus_label, corpus)
    return corpus


def _list(corpus_label: str, container: dict[str, Any], key: str) -> list[Any]:
    value = container.get(key)
    if not isinstance(value, list) or not value:
        raise SourceInputError(f"{corpus_label}: '{key}' must be a non-empty list")
    return value


def _text(entry_label: str, entry: dict[str, Any], key: str) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or not value.strip():
        raise SourceInputError(f"{entry_label} needs a non-empty text '{key}'")
    return value


def _text_list(entry_label: str, entry: dict[str, Any], key: str, *, may_be_empty: bool = True) -> tuple[str, ...]:
    value = entry.get(key, [])
    if not isinstance(value, list) or not all(isinstance(item, str) and item.strip() for item in value):
        raise SourceInputError(f"{entry_label}: '{key}' must be a list of non-empty texts")
    if not value and not may_be_empty:
        raise SourceInputError(f"{entry_label}: '{key}' must not be empty")
    return tuple(value)


def _parse_topic(corpus_label: str, index: int, raw_topic: Any) -> CorpusTopic:
    entry_label = f"{corpus_label}, topic #{index + 1}"
    if not isinstance(raw_topic, dict):
        raise SourceInputError(f"{entry_label} is not an object")
    return CorpusTopic(
        topic_key=_text(entry_label, raw_topic, "topic_key"),
        question=_text(entry_label, raw_topic, "question"),
        public_queries=_text_list(entry_label, raw_topic, "public_queries"),
        arxiv_categories=_text_list(entry_label, raw_topic, "arxiv_categories"),
        seed_paper_ids=_text_list(entry_label, raw_topic, "seed_paper_ids"),
    )


def _parse_paper(corpus_label: str, index: int, raw_paper: Any) -> CorpusPaper:
    entry_label = f"{corpus_label}, paper #{index + 1}"
    if not isinstance(raw_paper, dict):
        raise SourceInputError(f"{entry_label} is not an object")
    published_days_ago = raw_paper.get("published_days_ago")
    if not isinstance(published_days_ago, int) or isinstance(published_days_ago, bool) or published_days_ago < 0:
        raise SourceInputError(f"{entry_label} needs a non-negative whole number 'published_days_ago'")
    relevant_to = raw_paper.get("relevant_to", {})
    if not isinstance(relevant_to, dict) or not all(
        isinstance(grade, int) and not isinstance(grade, bool) and 0 <= grade <= MAXIMUM_GRADE
        for grade in relevant_to.values()
    ):
        raise SourceInputError(f"{entry_label}: 'relevant_to' must map topic keys to whole grades 0-{MAXIMUM_GRADE}")
    is_seed = raw_paper.get("seed", False)
    if not isinstance(is_seed, bool):
        raise SourceInputError(f"{entry_label}: 'seed' must be true or false")
    citation_count = raw_paper.get("citation_count")
    if citation_count is not None and not _is_whole_number(citation_count, minimum=0):
        raise SourceInputError(f"{entry_label}: 'citation_count' must be a non-negative whole number")
    raw_sightings = raw_paper.get("sightings", [])
    if not isinstance(raw_sightings, list):
        raise SourceInputError(f"{entry_label}: 'sightings' must be a list")
    return CorpusPaper(
        paper_id=_text(entry_label, raw_paper, "paper_id"),
        title=_text(entry_label, raw_paper, "title"),
        authors=_text_list(entry_label, raw_paper, "authors"),
        abstract=_text(entry_label, raw_paper, "abstract"),
        published_days_ago=published_days_ago,
        doi=_text(entry_label, raw_paper, "doi"),
        references=_text_list(entry_label, raw_paper, "references"),
        relevant_to={topic_key: grade for topic_key, grade in relevant_to.items() if grade > 0},
        is_seed=is_seed,
        full_text_sections=tuple(
            _parse_section(entry_label, raw_section) for raw_section in raw_paper.get("full_text_sections", [])
        ),
        citation_count=citation_count,
        sightings=tuple(_parse_sighting(entry_label, raw_sighting) for raw_sighting in raw_sightings),
    )


def _is_whole_number(value: Any, *, minimum: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _parse_sighting(entry_label: str, raw_sighting: Any) -> CorpusSighting:
    if not isinstance(raw_sighting, dict) or raw_sighting.get("route") not in SIGHTING_ROUTES:
        raise SourceInputError(f"{entry_label}: a sighting needs a 'route', one of {', '.join(SIGHTING_ROUTES)}")
    route = raw_sighting["route"]
    of = raw_sighting.get("of")
    if (SIGHTING_ROUTES[route] is None) != (of is None) or (of is not None and not (isinstance(of, str) and of)):
        raise SourceInputError(
            f"{entry_label}: a {route!r} sighting {'needs' if SIGHTING_ROUTES[route] else 'takes no'} 'of'"
        )
    rank = raw_sighting.get("rank")
    if rank is not None and not _is_whole_number(rank, minimum=1):
        raise SourceInputError(f"{entry_label}: a sighting's 'rank' must be a whole number of at least 1")
    return CorpusSighting(route, of, rank)


def _parse_section(entry_label: str, raw_section: Any) -> CorpusSection:
    if not isinstance(raw_section, dict):
        raise SourceInputError(f"{entry_label}: a full-text section is not an object")
    return CorpusSection(
        heading=_text(entry_label, raw_section, "heading"),
        paragraphs=_text_list(entry_label, raw_section, "paragraphs", may_be_empty=False),
    )


def _check_references_between_entries(corpus_label: str, corpus: GradedCorpus) -> None:
    paper_ids = [paper.paper_id for paper in corpus.papers]
    topic_keys = [topic.topic_key for topic in corpus.topics]
    for kind, names in (
        ("paper_id", paper_ids),
        ("doi", [paper.doi for paper in corpus.papers]),
        ("topic_key", topic_keys),
    ):
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise SourceInputError(f"{corpus_label}: {kind} {duplicates[0]!r} appears twice")
    known_papers, known_topics = set(paper_ids), set(topic_keys)
    seed_ids_of_topics = {seed_id for topic in corpus.topics for seed_id in topic.seed_paper_ids}
    for topic in corpus.topics:
        for seed_id in topic.seed_paper_ids:
            if seed_id not in known_papers:
                raise SourceInputError(f"{corpus_label}: topic {topic.topic_key!r} names the unknown seed {seed_id!r}")
    for paper in corpus.papers:
        for cited_id in paper.references:
            if cited_id not in known_papers:
                raise SourceInputError(f"{corpus_label}: paper {paper.paper_id!r} cites the unknown paper {cited_id!r}")
        for sighting in paper.sightings:
            named_kind = SIGHTING_ROUTES[sighting.route]
            known_names = known_papers if named_kind == "paper" else known_topics if named_kind == "topic" else None
            if known_names is not None and sighting.of not in known_names:
                raise SourceInputError(
                    f"{corpus_label}: paper {paper.paper_id!r} has a {sighting.route!r} sighting of the unknown "
                    f"{SIGHTING_ROUTES[sighting.route]} {sighting.of!r}"
                )
        for topic_key in paper.relevant_to:
            if topic_key not in known_topics:
                raise SourceInputError(
                    f"{corpus_label}: paper {paper.paper_id!r} is graded for the unknown topic {topic_key!r}"
                )
        if paper.is_seed != (paper.paper_id in seed_ids_of_topics):
            raise SourceInputError(
                f"{corpus_label}: paper {paper.paper_id!r} has seed={paper.is_seed}, which disagrees with the "
                "seed_paper_ids of the topics"
            )
