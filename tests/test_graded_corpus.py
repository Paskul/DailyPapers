"""The graded corpus: its format checks, and loading it into a database through the collector's own storage."""

from __future__ import annotations

import copy
import json
from datetime import date
from pathlib import Path

import pytest
from conftest import open_test_database

from paperwatch.app.corpus_loading import load_corpus_into_database
from paperwatch.core.errors import SourceInputError
from paperwatch.core.graded_corpus import load_graded_corpus, parse_graded_corpus
from paperwatch.storage.catalog import load_discovery_routes
from paperwatch.storage.example_papers import resolve_example_papers
from paperwatch.topics.active_topics import load_active_topics


def _small_raw_corpus() -> dict:
    return {
        "topics": [
            {
                "topic_key": "alpha",
                "question": "How do alphas behave?",
                "public_queries": ["alpha behaviour"],
                "arxiv_categories": ["cs.LG"],
                "seed_paper_ids": ["p-1"],
            }
        ],
        "papers": [
            {
                "paper_id": "p-1",
                "title": "Alpha behaviour studied",
                "authors": ["A. Writer"],
                "abstract": "We study how alphas behave.",
                "published_days_ago": 10,
                "doi": "10.5555/demo.9001",
                "references": [],
                "relevant_to": {"alpha": 4},
                "seed": True,
            },
            {
                "paper_id": "p-2",
                "title": "Beta behaviour studied",
                "authors": ["B. Writer"],
                "abstract": "We study how betas behave, citing the alpha study.",
                "published_days_ago": 3,
                "doi": "10.5555/demo.9002",
                "references": ["p-1"],
                "relevant_to": {"alpha": 2},
                "seed": False,
            },
        ],
    }


def test_the_bundled_corpus_loads_with_graded_papers_for_every_topic() -> None:
    corpus = load_graded_corpus()
    assert len(corpus.topics) == 3
    assert len(corpus.papers) == 72
    assert len(corpus.sha256) == 64
    for topic in corpus.topics:
        grades = [paper.grade_for(topic.topic_key) for paper in corpus.papers if not paper.is_seed]
        assert max(grades) == 4 and 0 in grades
        assert len(topic.seed_paper_ids) == 4


def test_a_corpus_file_is_read_from_the_path_given(tmp_path: Path) -> None:
    corpus_path = tmp_path / "corpus.json"
    corpus_path.write_text(json.dumps(_small_raw_corpus()), encoding="utf-8")
    corpus = load_graded_corpus(corpus_path)
    assert [paper.paper_id for paper in corpus.papers] == ["p-1", "p-2"]
    assert corpus.paper("p-2").references == ("p-1",)
    assert corpus.paper("p-2").grade_for("alpha") == 2
    assert corpus.paper("p-2").grade_for("other") == 0


def test_a_missing_or_malformed_corpus_file_is_refused_with_its_name(tmp_path: Path) -> None:
    with pytest.raises(SourceInputError, match="cannot read corpus file"):
        load_graded_corpus(tmp_path / "missing.json")
    broken_path = tmp_path / "broken.json"
    broken_path.write_text("{not json", encoding="utf-8")
    with pytest.raises(SourceInputError, match="not valid JSON"):
        load_graded_corpus(broken_path)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda raw: raw["papers"][1].update(references=["p-9"]), "cites the unknown paper 'p-9'"),
        (lambda raw: raw["papers"][1].update(relevant_to={"nope": 1}), "unknown topic 'nope'"),
        (lambda raw: raw["papers"][1].update(relevant_to={"alpha": 7}), "whole grades 0-4"),
        (lambda raw: raw["papers"][1].update(paper_id="p-1"), "paper_id 'p-1' appears twice"),
        (lambda raw: raw["papers"][1].update(seed=True), "disagrees with the seed_paper_ids"),
        (lambda raw: raw["topics"][0].update(seed_paper_ids=["p-9"]), "unknown seed 'p-9'"),
        (lambda raw: raw["papers"][1].pop("title"), "needs a non-empty text 'title'"),
        (lambda raw: raw["papers"][1].update(published_days_ago=-1), "non-negative whole number"),
        (lambda raw: raw["papers"][1].update(citation_count=-3), "'citation_count' must be"),
        (lambda raw: raw["papers"][1].update(sightings=[{"route": "telepathy"}]), "needs a 'route'"),
        (lambda raw: raw["papers"][1].update(sightings=[{"route": "citing"}]), "'citing' sighting needs 'of'"),
        (lambda raw: raw["papers"][1].update(sightings=[{"route": "phrase-search", "of": "x"}]), "takes no 'of'"),
        (lambda raw: raw["papers"][1].update(sightings=[{"route": "citing", "of": "p-9"}]), "unknown paper 'p-9'"),
        (
            lambda raw: raw["papers"][1].update(sightings=[{"route": "recommended", "of": "alpha", "rank": 0}]),
            "'rank' must be",
        ),
    ],
)
def test_a_corpus_that_breaks_the_format_is_refused_with_the_entry_at_fault(change, message: str) -> None:
    raw_corpus = copy.deepcopy(_small_raw_corpus())
    change(raw_corpus)
    with pytest.raises(SourceInputError, match=message):
        parse_graded_corpus(raw_corpus, "test corpus")


def test_loading_a_corpus_catalogs_every_paper_once_with_a_route_and_dated_relative_to_today(tmp_path: Path) -> None:
    corpus = load_graded_corpus()
    connection = open_test_database(tmp_path / "state" / "paperwatch.sqlite3")
    loaded = load_corpus_into_database(connection, corpus, today=date(2026, 12, 1))
    assert len(loaded.paper_id_by_corpus_id) == 72
    assert connection.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == 72
    assert connection.execute("SELECT COUNT(*) FROM paper_editions").fetchone()[0] == 72
    paper_id = loaded.paper_id_by_corpus_id["demo-0001"]
    assert load_discovery_routes(connection, paper_id) == ("fixture:graded-corpus",)
    published = connection.execute("SELECT first_published_date FROM papers WHERE paper_id = ?", (paper_id,)).fetchone()
    assert published[0] == "2023-04-01"  # 1340 days before 2026-12-01
    connection.close()


def test_loading_a_corpus_records_its_references_as_resolved_citation_edges(tmp_path: Path) -> None:
    corpus = load_graded_corpus()
    connection = open_test_database(tmp_path / "state" / "paperwatch.sqlite3")
    loaded = load_corpus_into_database(connection, corpus)
    expected_edges = sum(len(paper.references) for paper in corpus.papers)
    assert loaded.citation_edge_count == expected_edges > 0
    row = connection.execute("SELECT COUNT(*), SUM(cited_paper_id IS NULL) FROM citation_edges").fetchone()
    assert (row[0], row[1]) == (expected_edges, 0)
    connection.close()


def test_loading_a_corpus_adds_its_topics_with_their_seed_papers_as_usable_seeds(tmp_path: Path) -> None:
    corpus = load_graded_corpus()
    connection = open_test_database(tmp_path / "state" / "paperwatch.sqlite3")
    loaded = load_corpus_into_database(connection, corpus)
    topics = load_active_topics(connection)
    assert {topic.topic_key for topic in topics} == {topic.topic_key for topic in corpus.topics}
    assert {topic.topic_id for topic in topics} == set(loaded.topic_id_by_key.values())
    for topic in topics:
        seeds, states = resolve_example_papers(connection, topic)
        assert len(seeds) == 4 == len(states)
        corpus_topic = next(item for item in corpus.topics if item.topic_key == topic.topic_key)
        expected_seed_paper_ids = {loaded.paper_id_by_corpus_id[seed_id] for seed_id in corpus_topic.seed_paper_ids}
        assert {seed.paper_id for seed in seeds} == expected_seed_paper_ids
    connection.close()


def test_loading_the_same_corpus_twice_adds_no_paper_twice(tmp_path: Path) -> None:
    corpus = load_graded_corpus()
    connection = open_test_database(tmp_path / "state" / "paperwatch.sqlite3")
    first = load_corpus_into_database(connection, corpus)
    second = load_corpus_into_database(connection, corpus)
    assert first.paper_id_by_corpus_id == second.paper_id_by_corpus_id
    assert connection.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == 72
    connection.close()


def test_a_corpus_papers_citation_count_and_sightings_are_recorded_as_a_collector_would(tmp_path: Path) -> None:
    raw_corpus = _small_raw_corpus()
    raw_corpus["papers"][1].update(
        citation_count=7,
        sightings=[
            {"route": "citing", "of": "p-1", "rank": 2},
            {"route": "recommended", "of": "alpha"},
            {"route": "category-feed"},
            {"route": "phrase-search"},
        ],
    )
    corpus = parse_graded_corpus(raw_corpus, "test corpus")
    connection = open_test_database(tmp_path / "state" / "paperwatch.sqlite3")
    loaded = load_corpus_into_database(connection, corpus)
    paper_id = loaded.paper_id_by_corpus_id["p-2"]
    seed_paper_id = loaded.paper_id_by_corpus_id["p-1"]
    topic_id = loaded.topic_id_by_key["alpha"]
    assert set(load_discovery_routes(connection, paper_id)) == {
        "fixture:graded-corpus",
        f"openalex-citing:{seed_paper_id}",
        f"s2-recommended:{topic_id}",
        "arxiv-feed:graded-corpus",
        "openalex-recent:graded-corpus",
    }
    ranked = connection.execute(
        "SELECT reported_rank FROM paper_discoveries WHERE paper_id = ? AND route LIKE 'openalex-citing:%'",
        (paper_id,),
    ).fetchone()
    assert ranked[0] == 2
    counts = connection.execute("SELECT citation_count FROM paper_citation_counts WHERE paper_id = ?", (paper_id,))
    assert [row[0] for row in counts] == [7]
    connection.close()
