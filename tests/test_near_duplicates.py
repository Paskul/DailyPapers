"""Near-duplicates in promotion: comparing a candidate only when the selection asks about it, with all papers taken so
far in one product, gives the answers that comparing every candidate with every taken paper gave."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime

import numpy as np
import pytest
from conftest import build_in_process_app

from paperwatch.app.context import AppContext
from paperwatch.config import TriageSettings
from paperwatch.core.abstract_triage import ShortlistInclusion
from paperwatch.core.paper_records import CollectedPaperRecord
from paperwatch.core.text_normalization import build_screening_document_text
from paperwatch.pipeline.screening import review_promotion
from paperwatch.pipeline.screening.near_duplicates import RedundancyTracker
from paperwatch.pipeline.screening.screening_stage import run_screening_and_promotion
from paperwatch.storage.abstract_triage_store import (
    TriageRatingRecord,
    load_shortlist_place,
    record_triage_answers,
)
from paperwatch.storage.catalog import record_collected_paper
from paperwatch.storage.database import write_transaction
from paperwatch.storage.embedding_cache import hash_model_input_text, load_cached_vectors


class EveryPairTracker:
    """The former tracker, kept as the reference: each taken paper compared with all candidates, one after another."""

    def __init__(self, candidate_vectors: dict[str, np.ndarray], taken_vectors: dict[str, np.ndarray]) -> None:
        self.candidate_ids = sorted(candidate_vectors)
        self.matrix = np.vstack([candidate_vectors[paper_id] for paper_id in self.candidate_ids]).astype(np.float64)
        self.largest = np.zeros(len(self.candidate_ids))
        self.nearest: list[str | None] = [None] * len(self.candidate_ids)
        for paper_id in sorted(taken_vectors):
            self.take_vector(paper_id, taken_vectors[paper_id])

    def take_vector(self, taken_paper_id: str, vector: np.ndarray) -> None:
        similarities = np.clip(self.matrix @ vector.astype(np.float64), 0.0, 1.0)
        for row in np.nonzero(similarities > self.largest)[0]:
            self.largest[row], self.nearest[row] = similarities[row], taken_paper_id

    def take(self, paper_id: str) -> None:
        self.take_vector(paper_id, self.matrix[self.candidate_ids.index(paper_id)])

    def answer(self, paper_id: str) -> tuple[float, str | None]:
        row = self.candidate_ids.index(paper_id)
        return float(self.largest[row]), self.nearest[row]


def random_vectors(generator: np.random.Generator, names: list[str], dimensions: int) -> dict[str, np.ndarray]:
    vectors = {}
    for name in names:
        vector = generator.standard_normal(dimensions)
        vectors[name] = (vector / np.linalg.norm(vector)).astype(np.float32)
    return vectors


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("taken_count", [0, 1, 37, 400])
def test_the_answers_are_those_of_the_comparison_of_every_pair(seed: int, taken_count: int):
    generator = np.random.default_rng(seed)
    dimensions = int(generator.choice([3, 96, 768]))
    candidates = random_vectors(generator, [f"c{number:03d}" for number in range(60)], dimensions)
    taken = random_vectors(generator, [f"t{number:03d}" for number in range(taken_count)], dimensions)
    # Ties: the same text recorded twice among the taken papers, a candidate that repeats two of them, candidates that
    # repeat each other, and one that points away from everything it is compared with.
    for number in range(0, taken_count - 5, 5):
        taken[f"t{number + 5:03d}"] = taken[f"t{number:03d}"].copy()
    if taken_count > 20:
        candidates["c007"] = taken["t020"].copy()
    for number in range(10, 20):
        candidates[f"c{number:03d}"] = candidates["c009"].copy()
    candidates["c030"] = -candidates["c031"]
    reference, tracker = EveryPairTracker(candidates, taken), RedundancyTracker(candidates.get, taken)

    def assert_same_answers() -> None:
        for paper_id in candidates:
            redundancy, nearest = reference.answer(paper_id)
            assert tracker.redundancy(paper_id) == pytest.approx(redundancy, abs=1e-12)
            assert tracker.most_similar_taken_paper_id(paper_id) == nearest

    assert_same_answers()
    for paper_id in ("c009", "c031", "c012", *generator.choice(sorted(candidates), 12, replace=False)):
        reference.take(paper_id)
        tracker.take(paper_id)
        assert_same_answers()


def test_a_candidate_without_a_vector_is_like_no_paper_and_taking_it_changes_nothing():
    vectors = {"a": np.array([1.0, 0.0], dtype=np.float32)}
    tracker = RedundancyTracker(vectors.get, {"read": np.array([0.6, 0.8], dtype=np.float32)})
    tracker.take("unknown")
    assert (tracker.redundancy("unknown"), tracker.most_similar_taken_paper_id("unknown")) == (0.0, None)
    assert tracker.redundancy("a") == pytest.approx(0.6)
    assert tracker.most_similar_taken_paper_id("a") == "read"


# With the database


TOPIC_TOML = """
[[topics]]
id = "team-safety"
question = "Can a runtime monitor reject a joint robot plan before it blocks a human exit?"
"""
MOMENT = datetime(2026, 12, 10, 15, 0, tzinfo=UTC)


def add_candidate(app: AppContext, number: int, title: str, abstract: str) -> str:
    record = CollectedPaperRecord(
        provider="arxiv",
        provider_paper_id=f"2612.0100{number}",
        title=title,
        authors=(f"Author {number}",),
        abstract=abstract,
        first_published_date="2019-05-01",
        latest_revision_date=None,
        source_version=None,
        discovery_route="arxiv-feed:cs.RO",
    )
    return record_collected_paper(app.connection, record).paper_id


def rate(app: AppContext, rating_by_paper_id: dict[str, int]) -> None:
    [topic] = app.load_active_topics()
    with write_transaction(app.connection):
        record_triage_answers(
            app.connection,
            topic_id=topic.topic_id,
            relevance_sha256=topic.relevance_sha256,
            ratings=[TriageRatingRecord(paper_id, rating, "r") for paper_id, rating in rating_by_paper_id.items()],
            unanswered_paper_ids=[],
            model_name=None,
            model_identity=None,
            job_id=None,
            moment="2026-12-10T12:00:00Z",
        )


def screen_and_promote(app: AppContext, daily_promotion_limit: int) -> None:
    run_screening_and_promotion(
        app.connection,
        app.load_active_topics(),
        replace(app.config.screening, daily_promotion_limit=daily_promotion_limit),
        embedding_model_dir=app.config.embedding_model_dir,
        max_attempts_per_job=3,
        active_seed_paper_ids=frozenset(),
        report_timezone=app.config.report_timezone,
        moment=MOMENT,
        triage_settings=TriageSettings(),
    )


def promoted_paper_ids(app: AppContext) -> set[str]:
    return {row[0] for row in app.connection.execute("SELECT paper_id FROM paper_promotions")}


ABSTRACT = (
    "A runtime monitor checks each joint plan of a robot team against a map of the exits and rejects a plan that "
    "would block one. In a simulated warehouse it stops every blocking plan and delays the others by 40 ms."
)


def test_a_paper_that_another_collector_promoted_just_before_the_lock_is_compared_with(tmp_path, monkeypatch):
    app = build_in_process_app(tmp_path / "home", topics_toml=TOPIC_TOML)
    first = add_candidate(app, 1, "A runtime monitor for the joint plans of a robot team", ABSTRACT)
    repeated = add_candidate(app, 2, "Runtime monitor for the joint plans of a robot team, revised", ABSTRACT)
    other = add_candidate(app, 3, "Seat belts for robots", "We compare belts that hold a robot arm in place.")
    app.connection.commit()
    rate(app, {first: 4, repeated: 3, other: 2})
    other_collector = AppContext.load(app.config.home_dir)

    def take_the_lock_after_the_other_collector(connection):
        monkeypatch.setattr(review_promotion, "write_transaction", write_transaction)
        screen_and_promote(other_collector, daily_promotion_limit=1)
        assert promoted_paper_ids(app) == {first}
        return write_transaction(connection)

    monkeypatch.setattr(review_promotion, "write_transaction", take_the_lock_after_the_other_collector)
    screen_and_promote(app, daily_promotion_limit=3)
    assert promoted_paper_ids(app) == {first, other}  # the slot of `repeated` goes to the next different paper
    other_collector.close()
    app.close()


def test_a_near_duplicate_gives_its_place_on_the_short_list_to_the_next_paper(tmp_path):
    app = build_in_process_app(tmp_path / "home", topics_toml=TOPIC_TOML)
    read = add_candidate(app, 1, "A runtime monitor for the joint plans of a robot team", ABSTRACT)
    repeated = add_candidate(app, 2, "Runtime monitor for the joint plans of a robot team, revised", ABSTRACT)
    others = [add_candidate(app, number, f"Study {number}", f"Robot plan number {number}.") for number in range(3, 9)]
    app.connection.commit()
    rate(app, {read: 4, repeated: 4})
    [topic] = app.load_active_topics()
    for _collect in range(2):  # the second one has no slot left, and still knows that `repeated` needs no place
        screen_and_promote(app, daily_promotion_limit=1)
        assert promoted_paper_ids(app) == {read}
        assert load_shortlist_place(app.connection, repeated, topic.topic_id) is None
        places = [load_shortlist_place(app.connection, paper_id, topic.topic_id) for paper_id in others]
        assert sum(place is not None and place.inclusion == ShortlistInclusion.TOP for place in places) == 3
    app.close()


def test_under_the_write_lock_only_the_papers_the_selection_reaches_are_looked_up(tmp_path, monkeypatch):
    app = build_in_process_app(tmp_path / "home", topics_toml=TOPIC_TOML)
    papers = [(f"Study {number}", f"Robot plan number {number}.") for number in range(9)]
    ids = [add_candidate(app, number, title, abstract) for number, (title, abstract) in enumerate(papers)]
    text_hashes = [hash_model_input_text(build_screening_document_text(title, abstract)) for title, abstract in papers]
    app.connection.commit()
    rate(app, {ids[0]: 4, ids[1]: 1, ids[2]: 3})
    screen_and_promote(app, daily_promotion_limit=1)
    assert promoted_paper_ids(app) == {ids[0]}
    looked_up: dict[str, set[str]] = {"before the lock": set(), "under the lock": set()}

    def recorded(connection, embedder_identity, asked_hashes):
        looked_up["under the lock" if connection.in_transaction else "before the lock"] |= asked_hashes
        return load_cached_vectors(connection, embedder_identity, asked_hashes)

    monkeypatch.setattr(review_promotion, "load_cached_vectors", recorded)
    screen_and_promote(app, daily_promotion_limit=9)
    assert promoted_paper_ids(app) == {ids[0], ids[2]}
    assert looked_up == {"before the lock": {text_hashes[0]}, "under the lock": {text_hashes[2]}}
    app.close()
