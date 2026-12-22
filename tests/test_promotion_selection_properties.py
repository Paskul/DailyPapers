"""Properties of the promotion step on pools like real ones: thousands of candidates whose fused scores lie close together
at the top and whose relevant papers are all similar to each other.

1. With no near-duplicates present, the promoted set is the best-ranked set (no rule reaches far down the ranking).
2. A near-duplicate (similarity at least `duplicate_similarity` to a paper taken) never takes a slot; the next paper in
   the ranking does.
3. With triage on, the order is the rating first and the fused score within a rating; similarity never outweighs a
   rating; nothing rated below the minimum is promoted, not even when the model is away (fallback).
4. With triage off, the selection is exactly the one of a reference implementation that has no triage stage (a copy
   kept in tests/fixtures, run on random inputs), given the same settings.
"""

from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from paperwatch.config import ScreeningSettings
from paperwatch.pipeline.screening.promotion_diversity import RedundancyTracker
from paperwatch.pipeline.screening.promotion_selection import (
    PromotionCandidate,
    PromotionReason,
    SlotsAvailable,
    compute_slots_available,
    select_papers_for_promotion,
)
from paperwatch.pipeline.screening.rated_promotion_selection import (
    TriageSelectionRules,
    select_rated_papers_for_promotion,
)

DEFAULTS = ScreeningSettings()
POOL_SIZE = 5000
DIMENSIONS = 64


def _reference_selection_module() -> ModuleType:
    path = Path(__file__).parent / "fixtures" / "promotion_selection_without_triage.py"
    spec = importlib.util.spec_from_file_location("promotion_selection_without_triage", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


def similar_vectors(paper_ids: list[str], spread: float, seed: int) -> dict[str, np.ndarray]:
    """Unit vectors that all lie near one direction: pairwise cosines around 1 / (1 + spread^2)."""
    generator = np.random.default_rng(seed)
    centre = generator.standard_normal(DIMENSIONS)
    centre /= np.linalg.norm(centre)
    vectors = {}
    for paper_id in paper_ids:
        noise = generator.standard_normal(DIMENSIONS)
        vector = centre + spread * noise / np.linalg.norm(noise)
        vectors[paper_id] = vector / np.linalg.norm(vector)
    return vectors


def large_flat_pool(new_release_ranks: frozenset[int] = frozenset()) -> list[PromotionCandidate]:
    """POOL_SIZE candidates of one topic; rank r (1-based) has the pool percentile 1 - r / POOL_SIZE, so rank 1 and
    rank 130 differ by 0.026, as at the top of a real pool of that size."""
    return [
        PromotionCandidate(
            f"p{rank:05d}",
            {"t": 1.0 - rank / POOL_SIZE},
            {"t": 0.5},
            is_new_release=rank in new_release_ranks,
        )
        for rank in range(1, POOL_SIZE + 1)
    ]


def default_slots(topic_ids: tuple[str, ...] = ("t",)) -> SlotsAvailable:
    return compute_slots_available(
        active_topic_ids=topic_ids,
        daily_promotion_limit=DEFAULTS.daily_promotion_limit,
        near_cutoff_promotions=DEFAULTS.near_cutoff_promotions,
        regular_promotions_today=0,
        near_cutoff_promotions_today=0,
        topic_share_promotions_today_by_topic_id={},
        new_release_share=DEFAULTS.new_release_share,
    )


def select_with_defaults(
    candidates: list[PromotionCandidate], tracker: RedundancyTracker, slots: SlotsAvailable | None = None
) -> list[str]:
    decisions = select_papers_for_promotion(
        candidates,
        slots or default_slots(),
        DEFAULTS.minimum_screening_score,
        DEFAULTS.minimum_unnormalized_score,
        diversity=DEFAULTS.diversity,
        redundancy_tracker=tracker,
        new_release_minimum_score=DEFAULTS.new_release_minimum_score,
        new_release_rank_window=DEFAULTS.new_release_rank_window,
        duplicate_similarity=DEFAULTS.duplicate_similarity,
    )
    return [decision.paper_id for decision in decisions]


def test_on_a_large_pool_of_mutually_similar_papers_the_defaults_promote_the_best_ranked_set():
    candidates = large_flat_pool(new_release_ranks=frozenset({93, 134, 177, 195, 231, 340}))
    vectors = similar_vectors([candidate.paper_id for candidate in candidates], spread=0.35, seed=1)
    top = [candidate.paper_id for candidate in candidates[:300]]
    similarities = [float(vectors[a] @ vectors[b]) for a in top[:60] for b in top[:60] if a < b]
    assert 0.8 < min(similarities) and max(similarities) < DEFAULTS.duplicate_similarity  # similar, no duplicates
    promoted = select_with_defaults(candidates, RedundancyTracker(vectors.get, {}))
    assert set(promoted) == set(top[: DEFAULTS.daily_promotion_limit])


def test_the_old_diversity_default_on_the_same_pool_reaches_far_down_the_ranking():
    """Why diversity is off by default (and why the large-pool benchmark guards it)."""
    candidates = large_flat_pool()
    vectors = similar_vectors([candidate.paper_id for candidate in candidates], spread=0.35, seed=1)
    decisions = select_papers_for_promotion(
        candidates,
        default_slots(),
        0.0,
        diversity=0.3,
        redundancy_tracker=RedundancyTracker(vectors.get, {}),
    )
    worst_rank = max(int(decision.paper_id[1:]) for decision in decisions)
    assert worst_rank > DEFAULTS.daily_promotion_limit + 5


def test_a_near_duplicate_never_takes_a_slot_and_the_next_paper_does():
    candidates = large_flat_pool()
    paper_ids = [candidate.paper_id for candidate in candidates]
    vectors = similar_vectors(paper_ids, spread=0.35, seed=2)
    vectors["p00002"] = vectors["p00001"].copy()  # rank 2 is the same text as rank 1
    taken = {"read-before": vectors["p00005"].copy()}  # rank 5 repeats a paper read earlier
    promoted = select_with_defaults(candidates, RedundancyTracker(vectors.get, taken))
    assert "p00002" not in promoted and "p00005" not in promoted
    assert set(promoted) == set(paper_ids[:32]) - {"p00002", "p00005"}


def test_new_releases_far_down_the_ranking_take_no_reserved_slot_and_those_near_the_top_do():
    candidates = large_flat_pool(new_release_ranks=frozenset({40, 200}))
    vectors = similar_vectors([candidate.paper_id for candidate in candidates], spread=0.35, seed=3)
    decisions = select_papers_for_promotion(
        candidates,
        default_slots(),
        0.0,
        redundancy_tracker=RedundancyTracker(vectors.get, {}),
        new_release_minimum_score=DEFAULTS.new_release_minimum_score,
        new_release_rank_window=DEFAULTS.new_release_rank_window,
        duplicate_similarity=DEFAULTS.duplicate_similarity,
    )
    new_releases = [
        decision.paper_id for decision in decisions if decision.promotion_reason == PromotionReason.NEW_RELEASE
    ]
    assert new_releases == ["p00040"]  # rank 40 lies within 2 x the topic's share of 27; rank 200 does not


# Promotion by rating


def rated_selection(
    candidates: list[PromotionCandidate],
    ratings: dict[str, dict[str, int]],
    *,
    slots: SlotsAvailable | None = None,
    fallback: frozenset[str] = frozenset(),
    tracker: RedundancyTracker | None = None,
) -> list[str]:
    decisions = select_rated_papers_for_promotion(
        candidates,
        slots or default_slots(),
        0.0,
        ratings=ratings,
        rules=TriageSelectionRules(minimum_rating=2, fallback_topic_ids=fallback),
        duplicate_similarity=DEFAULTS.duplicate_similarity,
        redundancy_tracker=tracker,
    )
    assert all(decision.promotion_reason != PromotionReason.NEAR_CUTOFF for decision in decisions)
    return [decision.paper_id for decision in decisions]


def test_with_triage_the_rating_comes_first_and_the_fused_order_within_a_rating():
    candidates = large_flat_pool()
    generator = random.Random(4)
    ratings = {candidate.paper_id: {"t": generator.randint(0, 4)} for candidate in candidates[:90]}
    vectors = similar_vectors([candidate.paper_id for candidate in candidates], spread=0.35, seed=4)
    promoted = rated_selection(candidates, ratings, tracker=RedundancyTracker(vectors.get, {}))
    expected = sorted(
        (paper_id for paper_id, rating in ratings.items() if rating["t"] >= 2),
        key=lambda paper_id: (-ratings[paper_id]["t"], paper_id),
    )[: DEFAULTS.daily_promotion_limit - DEFAULTS.near_cutoff_promotions]
    assert promoted == expected


def test_similarity_never_outweighs_a_rating():
    candidates = large_flat_pool()[:10]
    paper_ids = [candidate.paper_id for candidate in candidates]
    vectors = similar_vectors(paper_ids, spread=0.05, seed=5)  # all at about 0.997: near-duplicates of each other
    vectors["p00010"] = -vectors["p00001"]  # the one paper unlike the others, rated lower
    ratings = {"p00001": {"t": 4}, "p00002": {"t": 4}, "p00010": {"t": 3}}
    promoted = rated_selection(candidates, ratings, slots=_slots(2), tracker=RedundancyTracker(vectors.get, {}))
    # p00002 is a near-duplicate of p00001 (skipped by the duplicate rule, never by a trade-off); then the rating 3
    assert promoted == ["p00001", "p00010"]
    distinct = similar_vectors(paper_ids, spread=0.35, seed=6)
    distinct["p00010"] = -distinct["p00001"]
    assert rated_selection(candidates, ratings, slots=_slots(2), tracker=RedundancyTracker(distinct.get, {})) == [
        "p00001",
        "p00002",
    ]


def _slots(count: int, topic_ids: tuple[str, ...] = ("t",)) -> SlotsAvailable:
    return compute_slots_available(
        active_topic_ids=topic_ids,
        daily_promotion_limit=count,
        near_cutoff_promotions=0,
        regular_promotions_today=0,
        near_cutoff_promotions_today=0,
        topic_share_promotions_today_by_topic_id={},
    )


def test_below_the_minimum_is_never_promoted_and_unfilled_slots_stay_empty():
    candidates = large_flat_pool()[:50]
    ratings = {candidate.paper_id: {"t": 1} for candidate in candidates}
    ratings["p00030"] = {"t": 2}
    assert rated_selection(candidates, ratings) == ["p00030"]
    assert rated_selection(candidates, {}) == []  # no rating: nothing is read (until the fallback)


def test_in_fallback_unrated_papers_follow_the_rated_ones_and_low_ratings_stay_out():
    candidates = large_flat_pool()[:50]
    ratings = {"p00001": {"t": 0}, "p00002": {"t": 1}, "p00040": {"t": 3}}
    promoted = rated_selection(candidates, ratings, slots=_slots(5), fallback=frozenset({"t"}))
    assert promoted == ["p00040", "p00003", "p00004", "p00005", "p00006"]


def test_a_new_release_rated_3_takes_the_reserved_share_first_and_one_rated_2_does_not():
    candidates = large_flat_pool(new_release_ranks=frozenset({45, 50}))[:60]
    ratings = {candidate.paper_id: {"t": 4} for candidate in candidates}
    ratings["p00045"] = {"t": 3}
    ratings["p00050"] = {"t": 2}
    slots = default_slots()
    decisions = select_rated_papers_for_promotion(
        candidates, slots, 0.0, ratings=ratings, rules=TriageSelectionRules(minimum_rating=2)
    )
    assert (decisions[0].paper_id, decisions[0].promotion_reason) == ("p00045", PromotionReason.NEW_RELEASE)
    assert "p00050" not in {decision.paper_id for decision in decisions}  # 2 does not outrank the papers rated 4


def test_a_topic_whose_papers_are_unrated_leaves_its_share_to_the_spare_step_of_other_topics():
    candidates = [PromotionCandidate(f"a{index}", {"a": 0.9 - index / 100}) for index in range(5)] + [
        PromotionCandidate(f"b{index}", {"b": 0.95 - index / 100}) for index in range(5)
    ]
    ratings = {f"a{index}": {"a": 3} for index in range(5)}
    promoted = rated_selection(candidates, ratings, slots=_slots(4, ("a", "b")))
    assert promoted == ["a0", "a1", "a2", "a3"]


# With triage off: exactly the selection of the reference implementation that has no triage stage


@pytest.mark.parametrize("seed", range(40))
def test_with_triage_off_the_selection_equals_the_reference_without_a_triage_stage(seed: int):
    reference = _reference_selection_module()
    generator = random.Random(seed)
    topic_ids = tuple(f"t{index}" for index in range(generator.randint(1, 3)))
    candidates = []
    for index in range(generator.randint(0, 80)):
        topics = generator.sample(topic_ids, generator.randint(1, len(topic_ids)))
        candidates.append(
            PromotionCandidate(
                f"p{index:03d}",
                {topic_id: round(generator.random(), 3) for topic_id in topics},
                {topic_id: generator.random() for topic_id in topics},
                is_new_release=generator.random() < 0.2,
            )
        )
    limit = generator.randint(0, 20)
    slot_arguments = {
        "active_topic_ids": topic_ids,
        "daily_promotion_limit": limit,
        "near_cutoff_promotions": generator.randint(0, limit),
        "regular_promotions_today": generator.randint(0, 3),
        "near_cutoff_promotions_today": generator.randint(0, 1),
        "topic_share_promotions_today_by_topic_id": {topic_ids[0]: generator.randint(0, 2)},
        "topic_priorities": {topic_id: generator.choice([0.5, 1.0, 2.0]) for topic_id in topic_ids},
        "new_release_share": generator.choice([0.0, 0.33, 1.0]),
    }
    diversity = generator.choice([0.0, 0.0, 0.3])
    vectors = similar_vectors([candidate.paper_id for candidate in candidates], spread=0.5, seed=seed)
    partners = {"p001": frozenset({"p002"}), "p002": frozenset({"p001"})}
    arguments = {
        "minimum_screening_score": generator.choice([0.0, 0.3]),
        "minimum_unnormalized_score": generator.choice([0.0, 0.2]),
        "diversity": diversity,
        "new_release_minimum_score": generator.choice([0.5, 0.9]),
        "possible_match_partners": partners,
    }
    now = select_papers_for_promotion(
        list(candidates),
        compute_slots_available(**slot_arguments),  # type: ignore[arg-type]
        redundancy_tracker=RedundancyTracker(vectors.get, {}) if vectors else None,
        **arguments,  # type: ignore[arg-type]
    )
    expected = reference.select_papers_for_promotion(
        [reference.PromotionCandidate(**vars(candidate)) for candidate in candidates],
        reference.compute_slots_available(**slot_arguments),
        redundancy_tracker=RedundancyTracker(vectors.get, {}) if vectors else None,
        **arguments,
    )
    assert [(d.paper_id, d.promotion_reason.value, d.selecting_topic_id, d.selection_value) for d in now] == [
        (d.paper_id, d.promotion_reason.value, d.selecting_topic_id, d.selection_value) for d in expected
    ]


def test_the_frozen_copy_is_the_selection_as_it_was():
    """The reference has no triage stage; the real function differs from it only in these parameters."""
    import inspect

    reference = _reference_selection_module()
    added = set(inspect.signature(select_papers_for_promotion).parameters) - set(
        inspect.signature(reference.select_papers_for_promotion).parameters
    )
    assert added == {"duplicate_similarity", "new_release_rank_window", "notebook"}
