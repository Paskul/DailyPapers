"""Properties of the promotion step on pools like real ones: thousands of candidates whose fused scores lie close together
at the top and whose relevant papers are all similar to each other.

1. In fallback (no rating, no near-duplicates), the promoted set is the best-ranked set: no rule reaches far down the
   ranking.
2. A near-duplicate (similarity at least `duplicate_similarity` to a paper taken) never takes a slot; the next paper in
   the ranking does.
3. The order is the rating first and the fused score within a rating; similarity never outweighs a rating; nothing
   rated below the minimum is promoted, not even when the model is away (fallback).
"""

from __future__ import annotations

import random

import numpy as np

from paperwatch.config import ScreeningSettings
from paperwatch.pipeline.screening.near_duplicates import RedundancyTracker
from paperwatch.pipeline.screening.promotion_selection import (
    PromotionCandidate,
    PromotionReason,
    SlotsAvailable,
    compute_slots_available,
)
from paperwatch.pipeline.screening.rated_promotion_selection import (
    TriageSelectionRules,
    select_rated_papers_for_promotion,
)

DEFAULTS = ScreeningSettings()
POOL_SIZE = 5000
DIMENSIONS = 64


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
        promotions_today=0,
        topic_share_promotions_today_by_topic_id={},
        new_release_share=DEFAULTS.new_release_share,
    )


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
        DEFAULTS.minimum_screening_score,
        DEFAULTS.minimum_unnormalized_score,
        ratings=ratings,
        rules=TriageSelectionRules(minimum_rating=2, fallback_topic_ids=fallback),
        duplicate_similarity=DEFAULTS.duplicate_similarity,
        redundancy_tracker=tracker,
    )
    return [decision.paper_id for decision in decisions]


# Promotion by the ranking alone: a topic in fallback


def test_on_a_large_pool_of_mutually_similar_papers_the_defaults_promote_the_best_ranked_set():
    candidates = large_flat_pool(new_release_ranks=frozenset({93, 134, 177, 195, 231, 340}))
    vectors = similar_vectors([candidate.paper_id for candidate in candidates], spread=0.35, seed=1)
    top = [candidate.paper_id for candidate in candidates[:300]]
    similarities = [float(vectors[a] @ vectors[b]) for a in top[:60] for b in top[:60] if a < b]
    assert 0.8 < min(similarities) and max(similarities) < DEFAULTS.duplicate_similarity  # similar, no duplicates
    promoted = rated_selection(candidates, {}, fallback=frozenset({"t"}), tracker=RedundancyTracker(vectors.get, {}))
    assert promoted == top[: DEFAULTS.daily_promotion_limit]


def test_a_near_duplicate_never_takes_a_slot_and_the_next_paper_does():
    candidates = large_flat_pool()
    paper_ids = [candidate.paper_id for candidate in candidates]
    vectors = similar_vectors(paper_ids, spread=0.35, seed=2)
    vectors["p00002"] = vectors["p00001"].copy()  # rank 2 is the same text as rank 1
    taken = {"read-before": vectors["p00005"].copy()}  # rank 5 repeats a paper read earlier
    promoted = rated_selection(candidates, {}, fallback=frozenset({"t"}), tracker=RedundancyTracker(vectors.get, taken))
    assert "p00002" not in promoted and "p00005" not in promoted
    assert set(promoted) == set(paper_ids[:32]) - {"p00002", "p00005"}


# Promotion by rating


def test_the_rating_comes_first_and_the_fused_order_within_a_rating():
    candidates = large_flat_pool()
    generator = random.Random(4)
    ratings = {candidate.paper_id: {"t": generator.randint(0, 4)} for candidate in candidates[:90]}
    vectors = similar_vectors([candidate.paper_id for candidate in candidates], spread=0.35, seed=4)
    promoted = rated_selection(candidates, ratings, tracker=RedundancyTracker(vectors.get, {}))
    expected = sorted(
        (paper_id for paper_id, rating in ratings.items() if rating["t"] >= 2),
        key=lambda paper_id: (-ratings[paper_id]["t"], paper_id),
    )[: DEFAULTS.daily_promotion_limit]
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
        promotions_today=0,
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
