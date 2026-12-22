"""Which candidates get today's reading slots: a pure function of ratings, scores and slots.

The slots are divided across the active topics before anything else decides (promotion_selection.py). Then:
  * A paper may be chosen for a topic only with a current rating of its abstract for that topic of at least
    `minimum_rating`, a fused score for the topic of at least `minimum_screening_score` (a relative position), and a
    raw score of at least `minimum_unnormalized_score` (an absolute floor; 0 = off). Among those the order is the
    rating first, then the fused score, then the paper id, so the same inputs always give the same selection. Nothing
    else reorders them: neither the score nor similarity is traded against the rating.
  * 0. New releases: up to the topic's reserved share goes first to its new releases rated at least
       NEW_RELEASE_MINIMUM_RATING (3, "likely to change what a reader concludes"; never below `minimum_rating`), best
       rating first. A new release rated lower competes with every other paper by rating (which new releases are
       rated at all is the short list's new-release window). A reserved slot without such a paper returns to the
       topic's share.
    1. Topic shares: the topics pick in turns, each its best remaining paper, so a paper wanted by two topics is
       taken by the first to reach it, not counted twice. What a topic cannot use becomes spare.
    2. Spare slots, by each paper's best (rating, fused score) over its topics.
  * Near-duplicates: a candidate whose similarity to a paper already read, promoted or chosen in this run reaches
    `duplicate_similarity` is skipped (two records of the same text, or two papers saying the same thing;
    near_duplicates.py), and of two possible copies (`possible_match_partners`, storage/promotion_exclusions.py) only
    the first chosen is promoted.
  * The daily limit is a ceiling, not a quota: a slot no sufficiently rated paper can fill stays empty. What the
    short lists miss shows in their exploration sample, which is rated and promoted like any other paper.
  * A candidate without an abstract and without a text to read is noted where a step reaches it, never chosen
    (title_only_notes.py): it takes no slot and the step goes on.
  * Fallback (`fallback_topic_ids`): for a topic whose short-listed papers waited unrated too long (the model is
    away), its unrated papers become eligible too, after every sufficiently rated one, in fused order. A paper rated
    below the minimum stays out even then.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from paperwatch.pipeline.screening.near_duplicates import RedundancyTracker
from paperwatch.pipeline.screening.promotion_selection import (
    PromotionCandidate,
    PromotionDecision,
    PromotionReason,
    SlotsAvailable,
)
from paperwatch.pipeline.screening.title_only_notes import TitleOnlyNotebook

NEW_RELEASE_MINIMUM_RATING = 3  # a reserved slot must earn its place: background (2) does not jump the queue
UNRATED_IN_FALLBACK_TIER = -1  # below every rating: unrated papers of a topic in fallback come after the rated ones


@dataclass(frozen=True)
class TriageSelectionRules:
    minimum_rating: int
    fallback_topic_ids: frozenset[str] = frozenset()


def select_rated_papers_for_promotion(
    candidates: list[PromotionCandidate],
    slots: SlotsAvailable,
    minimum_screening_score: float,
    minimum_unnormalized_score: float = 0.0,
    *,
    ratings: Mapping[str, Mapping[str, int]],
    rules: TriageSelectionRules,
    duplicate_similarity: float = 1.0,
    redundancy_tracker: RedundancyTracker | None = None,
    possible_match_partners: Mapping[str, frozenset[str]] | None = None,
    notebook: TitleOnlyNotebook | None = None,
) -> list[PromotionDecision]:
    """Today's promotions in the order chosen (module docstring). `ratings` is {paper id: {topic id: rating}} of the
    current ratings only. Without a tracker (or with `duplicate_similarity` 1) no candidate is a near-duplicate. With
    a `notebook`, a candidate it lists as having nothing to read is noted (or skipped) where the selection reaches it
    and takes no slot (title_only_notes.py)."""
    decisions: list[PromotionDecision] = []
    unavailable: set[str] = set()
    partners = possible_match_partners or {}
    tracker = redundancy_tracker if duplicate_similarity < 1.0 else None

    def tier(candidate: PromotionCandidate, topic_id: str) -> int | None:
        """The candidate's rating tier for the topic; None: it may not be chosen for it."""
        if topic_id not in candidate.score_by_topic_id:
            return None
        if candidate.score_by_topic_id[topic_id] < minimum_screening_score or (
            minimum_unnormalized_score > 0
            and candidate.unnormalized_score_by_topic_id.get(topic_id, 0.0) < minimum_unnormalized_score
        ):
            return None
        rating = ratings.get(candidate.paper_id, {}).get(topic_id)
        if rating is not None:
            return rating if rating >= rules.minimum_rating else None
        return UNRATED_IN_FALLBACK_TIER if topic_id in rules.fallback_topic_ids else None

    def available(candidate: PromotionCandidate, topic_id: str) -> bool:
        if candidate.paper_id in unavailable:
            return False
        if tracker is not None and tracker.redundancy(candidate.paper_id) >= duplicate_similarity:
            unavailable.add(candidate.paper_id)  # similarity to the taken papers only grows
            return False
        if notebook is not None and notebook.has_nothing_to_read(candidate.paper_id):
            notebook.note_or_skip(candidate.paper_id, topic_id)  # reached: a note, never a reading
            unavailable.add(candidate.paper_id)
            return False
        return True

    def select(candidate: PromotionCandidate, reason: PromotionReason, topic_id: str) -> None:
        decisions.append(
            PromotionDecision(
                candidate.paper_id,
                reason,
                topic_id,
                candidate.best_topic_id,
                candidate.best_score,
                redundancy=tracker.redundancy(candidate.paper_id) if tracker else 0.0,
                most_similar_taken_paper_id=tracker.most_similar_taken_paper_id(candidate.paper_id)
                if tracker
                else None,
            )
        )
        unavailable.add(candidate.paper_id)
        unavailable.update(partners.get(candidate.paper_id, ()))
        if tracker:
            tracker.take(candidate.paper_id)

    def first_available(ranking: list[PromotionCandidate], topic_id: str) -> PromotionCandidate | None:
        return next((candidate for candidate in ranking if available(candidate, topic_id)), None)

    ranked_by_topic: dict[str, list[PromotionCandidate]] = {}
    tier_by_topic: dict[str, dict[str, int]] = {}
    for topic_id in slots.remaining_share_by_topic_id:
        tiers = {
            candidate.paper_id: candidate_tier
            for candidate in candidates
            if (candidate_tier := tier(candidate, topic_id)) is not None
        }
        tier_by_topic[topic_id] = tiers
        ranked_by_topic[topic_id] = sorted(
            (candidate for candidate in candidates if candidate.paper_id in tiers),
            key=lambda candidate, topic=topic_id, tiers=tiers: (  # type: ignore[misc]
                -tiers[candidate.paper_id],
                -candidate.score_by_topic_id[topic],
                candidate.paper_id,
            ),
        )
    share_left = dict(slots.remaining_share_by_topic_id)
    slots_left = slots.remaining_slots

    # 0. New releases with a sufficient rating, in turns, within each topic's share.
    new_release_left = {
        topic_id: min(share_left[topic_id], slots.remaining_new_release_by_topic_id.get(topic_id, 0))
        for topic_id in share_left
    }
    new_releases_by_topic = {
        topic_id: [
            candidate
            for candidate in ranking
            if candidate.is_new_release
            and tier_by_topic[topic_id][candidate.paper_id] >= max(rules.minimum_rating, NEW_RELEASE_MINIMUM_RATING)
        ]
        for topic_id, ranking in ranked_by_topic.items()
    }
    while slots_left > 0 and any(left > 0 for left in new_release_left.values()):
        for topic_id, topic_new_releases in new_releases_by_topic.items():
            if new_release_left[topic_id] == 0 or slots_left == 0:
                continue
            new_pick = first_available(topic_new_releases, topic_id)
            if new_pick is None:
                new_release_left[topic_id] = 0
                continue
            select(new_pick, PromotionReason.NEW_RELEASE, topic_id)
            new_release_left[topic_id] -= 1
            share_left[topic_id] -= 1
            slots_left -= 1

    # 1. Topic shares, in turns.
    while slots_left > 0:
        picked_in_this_turn = False
        for topic_id, ranking in ranked_by_topic.items():
            if share_left[topic_id] == 0 or slots_left == 0:
                continue
            topic_pick = first_available(ranking, topic_id)
            if topic_pick is None:
                share_left[topic_id] = 0
                continue
            select(topic_pick, PromotionReason.TOPIC_SHARE, topic_id)
            share_left[topic_id] -= 1
            slots_left -= 1
            picked_in_this_turn = True
        if not picked_in_this_turn:
            break

    # 2. Spare slots by each paper's best (tier, score) over the topics it may be chosen for.
    spare_order: list[tuple[tuple[int, float, str], str, PromotionCandidate]] = []
    for candidate in candidates:
        options = [
            (-tiers[candidate.paper_id], -candidate.score_by_topic_id[topic_id], topic_id)
            for topic_id, tiers in tier_by_topic.items()
            if candidate.paper_id in tiers
        ]
        if options:
            best_option = min(options)
            spare_order.append(((best_option[0], best_option[1], candidate.paper_id), best_option[2], candidate))
    for _key, topic_id, candidate in sorted(spare_order, key=lambda item: item[0]):
        if slots_left == 0:
            break
        if available(candidate, topic_id):
            select(candidate, PromotionReason.SPARE_SLOT, topic_id)
            slots_left -= 1
    return decisions
