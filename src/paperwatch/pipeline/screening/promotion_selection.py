"""Which screened candidates get today's review slots: a pure function of scores and remaining slots.

Slots are divided across the active topics BEFORE score decides:
  0. New releases. Up to `new_release_share` of each topic's share is reserved for the topic's best NEW RELEASES
     (a paper still inside its seven-day fresh window, paperwatch.core.publication_dates.classify_release: the
     definition the reading queue's class 1 uses) whose fused score for the topic reaches `new_release_minimum_score`
     (and the usual minimum). Topics pick them in turns, before the shares; a reserved slot that finds no such paper
     returns to the topic's share. With the share at 0 nothing is reserved and the selection is the one below.
  1. Topic shares. The day's regular slots (daily limit minus the near-cutoff picks) are split across the active
     topics in proportion to their priority (default 1 each, so evenly), rounded down; each topic's share for this
     run is its daily share minus what it already took today. Topics pick
     in turns (round robin), each taking its highest-scoring remaining candidate whose score FOR THAT TOPIC reaches
     the minimum, so a paper wanted by two topics is taken by the first to reach it, not counted twice.
  2. Spare slots. Regular slots a share could not use (too few qualifying candidates, or the remainder of the even
     split) are filled by the best remaining candidates by their best-topic score, again above the minimum.
  3. Near the cutoff. Up to `near_cutoff_slots` more go to the best candidates that were NOT selected, whatever the
     minimum: they sit just below the cutoff and show what the filter misses (they calibrate the minimum).
"Reaches the minimum" means both: the fused score reaches `minimum_screening_score` (a relative position)
and the raw score reaches `minimum_unnormalized_score` (an absolute floor; 0 = off). The fused score ranks a
paper within today's candidates, so on a day without a relevant paper the best of the rest still fills the slots;
the absolute floor stops that.
With diversity above 0 (promotion_diversity.py), steps 1 and 2 take the qualifying candidate with the best
maximal-marginal-relevance value instead of the best score, so a near-duplicate of a paper already taken yields its
slot (step 0 likewise); step 3 stays by score, because it measures what the cutoff misses. Ties are broken by paper id,
so the same inputs always give the same selection.
Two candidates that may be the same work (`possible_match_partners`, storage/promotion_exclusions.py) are never both
chosen: once one is selected, the other is skipped by every step. Likewise a near-duplicate: a candidate whose
similarity to a paper already read, promoted or chosen reaches `duplicate_similarity` is skipped by every step. This,
not diversity, is what keeps two records of one text from taking two slots: diversity (maximal marginal relevance) is
off by default, because on a large pool the fused percentiles are flat at the top while papers of one topic are all
similar, so its redundancy term reaches far down the ranking.
A candidate without an abstract and without a text to read is noted where a step reaches it, never chosen: it takes
no slot and the step goes on (title_only_notes.py).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum

from paperwatch.pipeline.screening.promotion_diversity import RedundancyTracker, selection_value
from paperwatch.pipeline.screening.title_only_notes import TitleOnlyNotebook


class PromotionReason(StrEnum):
    NEW_RELEASE = "new_release"
    TOPIC_SHARE = "topic_share"
    SPARE_SLOT = "spare_slot"
    NEAR_CUTOFF = "near_cutoff"


@dataclass(frozen=True)
class PromotionCandidate:
    paper_id: str
    score_by_topic_id: dict[str, float]  # pool-normalized (paperwatch.pipeline.screening.signal_normalization)
    unnormalized_score_by_topic_id: dict[str, float] = field(default_factory=dict)  # raw, for the absolute floor
    is_new_release: bool = False  # inside its fresh window (step 0 of the module docstring)

    @property
    def best_topic_id(self) -> str:
        return min(self.score_by_topic_id, key=lambda topic_id: (-self.score_by_topic_id[topic_id], topic_id))

    @property
    def best_score(self) -> float:
        return self.score_by_topic_id[self.best_topic_id]


@dataclass(frozen=True)
class PromotionDecision:
    paper_id: str
    promotion_reason: PromotionReason
    selecting_topic_id: str  # the topic whose share or score selected the paper
    best_topic_id: str
    screening_score: float  # best-topic score
    redundancy: float = 0.0  # largest similarity to a paper taken before it (0 without diversity)
    most_similar_taken_paper_id: str | None = None
    selection_value: float | None = None  # the MMR value it won its slot with (None: chosen by score)


@dataclass(frozen=True)
class SlotsAvailable:
    """What is left of today's slots (the caller derives it from today's promotions)."""

    remaining_share_by_topic_id: dict[str, int]  # per active topic, may be 0
    remaining_regular_slots: int  # shares + spare, for this run
    remaining_near_cutoff_slots: int
    # Per topic, the part of its remaining share reserved for new releases (step 0); empty or 0 = none.
    remaining_new_release_by_topic_id: dict[str, int] = field(default_factory=dict)
    daily_share_by_topic_id: dict[str, int] = field(default_factory=dict)  # each topic's whole share of the day


def _ranking_order_for_topic(topic_id: str) -> Callable[[PromotionCandidate], tuple[float, str]]:
    """Sort key for one topic's ranking: its best score first, then the paper id (the same order every run)."""

    def ranking_order(candidate: PromotionCandidate) -> tuple[float, str]:
        return (-candidate.score_by_topic_id[topic_id], candidate.paper_id)

    return ranking_order


def _constant_topic(topic_id: str) -> Callable[[PromotionCandidate], str]:
    def topic_of(_candidate: PromotionCandidate) -> str:
        return topic_id

    return topic_of


def _score_for_topic(topic_id: str) -> Callable[[PromotionCandidate], float]:
    def score_for_topic(candidate: PromotionCandidate) -> float:
        return candidate.score_by_topic_id[topic_id]

    return score_for_topic


def split_by_priority(total: int, topic_ids: tuple[str, ...], topic_priorities: dict[str, float]) -> dict[str, int]:
    """Each topic's whole share of `total`, proportional to its priority (missing: 1), rounded down."""
    weights = {topic_id: topic_priorities.get(topic_id, 1.0) for topic_id in topic_ids}
    weight_sum = sum(weights.values())
    if weight_sum <= 0:
        return dict.fromkeys(topic_ids, 0)
    return {topic_id: math.floor(total * weight / weight_sum + 1e-9) for topic_id, weight in weights.items()}


def compute_slots_available(
    *,
    active_topic_ids: tuple[str, ...],
    daily_promotion_limit: int,
    near_cutoff_promotions: int,
    regular_promotions_today: int,
    near_cutoff_promotions_today: int,
    topic_share_promotions_today_by_topic_id: dict[str, int],
    topic_priorities: dict[str, float] | None = None,
    new_release_share: float = 0.0,
    new_release_promotions_today_by_topic_id: dict[str, int] | None = None,
) -> SlotsAvailable:
    """`topic_priorities` weights each topic's share (a missing topic counts 1; None: all equal). Of each topic's daily
    share, floor(share x `new_release_share`) is reserved for new releases, less those it promoted today (both kinds
    of promotion count against the topic's share)."""
    daily_regular_slots = daily_promotion_limit - near_cutoff_promotions
    remaining_regular_slots = max(0, daily_regular_slots - regular_promotions_today)
    daily_share_by_topic_id = split_by_priority(daily_regular_slots, active_topic_ids, topic_priorities or {})
    remaining_share_by_topic_id = {
        topic_id: max(0, daily_share_by_topic_id[topic_id] - topic_share_promotions_today_by_topic_id.get(topic_id, 0))
        for topic_id in active_topic_ids
    }
    new_release_today = new_release_promotions_today_by_topic_id or {}
    remaining_new_release_by_topic_id = {
        topic_id: min(
            remaining_share_by_topic_id[topic_id],
            max(
                0,
                math.floor(daily_share_by_topic_id[topic_id] * new_release_share + 1e-9)
                - new_release_today.get(topic_id, 0),
            ),
        )
        for topic_id in active_topic_ids
    }
    return SlotsAvailable(
        remaining_share_by_topic_id=remaining_share_by_topic_id,
        remaining_regular_slots=remaining_regular_slots,
        remaining_near_cutoff_slots=max(0, near_cutoff_promotions - near_cutoff_promotions_today),
        remaining_new_release_by_topic_id=remaining_new_release_by_topic_id,
        daily_share_by_topic_id=daily_share_by_topic_id,
    )


def select_papers_for_promotion(
    candidates: list[PromotionCandidate],
    slots: SlotsAvailable,
    minimum_screening_score: float,
    minimum_unnormalized_score: float = 0.0,
    *,
    diversity: float = 0.0,
    redundancy_tracker: RedundancyTracker | None = None,
    new_release_minimum_score: float = 1.0,
    possible_match_partners: Mapping[str, frozenset[str]] | None = None,
    duplicate_similarity: float = 1.0,
    new_release_rank_window: float | None = None,
    notebook: TitleOnlyNotebook | None = None,
) -> list[PromotionDecision]:
    """Today's promotions in the order they were chosen (module docstring). Without a tracker, or with diversity 0,
    every pick is by score. The slots reserved for new releases are in `slots`. With a tracker, a candidate whose
    similarity to a paper already taken reaches `duplicate_similarity` (below 1) is skipped as a near-duplicate. With
    `new_release_rank_window`, a new release must also rank within the best window x the topic's daily share. With a
    `notebook`, a candidate it lists as having nothing to read is noted (or skipped) where the selection reaches it,
    for the topic it was reached for, and takes no slot (title_only_notes.py)."""
    scored_candidates = [candidate for candidate in candidates if candidate.score_by_topic_id]
    decisions: list[PromotionDecision] = []
    # Papers that may no longer be chosen: the selected ones and their possible matches.
    unavailable_paper_ids: set[str] = set()
    partners = possible_match_partners or {}
    tracker = redundancy_tracker if diversity > 0 else None
    duplicate_tracker = redundancy_tracker if duplicate_similarity < 1.0 else None
    taking_tracker = tracker or duplicate_tracker

    def is_unavailable(candidate: PromotionCandidate, topic_id: str) -> bool:
        if candidate.paper_id in unavailable_paper_ids:
            return True
        if duplicate_tracker is not None and duplicate_tracker.redundancy(candidate.paper_id) >= duplicate_similarity:
            unavailable_paper_ids.add(candidate.paper_id)  # similarity to the taken papers only grows
            return True
        if notebook is not None and notebook.has_nothing_to_read(candidate.paper_id):
            notebook.note_or_skip(candidate.paper_id, topic_id)  # reached: a note, never a reading
            unavailable_paper_ids.add(candidate.paper_id)
            return True
        return False

    def reaches_the_minimum(candidate: PromotionCandidate, topic_id: str) -> bool:
        return candidate.score_by_topic_id.get(topic_id, -1.0) >= minimum_screening_score and (
            minimum_unnormalized_score <= 0
            or candidate.unnormalized_score_by_topic_id.get(topic_id, 0.0) >= minimum_unnormalized_score
        )

    def select(
        candidate: PromotionCandidate, reason: PromotionReason, selecting_topic_id: str, value: float | None = None
    ) -> None:
        decisions.append(
            PromotionDecision(
                candidate.paper_id,
                reason,
                selecting_topic_id,
                candidate.best_topic_id,
                candidate.best_score,
                redundancy=taking_tracker.redundancy(candidate.paper_id) if taking_tracker else 0.0,
                most_similar_taken_paper_id=(
                    taking_tracker.most_similar_taken_paper_id(candidate.paper_id) if taking_tracker else None
                ),
                selection_value=value,
            )
        )
        unavailable_paper_ids.add(candidate.paper_id)
        unavailable_paper_ids.update(partners.get(candidate.paper_id, ()))
        if taking_tracker is not None:
            taking_tracker.take(candidate.paper_id)

    def best_by_selection_value(
        tracker: RedundancyTracker,
        ranking: list[PromotionCandidate],
        score_of: Callable[[PromotionCandidate], float],
        topic_of: Callable[[PromotionCandidate], str],
    ) -> tuple[PromotionCandidate, float] | None:
        """The candidate with the best selection value (ties by paper id). `ranking` is in descending score order and
        redundancy is never negative, so a candidate's value is at most its value at redundancy 0: once that bound
        falls below the best value found, no later candidate can win and the scan stops (same result, less work)."""
        best: tuple[tuple[float, str], PromotionCandidate, float] | None = None
        for candidate in ranking:
            if best is not None and selection_value(score_of(candidate), 0.0, diversity) < -best[0][0]:
                break
            if is_unavailable(candidate, topic_of(candidate)):
                continue
            value = selection_value(score_of(candidate), tracker.redundancy(candidate.paper_id), diversity)
            order_key = (-value, candidate.paper_id)
            if best is None or order_key < best[0]:
                best = (order_key, candidate, value)
        return None if best is None else (best[1], best[2])

    # 1. Topic shares, in turns.
    ranked_by_topic = {
        topic_id: sorted(
            (candidate for candidate in scored_candidates if reaches_the_minimum(candidate, topic_id)),
            key=_ranking_order_for_topic(topic_id),
        )
        for topic_id in slots.remaining_share_by_topic_id
    }
    share_left = dict(slots.remaining_share_by_topic_id)
    regular_slots_left = slots.remaining_regular_slots

    # 0. New releases, in turns, within each topic's share.
    new_release_left = {
        topic_id: min(share_left[topic_id], slots.remaining_new_release_by_topic_id.get(topic_id, 0))
        for topic_id in share_left
    }

    def new_release_rank_limit(topic_id: str) -> int | None:
        if new_release_rank_window is None:
            return None
        return math.ceil(new_release_rank_window * max(1, slots.daily_share_by_topic_id.get(topic_id, 1)) - 1e-9)

    new_releases_by_topic = {
        topic_id: [
            candidate
            for candidate in topic_ranking[: new_release_rank_limit(topic_id)]
            if candidate.is_new_release and candidate.score_by_topic_id[topic_id] >= new_release_minimum_score
        ]
        for topic_id, topic_ranking in ranked_by_topic.items()
        if new_release_left[topic_id] > 0
    }
    while regular_slots_left > 0 and any(new_release_left[topic_id] > 0 for topic_id in new_releases_by_topic):
        for topic_id, topic_new_releases in new_releases_by_topic.items():
            if new_release_left[topic_id] == 0 or regular_slots_left == 0:
                continue
            new_pick = (
                best_by_selection_value(
                    tracker, topic_new_releases, _score_for_topic(topic_id), _constant_topic(topic_id)
                )
                if tracker
                else next(
                    ((candidate, None) for candidate in topic_new_releases if not is_unavailable(candidate, topic_id)),
                    None,
                )
            )
            if new_pick is None:
                new_release_left[topic_id] = 0  # no qualifying new release left: the reserved slots return
                continue
            select(new_pick[0], PromotionReason.NEW_RELEASE, topic_id, new_pick[1])
            new_release_left[topic_id] -= 1
            share_left[topic_id] -= 1
            regular_slots_left -= 1
    next_position = {topic_id: 0 for topic_id in ranked_by_topic}
    while regular_slots_left > 0:
        picked_in_this_turn = False
        for topic_id, topic_ranking in ranked_by_topic.items():
            if share_left[topic_id] == 0 or regular_slots_left == 0:
                continue
            if tracker:
                topic_pick = best_by_selection_value(
                    tracker, topic_ranking, _score_for_topic(topic_id), _constant_topic(topic_id)
                )
                if topic_pick is None:
                    share_left[topic_id] = 0
                    continue
                select(topic_pick[0], PromotionReason.TOPIC_SHARE, topic_id, topic_pick[1])
            else:
                while next_position[topic_id] < len(topic_ranking) and is_unavailable(
                    topic_ranking[next_position[topic_id]], topic_id
                ):
                    next_position[topic_id] += 1
                if next_position[topic_id] == len(topic_ranking):
                    share_left[topic_id] = 0  # this topic has no qualifying candidate left: its share becomes spare
                    continue
                select(topic_ranking[next_position[topic_id]], PromotionReason.TOPIC_SHARE, topic_id)
            share_left[topic_id] -= 1
            regular_slots_left -= 1
            picked_in_this_turn = True
        if not picked_in_this_turn:
            break

    # 2. Spare slots by best-topic score.
    ranked_by_best_score = sorted(scored_candidates, key=lambda candidate: (-candidate.best_score, candidate.paper_id))
    if tracker:
        spare_ranking = [
            candidate for candidate in ranked_by_best_score if reaches_the_minimum(candidate, candidate.best_topic_id)
        ]
        while regular_slots_left > 0:
            spare_pick = best_by_selection_value(
                tracker,
                spare_ranking,
                lambda candidate: candidate.best_score,
                lambda candidate: candidate.best_topic_id,
            )
            if spare_pick is None:
                break
            select(spare_pick[0], PromotionReason.SPARE_SLOT, spare_pick[0].best_topic_id, spare_pick[1])
            regular_slots_left -= 1
    else:
        for candidate in ranked_by_best_score:
            if regular_slots_left == 0:
                break
            if reaches_the_minimum(candidate, candidate.best_topic_id) and not is_unavailable(
                candidate, candidate.best_topic_id
            ):
                select(candidate, PromotionReason.SPARE_SLOT, candidate.best_topic_id)
                regular_slots_left -= 1

    # 3. The best of the rest, just below the cutoff (by score: it measures what the cutoff misses).
    near_cutoff_slots_left = slots.remaining_near_cutoff_slots
    for candidate in ranked_by_best_score:
        if near_cutoff_slots_left == 0:
            break
        if not is_unavailable(candidate, candidate.best_topic_id):
            select(candidate, PromotionReason.NEAR_CUTOFF, candidate.best_topic_id)
            near_cutoff_slots_left -= 1
    return decisions
