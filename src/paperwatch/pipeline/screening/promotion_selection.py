"""The day's reading slots and the records of the selection that fills them (rated_promotion_selection.py).

The slots are divided across the active topics BEFORE rating or score decides: `[screening] daily_promotion_limit` is
split in proportion to the topics' priorities (default 1 each, so evenly), rounded down. A topic's share for this run
is its daily share minus what it already took today, and up to `new_release_share` of its daily share is reserved for
its new releases (papers still inside their seven-day fresh window, paperwatch.core.publication_dates.classify_release:
the definition the reading queue's class 1 uses). What the shares do not use are spare slots. Pure: the caller counts
today's promotions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum


class PromotionReason(StrEnum):
    """Why the selection promoted a paper. Rows of older versions may also say `near_cutoff`: the best papers just
    below the cutoff, which a rated sample replaced (triage_shortlist.py, exploration)."""

    NEW_RELEASE = "new_release"
    TOPIC_SHARE = "topic_share"
    SPARE_SLOT = "spare_slot"


@dataclass(frozen=True)
class PromotionCandidate:
    paper_id: str
    score_by_topic_id: dict[str, float]  # pool-normalized (paperwatch.pipeline.screening.signal_normalization)
    unnormalized_score_by_topic_id: dict[str, float] = field(default_factory=dict)  # raw, for the absolute floor
    is_new_release: bool = False  # inside its fresh window (module docstring)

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
    redundancy: float = 0.0  # largest similarity to a paper taken before it (near_duplicates.py)
    most_similar_taken_paper_id: str | None = None


@dataclass(frozen=True)
class SlotsAvailable:
    """What is left of today's slots (the caller derives it from today's promotions)."""

    remaining_share_by_topic_id: dict[str, int]  # per active topic, may be 0
    remaining_slots: int  # shares + spare, for this run
    # Per topic, the part of its remaining share reserved for new releases; empty or 0 = none.
    remaining_new_release_by_topic_id: dict[str, int] = field(default_factory=dict)
    daily_share_by_topic_id: dict[str, int] = field(default_factory=dict)  # each topic's whole share of the day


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
    promotions_today: int,
    topic_share_promotions_today_by_topic_id: dict[str, int],
    topic_priorities: dict[str, float] | None = None,
    new_release_share: float = 0.0,
    new_release_promotions_today_by_topic_id: dict[str, int] | None = None,
) -> SlotsAvailable:
    """`topic_priorities` weights each topic's share (a missing topic counts 1; None: all equal). Of each topic's daily
    share, floor(share x `new_release_share`) is reserved for new releases, less those it promoted today (both kinds
    of promotion count against the topic's share)."""
    daily_share_by_topic_id = split_by_priority(daily_promotion_limit, active_topic_ids, topic_priorities or {})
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
        remaining_slots=max(0, daily_promotion_limit - promotions_today),
        remaining_new_release_by_topic_id=remaining_new_release_by_topic_id,
        daily_share_by_topic_id=daily_share_by_topic_id,
    )
