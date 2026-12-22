"""Metrics for one ranked list of papers against graded relevance: pure functions, no database, no model.

A ranking is a list of item ids, best first, with no item twice. The labels are `grades`: item id -> a non-negative
grade (0 = not relevant; items missing from the mapping count as 0). An item is RELEVANT when its grade reaches the
`relevance_threshold`. The grades must cover only items that could have appeared in the ranking: a relevant item that
was never ranked still counts in the denominator of recall and average precision, which is the point of those two.

    recall@k          relevant items in the top k / all relevant items
    precision@k       relevant items in the top k / k (a list shorter than k is not padded: the missing slots count
                      as misses)
    reciprocal rank   1 / rank of the first relevant item, 0 when there is none; its mean over topics is the MRR
    nDCG@k            discounted cumulative gain of the top k, with the grade itself as the gain and a discount of
                      1 / log2(rank + 1), divided by the gain of the ideal order of all graded items
    average precision mean over the relevant items of the precision at that item's rank (unranked relevant items
                      contribute 0); its mean over topics is the MAP
    first relevant    the 1-based rank of the first relevant item, or None when the list holds none
    pairs in order    of every relevant and every not relevant item, how often the relevant one is ranked first (only
                      for a list whose items are all graded, by a person's yes or no: `PairCounts`)

A topic without any relevant item has no recall or average precision, so `compute_ranking_metrics` refuses it; the
caller leaves such a topic out of the averages and says so.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

DEFAULT_CUTOFFS = (10, 30)
PAIRS_IN_ORDER_METRIC = "pairs_in_order"
PAIRS_COMPARED_METRIC = "pairs_compared"


@dataclass(frozen=True)
class PairCounts:
    """How many (relevant, not relevant) pairs of a topic's items the ranking puts in the right order, of how many."""

    in_order: int
    compared: int


@dataclass(frozen=True)
class RankingMetrics:
    """The metrics of one topic, or the mean over several topics (`first_relevant_rank` is then a mean as well, and
    `pairs` holds the counts of all topics added up)."""

    recall: Mapping[int, float]  # by cutoff k
    precision: Mapping[int, float]
    ndcg: Mapping[int, float]
    reciprocal_rank: float
    average_precision: float
    first_relevant_rank: float | None
    pairs: PairCounts | None = None  # counted only for a list whose items are all graded

    def as_flat_dict(self) -> dict[str, float | None]:
        """Stable metric names for storage, JSON and the regression floors: recall@10, ..., mrr, map."""
        flat: dict[str, float | None] = {}
        for cutoff in sorted(self.recall):
            flat[f"recall@{cutoff}"] = self.recall[cutoff]
        for cutoff in sorted(self.precision):
            flat[f"precision@{cutoff}"] = self.precision[cutoff]
        flat["mrr"] = self.reciprocal_rank
        for cutoff in sorted(self.ndcg):
            flat[f"ndcg@{cutoff}"] = self.ndcg[cutoff]
        flat["map"] = self.average_precision
        flat["first_relevant_rank"] = self.first_relevant_rank
        if self.pairs is not None:
            flat[PAIRS_IN_ORDER_METRIC] = float(self.pairs.in_order)
            flat[PAIRS_COMPARED_METRIC] = float(self.pairs.compared)
        return flat

    @classmethod
    def from_flat_dict(cls, flat: Mapping[str, float | None]) -> RankingMetrics:
        """The inverse of `as_flat_dict`, for metrics read back from storage."""

        def by_cutoff(prefix: str) -> dict[int, float]:
            return {
                int(name.removeprefix(prefix)): float(value)
                for name, value in flat.items()
                if name.startswith(prefix) and value is not None
            }

        first_relevant_rank = flat.get("first_relevant_rank")
        in_order, compared = flat.get(PAIRS_IN_ORDER_METRIC), flat.get(PAIRS_COMPARED_METRIC)
        return cls(
            recall=by_cutoff("recall@"),
            precision=by_cutoff("precision@"),
            ndcg=by_cutoff("ndcg@"),
            reciprocal_rank=float(flat["mrr"] or 0.0),
            average_precision=float(flat["map"] or 0.0),
            first_relevant_rank=None if first_relevant_rank is None else float(first_relevant_rank),
            pairs=None if in_order is None or compared is None else PairCounts(int(in_order), int(compared)),
        )


def recall_at_k(
    ranked_items: Sequence[str], grades: Mapping[str, float], cutoff: int, relevance_threshold: float
) -> float:
    relevant_items = _relevant_items(grades, relevance_threshold)
    _require_relevant(relevant_items)
    return len(relevant_items.intersection(ranked_items[:cutoff])) / len(relevant_items)


def precision_at_k(
    ranked_items: Sequence[str], grades: Mapping[str, float], cutoff: int, relevance_threshold: float
) -> float:
    if cutoff <= 0:
        raise ValueError("the cutoff k must be positive")
    relevant_items = _relevant_items(grades, relevance_threshold)
    return len(relevant_items.intersection(ranked_items[:cutoff])) / cutoff


def reciprocal_rank(ranked_items: Sequence[str], grades: Mapping[str, float], relevance_threshold: float) -> float:
    first_rank = first_relevant_rank(ranked_items, grades, relevance_threshold)
    return 0.0 if first_rank is None else 1.0 / first_rank


def first_relevant_rank(
    ranked_items: Sequence[str], grades: Mapping[str, float], relevance_threshold: float
) -> int | None:
    """The 1-based rank of the best-ranked relevant item; None when the list holds no relevant item."""
    relevant_items = _relevant_items(grades, relevance_threshold)
    for rank, item in enumerate(ranked_items, start=1):
        if item in relevant_items:
            return rank
    return None


def ndcg_at_k(ranked_items: Sequence[str], grades: Mapping[str, float], cutoff: int) -> float:
    """Graded nDCG; 0 when no item has a positive grade (nothing to find)."""
    if cutoff <= 0:
        raise ValueError("the cutoff k must be positive")
    if any(grade < 0 for grade in grades.values()):
        raise ValueError("grades must not be negative")
    gains = [grades.get(item, 0.0) for item in ranked_items[:cutoff]]
    ideal_gains = sorted(grades.values(), reverse=True)[:cutoff]
    ideal_discounted_gain = _discounted_gain(ideal_gains)
    if ideal_discounted_gain <= 0:
        return 0.0
    return _discounted_gain(gains) / ideal_discounted_gain


def average_precision(ranked_items: Sequence[str], grades: Mapping[str, float], relevance_threshold: float) -> float:
    relevant_items = _relevant_items(grades, relevance_threshold)
    _require_relevant(relevant_items)
    relevant_seen = 0
    precision_sum = 0.0
    for rank, item in enumerate(ranked_items, start=1):
        if item in relevant_items:
            relevant_seen += 1
            precision_sum += relevant_seen / rank
    return precision_sum / len(relevant_items)


def count_pairs_in_order(
    ranked_items: Sequence[str], grades: Mapping[str, float], relevance_threshold: float
) -> PairCounts:
    """Of every pair of a relevant and a not relevant item of the list, how many have the relevant one first."""
    relevant_items = _relevant_items(grades, relevance_threshold)
    relevant_seen = in_order = 0
    for item in ranked_items:
        if item in relevant_items:
            relevant_seen += 1
        else:
            in_order += relevant_seen
    return PairCounts(in_order, relevant_seen * (len(ranked_items) - relevant_seen))


def compute_ranking_metrics(
    ranked_items: Sequence[str],
    grades: Mapping[str, float],
    *,
    cutoffs: Sequence[int] = DEFAULT_CUTOFFS,
    relevance_threshold: float = 1.0,
    count_pairs: bool = False,
) -> RankingMetrics:
    """Every metric for one ranked list; `count_pairs` adds the pairs in order, for a list whose items are all graded.
    Raises ValueError for a duplicate item, a negative grade, a cutoff below 1, or when no item reaches the relevance
    threshold."""
    if len(set(ranked_items)) != len(ranked_items):
        raise ValueError("a ranked list must not hold an item twice")
    if any(cutoff <= 0 for cutoff in cutoffs):
        raise ValueError("every cutoff k must be positive")
    _require_relevant(_relevant_items(grades, relevance_threshold))
    return RankingMetrics(
        recall={cutoff: recall_at_k(ranked_items, grades, cutoff, relevance_threshold) for cutoff in cutoffs},
        precision={cutoff: precision_at_k(ranked_items, grades, cutoff, relevance_threshold) for cutoff in cutoffs},
        ndcg={cutoff: ndcg_at_k(ranked_items, grades, cutoff) for cutoff in cutoffs},
        reciprocal_rank=reciprocal_rank(ranked_items, grades, relevance_threshold),
        average_precision=average_precision(ranked_items, grades, relevance_threshold),
        first_relevant_rank=first_relevant_rank(ranked_items, grades, relevance_threshold),
        pairs=count_pairs_in_order(ranked_items, grades, relevance_threshold) if count_pairs else None,
    )


def average_ranking_metrics(per_topic_metrics: Sequence[RankingMetrics]) -> RankingMetrics:
    """The unweighted mean over topics (every topic counts the same, whatever its size). `first_relevant_rank` is the
    mean over the topics that found a relevant item at all; None when none did. A cutoff that only some topics were
    measured at is averaged over those. The pairs are counts, so they are added up."""
    if not per_topic_metrics:
        raise ValueError("there is nothing to average")
    first_ranks = [
        metrics.first_relevant_rank for metrics in per_topic_metrics if metrics.first_relevant_rank is not None
    ]
    return RankingMetrics(
        recall=_mean_by_cutoff([metrics.recall for metrics in per_topic_metrics]),
        precision=_mean_by_cutoff([metrics.precision for metrics in per_topic_metrics]),
        ndcg=_mean_by_cutoff([metrics.ndcg for metrics in per_topic_metrics]),
        reciprocal_rank=_mean([metrics.reciprocal_rank for metrics in per_topic_metrics]),
        average_precision=_mean([metrics.average_precision for metrics in per_topic_metrics]),
        first_relevant_rank=_mean(first_ranks) if first_ranks else None,
        pairs=_sum_of_pairs([metrics.pairs for metrics in per_topic_metrics]),
    )


def _relevant_items(grades: Mapping[str, float], relevance_threshold: float) -> set[str]:
    return {item for item, grade in grades.items() if grade >= relevance_threshold and grade > 0}


def _require_relevant(relevant_items: set[str]) -> None:
    if not relevant_items:
        raise ValueError("no item reaches the relevance threshold, so recall and average precision are undefined")


def _discounted_gain(gains: Sequence[float]) -> float:
    return sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, start=1))


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _mean_by_cutoff(values_by_cutoff: Sequence[Mapping[int, float]]) -> dict[int, float]:
    cutoffs = sorted({cutoff for values in values_by_cutoff for cutoff in values})
    return {cutoff: _mean([values[cutoff] for values in values_by_cutoff if cutoff in values]) for cutoff in cutoffs}


def _sum_of_pairs(counts: Sequence[PairCounts | None]) -> PairCounts | None:
    counted = [pairs for pairs in counts if pairs is not None]
    if not counted:
        return None
    return PairCounts(sum(pairs.in_order for pairs in counted), sum(pairs.compared for pairs in counted))
