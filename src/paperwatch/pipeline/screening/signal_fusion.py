"""Fusion: one topic's signals become the fused score that promotion orders the topic's candidates by.

    weighted   the weighted mean of each available signal's mid-rank percentile within the topic's pool
               (signal_normalization.py), renormalized over the available signals whose weight is above 0. With the
               four additional weights at 0 this is exactly the three-signal score.
    rrf        reciprocal rank fusion: for each available signal whose weight is above 0, the paper's rank in the
               pool by that signal (1 = best; tied values share their average rank), then
                   fused = sum over those signals of 1 / (60 + rank) / sum over the same signals of 1 / (60 + 1)
               so the best paper on every signal scores 1. The weights only switch signals on or off.
    learned    the weighted formula with weights fitted per topic (learned_fusion.py), used only for a topic whose
               evidence passed the gate; every other topic uses the weighted formula, and says why.
Every function here is pure and sums in the fixed RankingSignal order, so the same signals give the same scores.
"""

from __future__ import annotations

from collections.abc import Mapping

from paperwatch.core.ranking_signals import RANKING_SIGNALS
from paperwatch.pipeline.screening.screening_score import ScreeningSignals, SignalWeights, combine_screening_signals

RRF_RANK_OFFSET = 60  # the constant of reciprocal rank fusion (Cormack et al., 2009)


def weighted_fusion(
    normalized_signals_by_paper_id: Mapping[str, ScreeningSignals], weights: SignalWeights
) -> dict[str, float]:
    """{paper id: fused score} for every paper that has at least one available weighted signal."""
    fused_scores: dict[str, float] = {}
    for paper_id, normalized_signals in normalized_signals_by_paper_id.items():
        fused_score = combine_screening_signals(normalized_signals, weights)
        if fused_score is not None:
            fused_scores[paper_id] = fused_score
    return fused_scores


def average_ranks(values_by_paper_id: Mapping[str, float]) -> dict[str, float]:
    """Rank 1 for the highest value; tied values share the average of the ranks they occupy."""
    ordered_values = sorted(values_by_paper_id.values(), reverse=True)
    first_position_of_value: dict[float, int] = {}
    count_of_value: dict[float, int] = {}
    for position, value in enumerate(ordered_values, start=1):
        first_position_of_value.setdefault(value, position)
        count_of_value[value] = count_of_value.get(value, 0) + 1
    return {
        paper_id: first_position_of_value[value] + (count_of_value[value] - 1) / 2
        for paper_id, value in values_by_paper_id.items()
    }


def reciprocal_rank_fusion(
    raw_signals_by_paper_id: Mapping[str, ScreeningSignals], weights: SignalWeights
) -> dict[str, float]:
    """{paper id: fused score in (0, 1]} by reciprocal rank fusion over the pool (module docstring)."""
    rank_by_signal = {
        signal: average_ranks(
            {
                paper_id: value
                for paper_id, signals in raw_signals_by_paper_id.items()
                if (value := signals.value_of(signal)) is not None
            }
        )
        for signal in RANKING_SIGNALS
        if weights.weight_of(signal) > 0
    }
    fused_scores: dict[str, float] = {}
    for paper_id in raw_signals_by_paper_id:
        ranks = [
            ranks_of_signal[paper_id] for ranks_of_signal in rank_by_signal.values() if paper_id in ranks_of_signal
        ]
        if ranks:
            fused_scores[paper_id] = sum(1.0 / (RRF_RANK_OFFSET + rank) for rank in ranks) / (
                len(ranks) / (RRF_RANK_OFFSET + 1)
            )
    return fused_scores
