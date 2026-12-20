"""The screening formula: pure functions, no database, no model.

For one candidate and one topic, the three TEXT signals on a 0-1 scale:
    question similarity  normalize(cosine(paper, topic question))
    seed similarity      mean of normalize(cosine(paper, seed)) over the `closest_seed_count` most similar seeds
                         ("the three closest AVAILABLE seeds": fewer when the topic has fewer)
    phrase match         matched approved phrases / approved phrases
with the documented normalization normalize(cosine) = max(0, cosine). The other signals (lexical relevance, feedback
similarity, discovery evidence, citation prior) are defined in their own modules. A signal the topic or the paper
cannot provide is None and omitted, and the score divides by the sum of the ACTIVE weights:
    score = sum(weight_i * signal_i) / sum(weight_i over available signals with weight_i > 0)
A pair with no available signal at all has no score (None). A signal whose weight is 0 is left out, so with the four
additional weights at 0 the combination is exactly the three-signal formula.

The stored `unnormalized_score` is this combination over the RAW values of the three text signals only: an absolute
measure of textual relevance that the raw-score floor and its calibration rely on. The weighted fusion
(signal_fusion.py) runs the same combination over each signal's percentile within the topic's pool, because raw
cosines, the 0/1 phrase signal and the other signals do not share a scale.

The screening score selects papers for reading only. The report ranks by the evidence-based reading priority.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from paperwatch.config import ScreeningSettings
from paperwatch.config.sections.screening import WEIGHT_SETTING_BY_SIGNAL
from paperwatch.core.ranking_signals import RANKING_SIGNALS, TEXT_RELEVANCE_SIGNALS, RankingSignal


def normalize_cosine_similarity(cosine_similarity: float) -> float:
    """The documented normalization: negative cosines (opposed directions) count as no similarity."""
    return max(0.0, min(1.0, float(cosine_similarity)))


@dataclass(frozen=True)
class SignalWeights:
    """One weight per signal. The four additional weights default to 0: the three-signal formula."""

    question_similarity: float
    seed_similarity: float
    phrase_match: float
    lexical_relevance: float = 0.0
    feedback_similarity: float = 0.0
    discovery_evidence: float = 0.0
    citation_prior: float = 0.0

    @classmethod
    def from_settings(cls, screening_settings: ScreeningSettings) -> SignalWeights:
        return cls(
            *(float(getattr(screening_settings, WEIGHT_SETTING_BY_SIGNAL[signal])) for signal in RANKING_SIGNALS)
        )

    @classmethod
    def from_mapping(cls, weight_by_signal: dict[RankingSignal, float]) -> SignalWeights:
        """Weights by signal; a signal the mapping omits weighs 0."""
        return cls(*(float(weight_by_signal.get(signal, 0.0)) for signal in RANKING_SIGNALS))

    def weight_of(self, signal: RankingSignal) -> float:
        return {
            RankingSignal.QUESTION_SIMILARITY: self.question_similarity,
            RankingSignal.SEED_SIMILARITY: self.seed_similarity,
            RankingSignal.PHRASE_MATCH: self.phrase_match,
            RankingSignal.LEXICAL_RELEVANCE: self.lexical_relevance,
            RankingSignal.FEEDBACK_SIMILARITY: self.feedback_similarity,
            RankingSignal.DISCOVERY_EVIDENCE: self.discovery_evidence,
            RankingSignal.CITATION_PRIOR: self.citation_prior,
        }[signal]

    def as_mapping(self) -> dict[RankingSignal, float]:
        return {signal: self.weight_of(signal) for signal in RANKING_SIGNALS}


@dataclass(frozen=True)
class ScreeningSignals:
    """The signal values of one (paper, topic) pair; None = unavailable or neutral (omitted, not zero).

    The field names are the RankingSignal values (and the columns of candidate_topic_scores)."""

    question_similarity: float | None
    seed_similarity: float | None
    phrase_match_fraction: float | None
    closest_seed_ids: tuple[str, ...] = ()
    matched_phrases: tuple[str, ...] = ()
    lexical_relevance: float | None = None
    feedback_similarity: float | None = None
    discovery_evidence: float | None = None
    citation_prior: float | None = None

    def value_of(self, signal: RankingSignal) -> float | None:
        value: float | None = getattr(self, signal.value)
        return value


def combine_screening_signals(
    signals: ScreeningSignals, weights: SignalWeights, included_signals: tuple[RankingSignal, ...] = RANKING_SIGNALS
) -> float | None:
    """Weighted mean of the available signals among `included_signals`, renormalized by their weights; None if no
    signal is available. Signals are summed in the fixed RankingSignal order, so the result is reproducible."""
    weighted_signals = [(weights.weight_of(signal), signals.value_of(signal)) for signal in included_signals]
    active_pairs = [(weight, signal) for weight, signal in weighted_signals if signal is not None and weight > 0]
    active_weight_sum = sum(weight for weight, _signal in active_pairs)
    if active_weight_sum <= 0:
        return None
    return sum(weight * signal for weight, signal in active_pairs) / active_weight_sum


def compute_unnormalized_score(signals: ScreeningSignals, weights: SignalWeights) -> float | None:
    """The stored raw score: the weighted mean of the RAW text signals (question, seeds, phrases) only."""
    return combine_screening_signals(signals, weights, TEXT_RELEVANCE_SIGNALS)


def closest_seed_similarity(
    cosines_to_seeds: np.ndarray, seed_ids: tuple[str, ...], closest_seed_count: int
) -> tuple[float | None, tuple[str, ...]]:
    """Mean normalized similarity of the closest seeds and their ids (most similar first); (None, ()) without seeds.

    Ties are broken by seed id, so the same inputs always name the same seeds.
    """
    if len(seed_ids) == 0:
        return None, ()
    normalized = [normalize_cosine_similarity(cosine) for cosine in cosines_to_seeds]
    ranked = sorted(zip(normalized, seed_ids), key=lambda pair: (-pair[0], pair[1]))[:closest_seed_count]
    return sum(similarity for similarity, _seed_id in ranked) / len(ranked), tuple(seed_id for _s, seed_id in ranked)
