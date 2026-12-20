"""The vocabulary of the ranker: every screening signal and every fusion mode, listed once.

A SIGNAL is one number on a 0-1 scale for one (candidate, topic) pair, built so that more is better; None means the
signal is unavailable (or neutral) for that pair and is left out of the fusion. A FUSION MODE turns a topic's signals
into the one fused score that promotion orders the topic's candidates by (`candidate_topic_scores.fused_score`).

Code that needs to enumerate the signals or the fusion modes (settings validation, the explanation printer, a ranking
benchmark) iterates `RANKING_SIGNALS` and `FUSION_MODES` instead of naming them. The definitions of the signals live
in `paperwatch.pipeline.screening` (see its package docstring); the names here are also the column names of
`candidate_topic_scores`.
"""

from __future__ import annotations

from enum import StrEnum


class RankingSignal(StrEnum):
    """Every screening signal, in the fixed order in which signals are combined and printed."""

    QUESTION_SIMILARITY = "question_similarity"  # embedding similarity to the topic's question
    SEED_SIMILARITY = "seed_similarity"  # embedding similarity to the closest seed papers
    PHRASE_MATCH = "phrase_match_fraction"  # share of the approved phrases found verbatim
    LEXICAL_RELEVANCE = "lexical_relevance"  # BM25 of title + abstract against the topic's text, within the pool
    FEEDBACK_SIMILARITY = "feedback_similarity"  # closer to papers marked relevant than to papers marked not relevant
    DISCOVERY_EVIDENCE = "discovery_evidence"  # independent discovery routes and routes tied to the topic's seeds
    CITATION_PRIOR = "citation_prior"  # citations relative to papers of similar age (papers older than a year)


class FusionMode(StrEnum):
    """How a topic's signals become its fused score (`[screening] fusion`)."""

    WEIGHTED = "weighted"  # weighted mean of the signals' percentiles within the topic's pool
    RRF = "rrf"  # reciprocal rank fusion over the per-signal rankings; no weights
    LEARNED = "learned"  # per-topic weights fitted on labels; the weighted fusion until the evidence gate is passed


class SignalNormalization(StrEnum):
    """How the weighted and learned fusions put the signals on one scale (`[screening] normalization`)."""

    PERCENTILE = "percentile"  # each signal's mid-rank percentile within the topic's pool
    STANDARD = "standard"  # each signal standardized within the pool (clipped z-score); the fused value -> percentile


RANKING_SIGNALS: tuple[RankingSignal, ...] = tuple(RankingSignal)
SIGNAL_NORMALIZATIONS: tuple[SignalNormalization, ...] = tuple(SignalNormalization)
FUSION_MODES: tuple[FusionMode, ...] = tuple(FusionMode)
# The signals computed from the paper's own text when it is scored (cached with the score's input hash). Their
# weighted mean of RAW values is the stored `unnormalized_score`, on which the absolute floor works.
TEXT_RELEVANCE_SIGNALS: tuple[RankingSignal, ...] = (
    RankingSignal.QUESTION_SIMILARITY,
    RankingSignal.SEED_SIMILARITY,
    RankingSignal.PHRASE_MATCH,
)
