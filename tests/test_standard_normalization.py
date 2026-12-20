"""`[screening] normalization = "standard"`: clipped standard scores within the pool, fused, then a pool percentile."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from paperwatch.config import ScreeningSettings
from paperwatch.config.sections.screening import validate_screening_settings
from paperwatch.core.errors import ConfigurationError
from paperwatch.core.ranking_signals import FusionMode, RankingSignal, SignalNormalization
from paperwatch.interfaces.cli.commands.explain_command import _print_promotion, describe_standard_value
from paperwatch.pipeline.evaluation.ranking_configurations import build_ranking_configurations
from paperwatch.pipeline.evaluation.ranking_scoring_adapter import pool_from_signals
from paperwatch.pipeline.screening.candidate_ranking import _labels_sha256, fuse_ranking_inputs
from paperwatch.pipeline.screening.screening_score import ScreeningSignals
from paperwatch.pipeline.screening.signal_normalization import (
    STANDARD_SCORE_CLIP,
    midrank_percentiles,
    standardize_topic_signals_within_pool,
)
from paperwatch.storage.ranking_store import StoredPromotionExplanation

TEXT_ONLY = {
    "question_similarity_weight": 0.5,
    "seed_similarity_weight": 0.5,
    "phrase_match_weight": 0.0,
    "lexical_relevance_weight": 0.0,
    "feedback_similarity_weight": 0.0,
    "discovery_evidence_weight": 0.0,
    "citation_prior_weight": 0.0,
}


def settings_with(normalization: str, fusion: str = "weighted", **overrides: object) -> ScreeningSettings:
    values: dict[str, object] = {**TEXT_ONLY, **overrides}
    return replace(ScreeningSettings(), normalization=normalization, fusion=fusion, diversity=0.0, **values)  # type: ignore[arg-type]


def signals(question: float | None, seed: float | None) -> ScreeningSignals:
    return ScreeningSignals(question, seed, None)


def test_a_signal_becomes_its_clipped_standard_score_within_the_pool_and_a_missing_value_counts_as_the_mean():
    pool = {f"p{index}": signals(float(index), None) for index in range(10)}
    pool["far"] = signals(1000.0, None)
    pool["missing"] = signals(None, None)
    pool["p0"] = signals(0.0, 1.0)  # the only paper with a seed similarity: a signal with no spread says nothing
    standardized = standardize_topic_signals_within_pool(pool)
    values = [value for value in (pool[p].question_similarity for p in pool) if value is not None]
    mean = sum(values) / len(values)
    deviation = (sum((value - mean) ** 2 for value in values) / len(values)) ** 0.5
    assert standardized["p3"].question_similarity == pytest.approx((3.0 - mean) / deviation)
    assert standardized["far"].question_similarity == STANDARD_SCORE_CLIP
    assert standardized["missing"].question_similarity == 0.0
    assert all(standardized[p].seed_similarity is None for p in pool)


def test_labelled_papers_outside_the_pool_are_standardized_against_the_pool_without_joining_it():
    pool = {"a": signals(0.0, None), "b": signals(2.0, None)}
    standardized = standardize_topic_signals_within_pool(pool, {"label": signals(1.0, None)})
    assert standardized["a"].question_similarity == -1.0 and standardized["b"].question_similarity == 1.0
    assert standardized["label"].question_similarity == 0.0


def test_standard_fusion_orders_by_the_weighted_mean_of_standard_scores_and_stores_its_pool_percentile():
    # One paper far ahead on the seeds and a little behind on the question: percentiles hide how far ahead it is.
    pool = {
        "standout": signals(0.50, 0.95),
        "even-1": signals(0.60, 0.55),
        "even-2": signals(0.58, 0.53),
        "even-3": signals(0.56, 0.54),
        "even-4": signals(0.40, 0.50),
    }
    ranking = fuse_ranking_inputs(pool_from_signals(pool).inputs, settings_with("standard"))
    (topic_ranking,) = ranking.topics.values()
    fused = topic_ranking.fused_scores()
    standard_values = {paper_id: pair.standard_fused_value for paper_id, pair in topic_ranking.pairs.items()}
    assert max(fused, key=lambda paper_id: fused[paper_id]) == "standout"
    paper_ids = list(standard_values)
    expected = dict(zip(paper_ids, midrank_percentiles([standard_values[p] for p in paper_ids]), strict=True))  # type: ignore[misc]
    assert fused == pytest.approx(expected)
    assert topic_ranking.normalization == SignalNormalization.STANDARD
    explanation = topic_ranking.explain("standout")
    assert explanation["normalization"] == "standard"
    assert explanation["signals"]["seed_similarity"]["standard_score"] > 1.5  # type: ignore[index]

    percentile_ranking = fuse_ranking_inputs(pool_from_signals(pool).inputs, settings_with("percentile"))
    (percentile_topic,) = percentile_ranking.topics.values()
    assert percentile_topic.fused_scores()["standout"] < percentile_topic.fused_scores()["even-1"]
    assert all(pair.standard_fused_value is None for pair in percentile_topic.pairs.values())


def test_rrf_is_rank_based_whatever_the_normalization():
    pool = {f"p{index}": signals(index / 10, (7 * index % 10) / 10) for index in range(10)}
    percentile, standard = (
        next(iter(fuse_ranking_inputs(pool_from_signals(pool).inputs, settings_with(n, fusion="rrf")).topics.values()))
        for n in ("percentile", "standard")
    )
    assert percentile.fused_scores() == standard.fused_scores()


def test_a_learned_fit_depends_on_the_normalization_so_a_change_refits():
    settings = ScreeningSettings()
    weights = {RankingSignal.QUESTION_SIMILARITY: 1.0}
    assert _labels_sha256(settings, weights, {}) == _labels_sha256(
        settings, weights, {}, SignalNormalization.PERCENTILE
    )
    assert _labels_sha256(settings, weights, {}) != _labels_sha256(settings, weights, {}, SignalNormalization.STANDARD)


def test_learned_fusion_without_enough_labels_ranks_exactly_like_the_weighted_one_under_standard():
    pool = {f"p{index}": signals(index / 10, (3 * index % 10) / 10) for index in range(10)}
    weighted = fuse_ranking_inputs(pool_from_signals(pool).inputs, settings_with("standard"))
    learned = fuse_ranking_inputs(pool_from_signals(pool).inputs, settings_with("standard", fusion="learned"))
    (weighted_topic,), (learned_topic,) = weighted.topics.values(), learned.topics.values()
    assert learned_topic.fusion == FusionMode.WEIGHTED  # the gate fell back, and said why
    assert learned_topic.fused_scores() == weighted_topic.fused_scores()


def test_an_unknown_normalization_is_refused():
    with pytest.raises(ConfigurationError, match="screening.normalization"):
        validate_screening_settings(replace(ScreeningSettings(), normalization="z"))


def test_the_benchmark_measures_the_normalization_that_is_not_configured():
    for configured, other in (("percentile", "standard"), ("standard", "percentile")):
        settings = replace(ScreeningSettings(), normalization=configured)
        rows = [c for c in build_ranking_configurations(settings) if c.name.startswith("normalization:")]
        assert [c.name for c in rows] == [f"normalization:{other}"]
        assert rows[0].apply_to(settings).normalization == other


def test_explain_says_how_far_above_the_pools_mean_a_paper_stands(capsys):
    assert describe_standard_value(1.84) == "1.8 standard deviations above the pool's mean"
    assert describe_standard_value(-0.5) == "0.5 standard deviations below the pool's mean"
    assert describe_standard_value(0.01) == "at the pool's mean"
    explanation = {
        "fusion": "weighted",
        "normalization": "standard",
        "standard_fused_value": 1.84,
        "fused_score": 0.98,
        "signals": {"seed_similarity": {"raw": 0.9, "percentile": 0.99, "standard_score": 2.5, "weight": 0.5}},
    }
    _print_promotion(
        StoredPromotionExplanation(
            paper_id="p",
            promotion_reason="topic_share",
            topic_key="t",
            best_topic_key="t",
            screening_score=0.98,
            unnormalized_score=0.7,
            normalization_pool_size=40,
            priority_class=2,
            promoted_at="2026-12-10T12:00:00Z",
            fusion="weighted",
            explanation=json.loads(json.dumps(explanation)),
        )
    )
    output = capsys.readouterr().out
    assert "1.8 standard deviations above the pool's mean" in output
    assert "2.50" in output or "2.5" in output
