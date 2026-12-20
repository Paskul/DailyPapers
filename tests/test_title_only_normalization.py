"""Candidates without an abstract are scaled against each other: class-relative normalization of the text signals."""

from __future__ import annotations

import random
from dataclasses import replace

import pytest

from paperwatch.config import ScreeningSettings
from paperwatch.pipeline.screening.candidate_ranking import (
    RankingInputs,
    TopicRankingInput,
    floor_comparable_scores,
    fuse_ranking_inputs,
)
from paperwatch.pipeline.screening.screening_score import ScreeningSignals
from paperwatch.pipeline.screening.signal_normalization import (
    MINIMUM_TEXT_CLASS_SIZE,
    normalize_topic_signals_within_pool,
    percentile_against,
    standardize_topic_signals_within_pool,
)

CLASS_SIZE = MINIMUM_TEXT_CLASS_SIZE + 10


def pool_with_two_classes(
    seed: int = 7, title_only_count: int = CLASS_SIZE
) -> tuple[dict[str, ScreeningSignals], frozenset[str]]:
    """Papers with an abstract: question similarity around 0.7, lexical around 0.4; title-only papers around 0.6 and
    0.15 (a lower scale, as on real pools). Discovery evidence is the same for both."""
    generator = random.Random(seed)
    pool: dict[str, ScreeningSignals] = {}
    for index in range(CLASS_SIZE * 3):
        pool[f"a{index:03d}"] = ScreeningSignals(
            0.7 + generator.gauss(0, 0.03),
            0.8 + generator.gauss(0, 0.03),
            None,
            lexical_relevance=0.4 + generator.gauss(0, 0.1),
            discovery_evidence=generator.choice((0.25, 0.5, 0.75)),
        )
    for index in range(title_only_count):
        pool[f"t{index:03d}"] = ScreeningSignals(
            0.6 + generator.gauss(0, 0.03),
            0.8 + generator.gauss(0, 0.03),
            None,
            lexical_relevance=0.15 + generator.gauss(0, 0.05),
            discovery_evidence=generator.choice((0.25, 0.5, 0.75)),
        )
    return pool, frozenset(paper_id for paper_id in pool if paper_id.startswith("t"))


def class_values(pool: dict[str, ScreeningSignals], prefix: str, field_name: str) -> list[float]:
    return sorted(getattr(signals, field_name) for paper_id, signals in pool.items() if paper_id.startswith(prefix))


@pytest.mark.parametrize("field_name", ["question_similarity", "lexical_relevance"])
def test_percentiles_of_a_text_signal_are_taken_within_the_papers_own_text_class(field_name):
    pool, title_only = pool_with_two_classes()
    normalized = normalize_topic_signals_within_pool(pool, title_only_paper_ids=title_only)
    for prefix in ("a", "t"):
        reference = class_values(pool, prefix, field_name)
        for paper_id in (paper_id for paper_id in pool if paper_id.startswith(prefix)):
            assert getattr(normalized[paper_id], field_name) == pytest.approx(
                percentile_against(reference, getattr(pool[paper_id], field_name))
            )
    # The best title-only paper is at the top of its class, not near the bottom of the pool.
    best_title_only = max(title_only, key=lambda paper_id: getattr(pool[paper_id], field_name))
    assert getattr(normalized[best_title_only], field_name) > 0.95


def test_a_signal_that_does_not_read_the_text_keeps_the_whole_pool_as_its_reference():
    pool, title_only = pool_with_two_classes()
    with_classes = normalize_topic_signals_within_pool(pool, title_only_paper_ids=title_only)
    without = normalize_topic_signals_within_pool(pool)
    standardized_with = standardize_topic_signals_within_pool(pool, title_only_paper_ids=title_only)
    standardized_without = standardize_topic_signals_within_pool(pool)
    for paper_id in pool:
        assert with_classes[paper_id].discovery_evidence == without[paper_id].discovery_evidence
        assert standardized_with[paper_id].discovery_evidence == standardized_without[paper_id].discovery_evidence


def test_standard_scores_of_a_text_signal_use_the_mean_and_deviation_of_the_papers_own_class():
    pool, title_only = pool_with_two_classes()
    standardized = standardize_topic_signals_within_pool(pool, title_only_paper_ids=title_only)
    values = class_values(pool, "t", "question_similarity")
    mean = sum(values) / len(values)
    deviation = (sum((value - mean) ** 2 for value in values) / len(values)) ** 0.5
    sample = "t005"
    assert standardized[sample].question_similarity == pytest.approx(
        max(-3.0, min(3.0, (pool[sample].question_similarity - mean) / deviation))  # type: ignore[operator]
    )
    title_only_mean = sum(standardized[paper_id].question_similarity for paper_id in title_only) / len(title_only)  # type: ignore[misc]
    assert title_only_mean == pytest.approx(0.0, abs=1e-9)  # centred on its own class, not far below the pool


@pytest.mark.parametrize("normalization", ["standard", "percentile"])
def test_a_class_smaller_than_the_minimum_is_scaled_against_the_whole_pool_as_before(normalization):
    pool, title_only = pool_with_two_classes(title_only_count=MINIMUM_TEXT_CLASS_SIZE - 1)
    scale = (
        standardize_topic_signals_within_pool if normalization == "standard" else normalize_topic_signals_within_pool
    )
    with_small_class = scale(pool, None, title_only)
    as_one_pool = scale(pool)
    for paper_id in title_only:
        assert with_small_class[paper_id] == as_one_pool[paper_id]


def test_labelled_papers_outside_the_pool_are_placed_against_the_reference_of_their_own_class():
    pool, title_only = pool_with_two_classes()
    outside = {
        "outside-title-only": ScreeningSignals(0.62, 0.8, None, lexical_relevance=0.16),
        "outside-abstract": ScreeningSignals(0.62, 0.8, None, lexical_relevance=0.16),
    }
    classes = title_only | {"outside-title-only"}
    normalized = normalize_topic_signals_within_pool(pool, outside, classes)
    assert normalized["outside-title-only"].question_similarity == pytest.approx(
        percentile_against(class_values(pool, "t", "question_similarity"), 0.62)
    )
    assert normalized["outside-abstract"].question_similarity == pytest.approx(
        percentile_against(class_values(pool, "a", "question_similarity"), 0.62)
    )
    standardized = standardize_topic_signals_within_pool(pool, outside, classes)
    assert standardized["outside-title-only"].question_similarity > standardized["outside-abstract"].question_similarity  # type: ignore[operator]
    # Outside papers never join a reference: the pool papers' values are the same with or without them.
    alone = normalize_topic_signals_within_pool(pool, None, title_only)
    assert all(normalized[paper_id] == alone[paper_id] for paper_id in pool)


def ranking_of(
    pool: dict[str, ScreeningSignals], title_only: frozenset[str], normalization: str, fusion: str = "weighted"
):
    topic_input = TopicRankingInput(
        "topic",
        pool,
        normalize_topic_signals_within_pool(pool, None, title_only),
        standardize_topic_signals_within_pool(pool, None, title_only),
        title_only_paper_ids=title_only,
    )
    settings = replace(ScreeningSettings(), normalization=normalization, fusion=fusion)
    return fuse_ranking_inputs(RankingInputs({"topic": topic_input}), settings).topics["topic"]


@pytest.mark.parametrize(
    ("normalization", "fusion"), [("standard", "weighted"), ("percentile", "weighted"), ("standard", "rrf")]
)
def test_title_only_papers_reach_the_top_of_the_fused_ranking_and_the_fused_percentile_spans_the_whole_pool(
    normalization, fusion
):
    pool, title_only = pool_with_two_classes()
    topic_ranking = ranking_of(pool, title_only, normalization, fusion)
    fused = topic_ranking.fused_scores()
    assert len(fused) == len(pool)  # one ranking over the whole pool
    best_30 = sorted(fused, key=lambda paper_id: (-fused[paper_id], paper_id))[:30]
    assert any(paper_id in title_only for paper_id in best_30)
    without_classes = ranking_of(pool, frozenset(), normalization, fusion).fused_scores()
    best_30_today = sorted(without_classes, key=lambda paper_id: (-without_classes[paper_id], paper_id))[:30]
    assert not any(paper_id in title_only for paper_id in best_30_today)
    if fusion == "weighted" and normalization == "standard":
        assert max(fused.values()) == pytest.approx(1 - 0.5 / len(pool))  # a percentile over the whole pool


def test_the_ranking_says_which_papers_were_compared_within_the_title_only_class():
    pool, title_only = pool_with_two_classes()
    topic_ranking = ranking_of(pool, title_only, "standard")
    explanation = topic_ranking.explain("t001")
    assert explanation["title_only"] is True
    assert explanation["compared_within_title_only_class"] is True
    assert explanation["title_only_class_size"] == CLASS_SIZE
    assert topic_ranking.explain("a001")["compared_within_title_only_class"] is False
    small_pool, small_title_only = pool_with_two_classes(title_only_count=5)
    assert (
        ranking_of(small_pool, small_title_only, "standard").explain("t001")["compared_within_title_only_class"]
        is False
    )


def test_class_relative_normalization_is_deterministic_whatever_the_order_of_the_pool():
    pool, title_only = pool_with_two_classes()
    shuffled_ids = list(pool)
    random.Random(3).shuffle(shuffled_ids)
    shuffled = {paper_id: pool[paper_id] for paper_id in shuffled_ids}
    assert (
        ranking_of(pool, title_only, "standard").fused_scores()
        == ranking_of(shuffled, title_only, "standard").fused_scores()
    )
    assert normalize_topic_signals_within_pool(pool, None, title_only) == normalize_topic_signals_within_pool(
        shuffled, None, title_only
    )


def test_the_raw_score_floor_holds_a_title_only_paper_to_the_same_share_of_its_class():
    with_abstract = {f"a{index}": 0.40 + index / 1000 for index in range(100)}  # 0.400 .. 0.499
    title_only_scores = {f"t{index}": 0.20 + index / 1000 for index in range(50)}  # 0.200 .. 0.249
    mapped = floor_comparable_scores({**with_abstract, **title_only_scores}, frozenset(title_only_scores))
    comparable = {paper_id: float(score) for paper_id, score in mapped.items() if score is not None}
    assert all(comparable[paper_id] == score for paper_id, score in with_abstract.items())
    # The median title-only paper stands where the median paper with an abstract stands.
    assert comparable["t25"] == pytest.approx(0.45, abs=0.002)
    assert comparable["t49"] > comparable["t0"]
    floor = 0.45  # removes about half of the papers with an abstract ...
    removed_share = sum(comparable[paper_id] < floor for paper_id in title_only_scores) / len(title_only_scores)
    assert removed_share == pytest.approx(0.5, abs=0.04)  # ... and about half of the title-only ones, not all


def test_the_raw_score_floor_applies_unchanged_when_a_class_is_too_small_for_its_own_reference():
    with_abstract = {f"a{index}": 0.40 + index / 1000 for index in range(100)}
    title_only_scores = {f"t{index}": 0.2 for index in range(MINIMUM_TEXT_CLASS_SIZE - 1)}
    comparable = floor_comparable_scores({**with_abstract, **title_only_scores}, frozenset(title_only_scores))
    assert comparable == {**with_abstract, **title_only_scores}
