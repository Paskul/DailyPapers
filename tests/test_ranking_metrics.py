"""The ranking metrics, checked against small examples worked out by hand."""

from __future__ import annotations

import math

import pytest

from paperwatch.pipeline.evaluation.ranking_metrics import (
    RankingMetrics,
    average_precision,
    average_ranking_metrics,
    compute_ranking_metrics,
    first_relevant_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

# Five ranked items; "b" (grade 3) and "d" (grade 4) are relevant at a threshold of 3, "e" has grade 1.
RANKED = ["a", "b", "c", "d", "e"]
GRADES = {"a": 0.0, "b": 3.0, "c": 0.0, "d": 4.0, "e": 1.0}
THRESHOLD = 3.0


def test_recall_at_k_counts_the_relevant_items_found_in_the_top_k() -> None:
    assert recall_at_k(RANKED, GRADES, 1, THRESHOLD) == 0.0
    assert recall_at_k(RANKED, GRADES, 2, THRESHOLD) == 0.5
    assert recall_at_k(RANKED, GRADES, 4, THRESHOLD) == 1.0


def test_recall_counts_a_relevant_item_that_was_never_ranked_as_missed() -> None:
    assert recall_at_k(["b"], GRADES, 10, THRESHOLD) == 0.5


def test_precision_at_k_divides_by_k_even_when_the_list_is_shorter() -> None:
    assert precision_at_k(RANKED, GRADES, 2, THRESHOLD) == 0.5
    assert precision_at_k(RANKED, GRADES, 4, THRESHOLD) == 0.5
    assert precision_at_k(["b"], GRADES, 4, THRESHOLD) == 0.25


def test_reciprocal_rank_is_one_over_the_rank_of_the_first_relevant_item() -> None:
    assert reciprocal_rank(RANKED, GRADES, THRESHOLD) == 0.5
    assert reciprocal_rank(["d", "b"], GRADES, THRESHOLD) == 1.0
    assert reciprocal_rank(["a", "c"], GRADES, THRESHOLD) == 0.0


def test_first_relevant_rank_is_one_based_and_none_when_nothing_relevant_is_ranked() -> None:
    assert first_relevant_rank(RANKED, GRADES, THRESHOLD) == 2
    assert first_relevant_rank(["a", "c"], GRADES, THRESHOLD) is None


def test_ndcg_at_k_uses_the_grade_as_gain_and_the_ideal_order_of_all_graded_items() -> None:
    # Top 3 holds gains 0, 3, 0. The ideal top 3 holds the grades 4, 3, 1.
    expected = (3 / math.log2(3)) / (4 / math.log2(2) + 3 / math.log2(3) + 1 / math.log2(4))
    assert ndcg_at_k(RANKED, GRADES, 3) == pytest.approx(expected)


def test_ndcg_is_one_for_the_ideal_order_and_zero_for_a_list_without_gain() -> None:
    assert ndcg_at_k(["d", "b", "e", "a", "c"], GRADES, 5) == pytest.approx(1.0)
    assert ndcg_at_k(["a", "c"], GRADES, 5) == 0.0


def test_ndcg_is_zero_when_no_item_has_a_grade() -> None:
    assert ndcg_at_k(["a"], {"a": 0.0}, 3) == 0.0


def test_average_precision_averages_the_precision_at_each_relevant_rank() -> None:
    # Relevant "b" at rank 2 (precision 1/2) and "d" at rank 4 (precision 2/4).
    assert average_precision(RANKED, GRADES, THRESHOLD) == pytest.approx((1 / 2 + 2 / 4) / 2)


def test_average_precision_counts_unranked_relevant_items_as_zero() -> None:
    assert average_precision(["b"], GRADES, THRESHOLD) == pytest.approx((1 / 1) / 2)


def test_the_relevance_threshold_decides_which_items_count_as_relevant() -> None:
    # At a threshold of 1 the item "e" is relevant too: three relevant items, two of them in the top 4.
    assert recall_at_k(RANKED, GRADES, 4, 1.0) == pytest.approx(2 / 3)
    assert recall_at_k(RANKED, GRADES, 5, 1.0) == 1.0


def test_an_item_missing_from_the_grades_counts_as_not_relevant() -> None:
    assert recall_at_k(["x", "b"], {"b": 3.0}, 1, THRESHOLD) == 0.0
    assert ndcg_at_k(["x", "b"], {"b": 3.0}, 2) == pytest.approx(1 / math.log2(3))


def test_compute_ranking_metrics_gathers_every_metric_for_every_cutoff() -> None:
    metrics = compute_ranking_metrics(RANKED, GRADES, cutoffs=(2, 5), relevance_threshold=THRESHOLD)
    assert metrics.recall == {2: 0.5, 5: 1.0}
    assert metrics.precision == {2: 0.5, 5: 0.4}
    assert metrics.reciprocal_rank == 0.5
    assert metrics.first_relevant_rank == 2
    assert set(metrics.ndcg) == {2, 5}
    flat = metrics.as_flat_dict()
    assert flat["recall@2"] == 0.5
    assert flat["precision@5"] == 0.4
    assert flat["mrr"] == 0.5
    assert flat["map"] == pytest.approx(0.5)
    assert flat["first_relevant_rank"] == 2


def test_compute_ranking_metrics_refuses_a_topic_without_a_relevant_item() -> None:
    with pytest.raises(ValueError, match="no item reaches the relevance threshold"):
        compute_ranking_metrics(RANKED, {"a": 1.0}, relevance_threshold=3.0)


def test_compute_ranking_metrics_refuses_a_list_that_holds_an_item_twice() -> None:
    with pytest.raises(ValueError, match="twice"):
        compute_ranking_metrics(["b", "b"], GRADES, relevance_threshold=THRESHOLD)


def test_a_non_positive_cutoff_is_refused() -> None:
    with pytest.raises(ValueError, match="positive"):
        compute_ranking_metrics(RANKED, GRADES, cutoffs=(0,), relevance_threshold=THRESHOLD)


def test_a_negative_grade_is_refused() -> None:
    with pytest.raises(ValueError, match="negative"):
        ndcg_at_k(["a"], {"a": -1.0}, 1)


def test_a_perfect_ranking_scores_one_everywhere_it_can() -> None:
    metrics = compute_ranking_metrics(["d", "b", "e", "a", "c"], GRADES, cutoffs=(2,), relevance_threshold=THRESHOLD)
    assert metrics.recall[2] == 1.0
    assert metrics.precision[2] == 1.0
    assert metrics.reciprocal_rank == 1.0
    assert metrics.average_precision == pytest.approx(1.0)
    assert metrics.ndcg[2] == pytest.approx(1.0)


def test_averages_over_topics_are_unweighted_and_keep_the_per_topic_values_apart() -> None:
    perfect = compute_ranking_metrics(["b", "x"], {"b": 1.0}, cutoffs=(1,), relevance_threshold=1.0)
    second_place = compute_ranking_metrics(["x", "b"], {"b": 1.0}, cutoffs=(1,), relevance_threshold=1.0)
    never_found = compute_ranking_metrics(["x", "y"], {"b": 1.0}, cutoffs=(1,), relevance_threshold=1.0)
    mean = average_ranking_metrics([perfect, second_place, never_found])
    assert mean.recall[1] == pytest.approx(1 / 3)
    assert mean.reciprocal_rank == pytest.approx((1 + 0.5 + 0) / 3)
    # Only the two topics that found something enter the mean rank.
    assert mean.first_relevant_rank == pytest.approx(1.5)
    assert perfect.recall[1] == 1.0
    assert never_found.first_relevant_rank is None


def test_the_mean_first_relevant_rank_is_none_when_no_topic_found_anything() -> None:
    never_found = compute_ranking_metrics(["x"], {"b": 1.0}, cutoffs=(1,), relevance_threshold=1.0)
    assert average_ranking_metrics([never_found]).first_relevant_rank is None


def test_averaging_nothing_is_refused() -> None:
    with pytest.raises(ValueError, match="nothing to average"):
        average_ranking_metrics([])


def test_flat_metrics_survive_a_round_trip_through_their_stored_form() -> None:
    metrics = compute_ranking_metrics(RANKED, GRADES, cutoffs=(2, 5), relevance_threshold=THRESHOLD)
    restored = RankingMetrics.from_flat_dict(metrics.as_flat_dict())
    assert restored == metrics
