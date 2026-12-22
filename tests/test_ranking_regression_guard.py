"""Guards the ranker against getting worse: the graded corpus, the production ranker, and the hashing test embedder.

If this test fails, a change made the ranker's headline numbers fall below the floors below. Compare before and after
with the benchmark itself, on the same corpus and embedder:

    git stash   (or check out the commit before your change)
    paperwatch evaluate ranking              # stores a run
    git stash pop
    paperwatch evaluate ranking              # prints the change of every configuration against the stored run

The table says which signal or fusion row moved and on which topic. Judge the change with the real embedding model too
(the hashing embedder matches shared words and has no notion of meaning): a change that is better on the real model
but worse here may justify lowering a floor. Lower a floor only with the numbers in the commit message.

The floors lie a little below the values measured when they were set (with the hashing embedder, the corpus's topics,
and the default screening settings), so ordinary refactoring noise does not fail the test but a real regression does.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from paperwatch.app.ranking_evaluation import evaluate_graded_corpus
from paperwatch.config import ScreeningSettings
from paperwatch.core.graded_corpus import load_graded_corpus
from paperwatch.pipeline.evaluation.filler_corpus import with_filler_papers
from paperwatch.pipeline.evaluation.ranking_configurations import ConfigurationKind
from paperwatch.pipeline.evaluation.ranking_report import format_ranking_report

# metric -> (floor, value measured when the floor was set): the `configured` row (the default settings: weights
# 0.25 / 0.5 / 0 / 0.25 / 0.25 / 0.1 / 0.05, fusion "learned", which on this corpus is the weighted fusion, standard
# normalization, near-duplicate rule at 0.98), hashing test embedder.
HEADLINE_FLOORS = {
    "recall@10": (0.65, 0.690),
    "recall@30": (0.88, 0.926),
    "mrr": (0.80, 1.000),
    "ndcg@10": (0.70, 0.734),
    "ndcg@30": (0.82, 0.855),
}
# The same row on the LARGE pool: the corpus plus LARGE_POOL_FILLER filler papers (filler_corpus.py), where the fused
# scores at the top lie close together as in a real pool of thousands. A selection rule that reaches far down the
# ranking fails here even when it helps on the 72-paper pools above: a step that traded the score for diversity (now
# removed) measured 0.769 / 0.926 / 1.000 / 0.797 / 0.864 there and 0.042 / 0.042 / 0.355 / 0.132 / 0.118 here.
LARGE_POOL_FILLER = 2000
LARGE_POOL_FLOORS = {
    "recall@10": (0.37, 0.412),
    "recall@30": (0.80, 0.847),
    "mrr": (0.55, 0.611),
    "ndcg@10": (0.42, 0.464),
    "ndcg@30": (0.62, 0.672),
}
# Every signal the corpus can measure must also stay clearly better than ignoring the ranking on its own: the
# question, seed and lexical signals are what the ranker is built on.
SINGLE_SIGNAL_NDCG_10_FLOORS = {
    "only:question_similarity": (0.60, 0.653),
    "only:seed_similarity": (0.45, 0.504),
    "only:lexical_relevance": (0.72, 0.776),
}


def test_the_full_ranker_keeps_its_headline_metrics_on_the_graded_corpus() -> None:
    settings = replace(ScreeningSettings(), embedding_backend="hashing")
    result = evaluate_graded_corpus(settings, Path("/nonexistent"))
    full_ranker = next(row for row in result.configurations if row.configuration.kind == ConfigurationKind.FULL_RANKER)
    measured = full_ranker.mean.as_flat_dict()
    table = "\n".join(format_ranking_report(result))
    failures = [
        f"{metric} of {full_ranker.configuration.name} is {measured[metric]:.3f}, below the floor {floor:.2f} "
        f"(it was {value_when_set:.3f} when the floor was set)"
        for metric, (floor, value_when_set) in HEADLINE_FLOORS.items()
        if (measured[metric] or 0.0) < floor
    ]
    by_name = {row.configuration.name: row for row in result.configurations}
    failures += [
        f"nDCG@10 of {name} is {by_name[name].mean.ndcg[10]:.3f}, below the floor {floor:.2f} "
        f"(it was {value_when_set:.3f} when the floor was set)"
        for name, (floor, value_when_set) in SINGLE_SIGNAL_NDCG_10_FLOORS.items()
        if name in by_name and by_name[name].mean.ndcg[10] < floor
    ]
    assert not failures, (
        "The ranker got worse on the graded corpus:\n  "
        + "\n  ".join(failures)
        + "\nSee the docstring of tests/test_ranking_regression_guard.py for how to compare before and after.\n\n"
        + table
    )


def test_the_full_ranker_keeps_its_headline_metrics_on_a_large_pool() -> None:
    settings = replace(ScreeningSettings(), embedding_backend="hashing")
    result = evaluate_graded_corpus(
        settings, Path("/nonexistent"), corpus=with_filler_papers(load_graded_corpus(), LARGE_POOL_FILLER)
    )
    full_ranker = next(row for row in result.configurations if row.configuration.kind == ConfigurationKind.FULL_RANKER)
    measured = full_ranker.mean.as_flat_dict()
    failures = [
        f"{metric} of {full_ranker.configuration.name} on the large pool is {measured[metric]:.3f}, below the floor "
        f"{floor:.2f} (it was {value_when_set:.3f} when the floor was set)"
        for metric, (floor, value_when_set) in LARGE_POOL_FLOORS.items()
        if (measured[metric] or 0.0) < floor
    ]
    assert not failures, "\n  ".join(failures) + "\n\n" + "\n".join(format_ranking_report(result))
