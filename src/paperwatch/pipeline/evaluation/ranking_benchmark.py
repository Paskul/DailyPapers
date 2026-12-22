"""Score rankers against labels: the benchmark's arithmetic, with no database and no model.

A RankingCase is one ranking problem with its answer key: one topic's pool, gathered once by the production ranking
path (ranking_scoring_adapter), and the grade each paper deserves. For each configuration (ranking_configurations) the
benchmark orders the pool under that configuration's settings (ranking_scoring_adapter.order_pool: the production
fusion, then the near-duplicate rule over the top places) and measures the order (ranking_metrics). A topic may have
several cases (the folds of a held-out run); its metrics are their mean, and the benchmark's headline numbers are the
mean over topics, so every topic counts the same.

Ties are broken by a hash of the paper's stable name, which is deterministic and unrelated to relevance. Breaking
ties by the order papers were stored would reward a ranker that cannot tell papers apart whenever relevant papers
happen to come first. A paper that no signal can score is ranked after every scored paper.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from paperwatch.config import ScreeningSettings
from paperwatch.pipeline.evaluation.ranking_configurations import (
    ConfigurationKind,
    RankingConfiguration,
    oracle_triage_order,
)
from paperwatch.pipeline.evaluation.ranking_metrics import (
    RankingMetrics,
    average_ranking_metrics,
    compute_ranking_metrics,
)
from paperwatch.pipeline.evaluation.ranking_scoring_adapter import RankablePool, order_pool

# Settings that change how fast the ranker runs, not what it ranks: they stay out of the settings fingerprint.
SETTINGS_LEFT_OUT_OF_FINGERPRINT = frozenset({"embedding_model_dir", "embedding_threads", "embedding_batch_size"})


@dataclass(frozen=True)
class RankingCase:
    """One topic's pool and answer key. `grades` holds only papers of the pool; a paper without a grade scores 0.

    With `only_graded_papers` nothing is assumed about a paper without a grade: the whole pool is ranked, then the
    order is cut to the graded papers. Its pairs in the right order are counted, and it is measured at a cutoff k only
    when more than k papers are graded (with k or fewer, every order has the same papers in its top k)."""

    topic_key: str
    case_label: str  # e.g. "all papers" or "fold 2 of 4"
    pool: RankablePool
    grades: dict[str, float]
    stable_names: dict[str, str]  # paper id -> a name that does not change between runs, for tie-breaking
    only_graded_papers: bool = False

    def measurable_cutoffs(self, cutoffs: Sequence[int]) -> list[int]:
        return [cutoff for cutoff in cutoffs if not self.only_graded_papers or cutoff < len(self.grades)]


@dataclass(frozen=True)
class ConfigurationResult:
    configuration: RankingConfiguration
    mean: RankingMetrics
    per_topic: dict[str, RankingMetrics]  # by topic key


@dataclass(frozen=True)
class BenchmarkResult:
    label_source: str
    label_source_detail: str
    embedder_identity: str
    settings_fingerprint: str
    cutoffs: tuple[int, ...]
    relevance_threshold: float
    topics_evaluated: tuple[str, ...]
    topics_skipped: tuple[tuple[str, str], ...]  # (topic key, why)
    configurations: tuple[ConfigurationResult, ...]
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_json_dict(self) -> dict[str, Any]:
        """The full result for scripts and for storage."""
        return {
            "label_source": self.label_source,
            "label_source_detail": self.label_source_detail,
            "embedder_identity": self.embedder_identity,
            "settings_fingerprint": self.settings_fingerprint,
            "cutoffs": list(self.cutoffs),
            "relevance_threshold": self.relevance_threshold,
            "topics": list(self.topics_evaluated),
            "topics_skipped": [{"topic": topic_key, "reason": reason} for topic_key, reason in self.topics_skipped],
            "notes": list(self.notes),
            "configurations": [
                {
                    "name": result.configuration.name,
                    "description": result.configuration.description,
                    "kind": str(result.configuration.kind),
                    "mean": result.mean.as_flat_dict(),
                    "per_topic": {topic_key: metrics.as_flat_dict() for topic_key, metrics in result.per_topic.items()},
                }
                for result in self.configurations
            ],
        }

    def mean_metrics_by_configuration(self) -> dict[str, dict[str, float]]:
        """{configuration name: {metric name: value}} of the mean row, without the metrics that have no value."""
        return {
            result.configuration.name: {
                name: value for name, value in result.mean.as_flat_dict().items() if value is not None
            }
            for result in self.configurations
        }


def read_stored_mean_metrics(result_json: str) -> dict[str, dict[str, float]]:
    """The mean metrics of every configuration of a stored result (to_json_dict), as mean_metrics_by_configuration."""
    stored_result = json.loads(result_json)
    return {
        configuration["name"]: {name: value for name, value in configuration["mean"].items() if value is not None}
        for configuration in stored_result["configurations"]
    }


def compute_settings_fingerprint(
    screening_settings: ScreeningSettings,
    configurations: Sequence[RankingConfiguration],
    *,
    cutoffs: Sequence[int],
    relevance_threshold: float,
    label_source: str,
    label_source_detail: str,
) -> str:
    """A hash of everything that decides what the benchmark's numbers mean, except the embedder (stored apart)."""
    fingerprint_fields = {
        "screening_settings": {
            name: value
            for name, value in asdict(screening_settings).items()
            if name not in SETTINGS_LEFT_OUT_OF_FINGERPRINT
        },
        "configurations": [
            [configuration.name, sorted((name, str(value)) for name, value in configuration.setting_overrides.items())]
            for configuration in configurations
        ],
        "cutoffs": list(cutoffs),
        "relevance_threshold": relevance_threshold,
        "label_source": label_source,
        "label_source_detail": label_source_detail,
    }
    return hashlib.sha256(json.dumps(fingerprint_fields, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def rank_case(case: RankingCase, screening_settings: ScreeningSettings, *, diverse_prefix_length: int) -> list[str]:
    """The case's papers, best first, under `screening_settings`; the near-duplicate rule applies to the first
    `diverse_prefix_length` places (the deepest cutoff measured)."""

    def tie_break(paper_id: str) -> str:
        return hashlib.sha256(case.stable_names[paper_id].encode("utf-8")).hexdigest()

    return order_pool(case.pool, screening_settings, tie_break=tie_break, diverse_prefix_length=diverse_prefix_length)


def _ordered(
    case: RankingCase, configuration: RankingConfiguration, screening_settings: ScreeningSettings, depth: int
) -> list[str]:
    order = rank_case(case, screening_settings, diverse_prefix_length=depth)
    if configuration.kind == ConfigurationKind.ORACLE_TRIAGE:
        return oracle_triage_order(order, case.grades)
    if case.only_graded_papers:
        return [paper_id for paper_id in order if paper_id in case.grades]
    return order


def run_ranking_benchmark(
    cases: Sequence[RankingCase],
    screening_settings: ScreeningSettings,
    configurations: Sequence[RankingConfiguration],
    *,
    label_source: str,
    label_source_detail: str,
    embedder_identity: str,
    cutoffs: Sequence[int],
    relevance_threshold: float,
    notes: Sequence[str] = (),
    skipped_topics: Sequence[tuple[str, str]] = (),
) -> BenchmarkResult:
    """Measure every configuration on every case. A case without a relevant paper is left out, and a topic with no
    case left is reported as skipped. Raises ValueError when no topic can be measured at all."""
    measurable_cases = [
        case for case in cases if any(grade > 0 and grade >= relevance_threshold for grade in case.grades.values())
    ]
    skipped = list(skipped_topics)
    measured_topic_keys = list(dict.fromkeys(case.topic_key for case in measurable_cases))
    skipped += [
        (topic_key, "no paper of the pool reaches the relevance threshold")
        for topic_key in dict.fromkeys(case.topic_key for case in cases)
        if topic_key not in measured_topic_keys
    ]
    if not measurable_cases:
        raise ValueError("no topic has a relevant paper in its pool, so there is nothing to measure")
    configuration_results = []
    for configuration in configurations:
        configured_settings = configuration.apply_to(screening_settings)
        metrics_by_topic: dict[str, list[RankingMetrics]] = {}
        for case in measurable_cases:
            metrics_by_topic.setdefault(case.topic_key, []).append(
                compute_ranking_metrics(
                    _ordered(case, configuration, configured_settings, max(cutoffs)),
                    case.grades,
                    cutoffs=case.measurable_cutoffs(cutoffs),
                    relevance_threshold=relevance_threshold,
                    count_pairs=case.only_graded_papers,
                )
            )
        per_topic = {topic_key: average_ranking_metrics(metrics) for topic_key, metrics in metrics_by_topic.items()}
        configuration_results.append(
            ConfigurationResult(configuration, average_ranking_metrics(list(per_topic.values())), per_topic)
        )
    return BenchmarkResult(
        label_source=label_source,
        label_source_detail=label_source_detail,
        embedder_identity=embedder_identity,
        settings_fingerprint=compute_settings_fingerprint(
            screening_settings,
            configurations,
            cutoffs=cutoffs,
            relevance_threshold=relevance_threshold,
            label_source=label_source,
            label_source_detail=label_source_detail,
        ),
        cutoffs=tuple(cutoffs),
        relevance_threshold=relevance_threshold,
        topics_evaluated=tuple(measured_topic_keys),
        topics_skipped=tuple(skipped),
        configurations=tuple(configuration_results),
        notes=tuple(notes),
    )
