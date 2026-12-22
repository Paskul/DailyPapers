"""The ranking benchmark's result as text for a terminal: one table of configurations by metric, the per-topic
breakdown, and the change against the previous run. Pure: it formats what it is given.

Topic keys are the user's own text, so they are shown with every non-printable character replaced.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from paperwatch.pipeline.evaluation.ranking_benchmark import BenchmarkResult, ConfigurationResult
from paperwatch.pipeline.evaluation.ranking_metrics import PAIRS_COMPARED_METRIC, PAIRS_IN_ORDER_METRIC

HASHING_EMBEDDER_IDENTITY_PREFIX = "hashing"
HASHING_EMBEDDER_WARNING = (
    "The embedder is the hashing test stand-in, which matches shared words and has no notion of meaning: these "
    "numbers show regressions and relative differences between configurations, not the quality of the real model."
)
LABEL_SOURCE_DESCRIPTIONS = {
    "graded_corpus": "the graded corpus (invented papers with an intended relevance per topic)",
    "held_out_seeds": "held-out seeds (hidden seed papers ranked among every stored candidate)",
    "assessor_ratings": "assessor ratings (the screening order of the papers that were read, against their ratings)",
    "operator_grades": "your own grades (the would_read column of a label sheet; only graded papers are measured)",
}
FULL_RANKER_KIND = "full_ranker"


def printable(untrusted_text: str) -> str:
    """The text with every control or non-printable character replaced by '?': it may come from the user's topics."""
    return "".join(character if character.isprintable() else "?" for character in untrusted_text)


@dataclass(frozen=True)
class _MetricColumn:
    name: str  # of the flat metric (RankingMetrics.as_flat_dict)
    heading: str
    decimals: int = 3

    def cell(self, metrics: Mapping[str, float | None]) -> str:
        value = metrics.get(self.name)
        if value is None:
            return "-"
        compared = metrics.get(PAIRS_COMPARED_METRIC) if self.name == PAIRS_IN_ORDER_METRIC else None
        return f"{value:.{self.decimals}f}" + (f" of {compared:.0f}" if compared is not None else "")

    def change(self, metrics: Mapping[str, float | None], previous_metrics: Mapping[str, float]) -> str:
        value, previous_value = metrics.get(self.name), previous_metrics.get(self.name)
        return "-" if value is None or previous_value is None else f"{value - previous_value:+.{self.decimals}f}"


FIRST_RANK_COLUMN = _MetricColumn("first_relevant_rank", "first rank", 1)


def _metric_columns(result: BenchmarkResult) -> list[_MetricColumn]:
    """recall@k for each k, then MRR, then nDCG@k for each k. A person's yes/no grades are few, so for them the pairs in
    order come first, as counts, the rest has two decimals, and a cutoff no topic has enough grades for is not shown
    (nor is MRR when there is none left)."""
    if not _counts_pairs(result):
        return _cutoff_columns(result.cutoffs, decimals=3)
    measured_cutoffs = sorted(result.configurations[0].mean.recall)
    return [
        _MetricColumn(PAIRS_IN_ORDER_METRIC, "pairs in order", 0),
        *(_cutoff_columns(measured_cutoffs, decimals=2) if measured_cutoffs else []),
    ]


def _cutoff_columns(cutoffs: Sequence[int], *, decimals: int) -> list[_MetricColumn]:
    return [
        *(_MetricColumn(f"recall@{cutoff}", f"recall@{cutoff}", decimals) for cutoff in cutoffs),
        _MetricColumn("mrr", "MRR", decimals),
        *(_MetricColumn(f"ndcg@{cutoff}", f"nDCG@{cutoff}", decimals) for cutoff in cutoffs),
    ]


def _counts_pairs(result: BenchmarkResult) -> bool:
    return bool(result.configurations) and result.configurations[0].mean.pairs is not None


def format_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    """Aligned lines: the first column to the left, the others to the right."""
    widths = [max(len(header[column]), *(len(row[column]) for row in rows)) for column in range(len(header))]

    def line(cells: Sequence[str]) -> str:
        return "  ".join(
            [cells[0].ljust(widths[0]), *(cell.rjust(width) for cell, width in zip(cells[1:], widths[1:]))]
        ).rstrip()

    return [line(header), *(line(row) for row in rows)]


def format_ranking_report(
    result: BenchmarkResult,
    *,
    previous_run_at: str | None = None,
    previous_same_settings: bool = False,
    previous_mean_metrics: Mapping[str, Mapping[str, float]] | None = None,
) -> list[str]:
    columns = _metric_columns(result)
    lines = [
        f"Ranking benchmark on {LABEL_SOURCE_DESCRIPTIONS.get(result.label_source, result.label_source)}",
        (
            f"Embedder: {result.embedder_identity}; topics measured: {len(result.topics_evaluated)}; relevant = "
            + ("you would read it" if _counts_pairs(result) else f"grade {result.relevance_threshold:g} or more")
            + f"; settings fingerprint {result.settings_fingerprint[:12]}"
        ),
    ]
    if result.embedder_identity.startswith(HASHING_EMBEDDER_IDENTITY_PREFIX):
        lines.append(f"NOTE: {HASHING_EMBEDDER_WARNING}")
    lines.append("")
    lines += format_table(
        ["configuration", *(column.heading for column in columns)],
        [
            [result_row.configuration.name, *(column.cell(result_row.mean.as_flat_dict()) for column in columns)]
            for result_row in result.configurations
        ],
    )
    headline = _headline_configuration(result)
    if headline is not None:
        lines += ["", f"Per topic, configuration {headline.configuration.name}:"]
        topic_columns = [*columns, FIRST_RANK_COLUMN]
        lines += format_table(
            ["topic", *(column.heading for column in topic_columns)],
            [
                [printable(topic_key), *(column.cell(metrics.as_flat_dict()) for column in topic_columns)]
                for topic_key, metrics in headline.per_topic.items()
            ],
        )
        compared_column = (
            _MetricColumn(PAIRS_IN_ORDER_METRIC, "Pairs in order", 0)
            if _counts_pairs(result)
            else _MetricColumn(f"ndcg@{result.cutoffs[0]}", f"nDCG@{result.cutoffs[0]}")
        )
        lines += ["", f"{compared_column.heading} per topic and configuration:"]
        lines += format_table(
            ["configuration", *(printable(topic_key) for topic_key in result.topics_evaluated)],
            [
                [
                    result_row.configuration.name,
                    *(
                        compared_column.cell(result_row.per_topic[topic_key].as_flat_dict())
                        for topic_key in result.topics_evaluated
                    ),
                ]
                for result_row in result.configurations
            ],
        )
    lines += _format_change(result, columns, previous_run_at, previous_same_settings, previous_mean_metrics)
    lines += [
        f"Not measured: {printable(topic_key)}: {printable(reason)}" for topic_key, reason in result.topics_skipped
    ]
    lines += [
        f"Not measured: the top {cutoff}: no topic has more than {cutoff} graded papers (`--k` takes a smaller number)"
        for cutoff in result.cutoffs
        if _counts_pairs(result) and cutoff not in result.configurations[0].mean.recall
    ]
    lines += [f"Note: {note}" for note in result.notes]
    return lines


def _headline_configuration(result: BenchmarkResult) -> ConfigurationResult | None:
    """The first full-ranker row (the configured fusion mode), else the first row."""
    for configuration_result in result.configurations:
        if configuration_result.configuration.kind == FULL_RANKER_KIND:
            return configuration_result
    return result.configurations[0] if result.configurations else None


def _format_change(
    result: BenchmarkResult,
    columns: Sequence[_MetricColumn],
    previous_run_at: str | None,
    previous_same_settings: bool,
    previous_mean_metrics: Mapping[str, Mapping[str, float]] | None,
) -> list[str]:
    if previous_mean_metrics is None or previous_run_at is None:
        return ["", "Change: no earlier run on the same labels and embedder."]
    lines = [
        "",
        f"Change since the run of {previous_run_at} "
        + ("(same settings):" if previous_same_settings else "(the settings or configurations differ):"),
    ]
    rows = []
    for result_row in result.configurations:
        previous_metrics = previous_mean_metrics.get(result_row.configuration.name)
        if previous_metrics is None:
            continue
        current_metrics = result_row.mean.as_flat_dict()
        rows.append(
            [result_row.configuration.name, *(column.change(current_metrics, previous_metrics) for column in columns)]
        )
    if not rows:
        return [*lines, "no configuration of the earlier run is in this one."]
    return [*lines, *format_table(["configuration", *(column.heading for column in columns)], rows)]
