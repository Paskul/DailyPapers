"""The ranking benchmark's result as text for a terminal: one table of configurations by metric, the per-topic
breakdown, and the change against the previous run. Pure: it formats what it is given.

Topic keys are the user's own text, so they are shown with every non-printable character replaced.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from paperwatch.pipeline.evaluation.ranking_benchmark import BenchmarkResult, ConfigurationResult
from paperwatch.pipeline.evaluation.ranking_metrics import RankingMetrics

HASHING_EMBEDDER_IDENTITY_PREFIX = "hashing"
HASHING_EMBEDDER_WARNING = (
    "The embedder is the hashing test stand-in, which matches shared words and has no notion of meaning: these "
    "numbers show regressions and relative differences between configurations, not the quality of the real model."
)
LABEL_SOURCE_DESCRIPTIONS = {
    "graded_corpus": "the graded corpus (invented papers with an intended relevance per topic)",
    "held_out_seeds": "held-out seeds (hidden seed papers ranked among every stored candidate)",
    "assessor_ratings": "assessor ratings (the screening order of the papers that were read, against their ratings)",
}
FULL_RANKER_KIND = "full_ranker"


def printable(untrusted_text: str) -> str:
    """The text with every control or non-printable character replaced by '?': it may come from the user's topics."""
    return "".join(character if character.isprintable() else "?" for character in untrusted_text)


def _metric_columns(cutoffs: Sequence[int]) -> list[tuple[str, str]]:
    """(flat metric name, column heading): recall@k for each k, then MRR, then nDCG@k for each k."""
    return [
        *((f"recall@{cutoff}", f"recall@{cutoff}") for cutoff in cutoffs),
        ("mrr", "MRR"),
        *((f"ndcg@{cutoff}", f"nDCG@{cutoff}") for cutoff in cutoffs),
    ]


def _format_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    widths = [max(len(header[column]), *(len(row[column]) for row in rows)) for column in range(len(header))]

    def line(cells: Sequence[str]) -> str:
        return "  ".join(
            [cells[0].ljust(widths[0]), *(cell.rjust(width) for cell, width in zip(cells[1:], widths[1:]))]
        )

    return [line(header), *(line(row) for row in rows)]


def _value(metrics: Mapping[str, float | None], name: str, template: str = "{:.3f}") -> str:
    value = metrics.get(name)
    return "-" if value is None else template.format(value)


def format_ranking_report(
    result: BenchmarkResult,
    *,
    previous_run_at: str | None = None,
    previous_same_settings: bool = False,
    previous_mean_metrics: Mapping[str, Mapping[str, float]] | None = None,
) -> list[str]:
    columns = _metric_columns(result.cutoffs)
    lines = [
        f"Ranking benchmark on {LABEL_SOURCE_DESCRIPTIONS.get(result.label_source, result.label_source)}",
        (
            f"Embedder: {result.embedder_identity}; topics measured: {len(result.topics_evaluated)}; "
            f"relevant = grade {result.relevance_threshold:g} or more; "
            f"settings fingerprint {result.settings_fingerprint[:12]}"
        ),
    ]
    if result.embedder_identity.startswith(HASHING_EMBEDDER_IDENTITY_PREFIX):
        lines.append(f"NOTE: {HASHING_EMBEDDER_WARNING}")
    lines.append("")
    lines += _format_table(
        ["configuration", *(heading for _name, heading in columns)],
        [
            [
                result_row.configuration.name,
                *(_value(result_row.mean.as_flat_dict(), name) for name, _heading in columns),
            ]
            for result_row in result.configurations
        ],
    )
    headline = _headline_configuration(result)
    if headline is not None:
        lines += ["", f"Per topic, configuration {headline.configuration.name}:"]
        lines += _format_table(
            ["topic", *(heading for _name, heading in columns), "first rank"],
            [
                [
                    printable(topic_key),
                    *(_value(metrics.as_flat_dict(), name) for name, _heading in columns),
                    _value(metrics.as_flat_dict(), "first_relevant_rank", "{:.1f}"),
                ]
                for topic_key, metrics in headline.per_topic.items()
            ],
        )
        lines += ["", f"nDCG@{result.cutoffs[0]} per topic and configuration:"]
        lines += _format_table(
            ["configuration", *(printable(topic_key) for topic_key in result.topics_evaluated)],
            [
                [
                    result_row.configuration.name,
                    *(
                        _per_topic_ndcg(result_row, topic_key, result.cutoffs[0])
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
    lines += [f"Note: {note}" for note in result.notes]
    return lines


def _headline_configuration(result: BenchmarkResult) -> ConfigurationResult | None:
    """The first full-ranker row (the configured fusion mode), else the first row."""
    for configuration_result in result.configurations:
        if configuration_result.configuration.kind == FULL_RANKER_KIND:
            return configuration_result
    return result.configurations[0] if result.configurations else None


def _per_topic_ndcg(configuration_result: ConfigurationResult, topic_key: str, cutoff: int) -> str:
    topic_metrics: RankingMetrics | None = configuration_result.per_topic.get(topic_key)
    return "-" if topic_metrics is None else f"{topic_metrics.ndcg[cutoff]:.3f}"


def _format_change(
    result: BenchmarkResult,
    columns: Sequence[tuple[str, str]],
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
        cells = []
        for name, _heading in columns:
            current_value, previous_value = current_metrics.get(name), previous_metrics.get(name)
            cells.append(
                "-" if current_value is None or previous_value is None else f"{current_value - previous_value:+.3f}"
            )
        rows.append([result_row.configuration.name, *cells])
    if not rows:
        return [*lines, "no configuration of the earlier run is in this one."]
    return [*lines, *_format_table(["configuration", *(heading for _name, heading in columns)], rows)]
