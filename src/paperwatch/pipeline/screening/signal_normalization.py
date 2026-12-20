"""Put every screening signal on the same scale before combining them: its percentile within the topic's pool.

Why: the raw signals do not share a scale. Embedding cosines bunch up in a narrow band that depends on the model and
on how a topic is worded (bge-base gave 0.53-0.75 for one live topic and 0.43-0.47 for another), while the phrase
signal is mostly exactly 0 or 1. A fixed weighted sum of raw values therefore lets the phrase signal swing a score
more than its weight says, and makes one topic's scores look better than another's for reasons unrelated to
relevance. That matters wherever topics are compared: the best-topic choice, the spare slots, the near-cutoff picks.

How: for each topic and each available signal, every candidate in the CURRENT POOL (the unpromoted candidates of this
run) gets the mid-rank percentile of its raw value among the pool's values for that topic:

    percentile = (number of candidates with a lower value + 0.5 × number with an equal value) / pool size

so the median candidate gets about 0.5, ties share one value (every candidate without a phrase match gets the same
low-ish percentile), and a lone candidate gets 0.5. The percentiles are then combined with the configured weights by
the same formula as before (screening_score.combine_screening_signals): unavailable signals are still omitted.

Consequences, by design:
  * within one signal the ranking is unchanged (a seeds-only topic ranks exactly as before);
  * a topic's scores mean "position among today's candidates for this topic", so topics are comparable;
  * the normalized score depends on the pool, so it is computed at promotion time and never cached. The RAW signals
    stay stored and cached (candidate_topic_scores), and the promotion row keeps both scores plus the pool size;
  * `minimum_screening_score` therefore reads as a relative position (0.8 = top fifth of the pool). An absolute
    floor, if one is ever wanted, belongs on the raw signals.

The alternative, `[screening] normalization = "standard"` (standardize_topic_signals_within_pool): each available
signal becomes its z-score within the pool, (value - pool mean) / pool standard deviation, clipped to
±STANDARD_SCORE_CLIP; a pool paper without the signal gets 0 (the pool's mean). A signal no pool paper has, or with
the same value for every pool paper, says nothing and stays None. The weighted mean of these is then turned into its
pool percentile (candidate_ranking.py), so the fused score keeps its meaning (a position in the pool). Unlike
percentiles, standard scores keep HOW FAR a paper stands out on a signal: a paper far above the pool on the seed
similarity is not pulled back to the level of one that is merely above the median.

Text classes, in both normalizations: the signals computed from a paper's own text (TEXT_CLASS_SIGNALS) sit on a
lower scale when the paper has no abstract, because a title alone shares fewer words and less meaning with the topic
(on a real pool with a third of its candidates without an abstract: median question similarity 0.654 against 0.712,
lexical relevance 0.144 against 0.388), while the signals that do not read the text (discovery evidence, citation
prior) do not differ. So a text signal is scaled among the pool papers of the paper's own TEXT CLASS: papers without
an abstract against each other, papers with an abstract against each other. A class with fewer than
MINIMUM_TEXT_CLASS_SIZE values (or with one value only) has no reference of its own and its papers are scaled
against the whole pool, as before. Labelled papers outside the pool are placed against the reference of their own
class. The fused value's final percentile (normalization "standard") stays over the whole pool. This assumes that
the two classes hold about the same share of relevant papers; docs/RANKING.md has the measurements and the limits.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from dataclasses import replace
from enum import StrEnum
from typing import Any

from paperwatch.core.ranking_signals import RANKING_SIGNALS, RankingSignal
from paperwatch.pipeline.screening.screening_score import ScreeningSignals, SignalWeights, combine_screening_signals

SIGNAL_FIELD_NAMES = tuple(signal.value for signal in RANKING_SIGNALS)
STANDARD_SCORE_CLIP = 3.0  # standard scores are clipped to ±3 pool standard deviations
# The signals computed from the paper's own text: a title alone gives them a lower scale than title and abstract.
TEXT_CLASS_SIGNALS: tuple[RankingSignal, ...] = (
    RankingSignal.QUESTION_SIMILARITY,
    RankingSignal.SEED_SIMILARITY,
    RankingSignal.PHRASE_MATCH,
    RankingSignal.LEXICAL_RELEVANCE,
    RankingSignal.FEEDBACK_SIMILARITY,
)
TEXT_CLASS_SIGNAL_FIELD_NAMES = frozenset(signal.value for signal in TEXT_CLASS_SIGNALS)
# A text class is scaled within itself only with at least this many pool papers that have the signal: below it the
# class's mean, deviation and percentiles are too unsteady and the whole pool is the reference, as for a paper with
# an abstract. Measurements in docs/RANKING.md ("Candidates without an abstract").
MINIMUM_TEXT_CLASS_SIZE = 30


class TextClass(StrEnum):
    """Which reference a signal value is scaled against."""

    POOL = "pool"  # every pool paper that has the signal
    TITLE_ONLY = "title_only"  # the pool papers without an abstract
    WITH_ABSTRACT = "with_abstract"  # the pool papers with an abstract


def midrank_percentiles(raw_values: list[float]) -> list[float]:
    """The mid-rank percentile of each value among all of them, in input order (see the module docstring)."""
    sorted_values = sorted(raw_values)
    pool_size = len(sorted_values)
    return [
        (
            bisect_left(sorted_values, value)
            + 0.5 * (bisect_right(sorted_values, value) - bisect_left(sorted_values, value))
        )
        / pool_size
        for value in raw_values
    ]


def percentile_against(sorted_reference_values: list[float], value: float) -> float:
    """The mid-rank percentile of `value` among the sorted reference values (0.5 without any reference value)."""
    if not sorted_reference_values:
        return 0.5
    lower = bisect_left(sorted_reference_values, value)
    equal = bisect_right(sorted_reference_values, value) - lower
    return (lower + 0.5 * equal) / len(sorted_reference_values)


def normalize_topic_signals_within_pool(
    signals_by_paper_id: dict[str, ScreeningSignals],
    outside_signals_by_paper_id: dict[str, ScreeningSignals] | None = None,
    title_only_paper_ids: frozenset[str] = frozenset(),
) -> dict[str, ScreeningSignals]:
    """One topic: replace each available raw signal by its percentile among the POOL papers that have that signal;
    a text signal of a paper among the pool papers of its own text class when that class has a reference of its own
    (`text_class_references`). Papers in `outside_signals_by_paper_id` (labelled papers outside the pool) are placed
    against the pool's values (of their class) without joining the reference; they are returned too. A signal no
    pool paper has stays None for outside papers."""
    normalized = dict(signals_by_paper_id)
    outside_signals_by_paper_id = outside_signals_by_paper_id or {}
    normalized.update(
        {paper_id: signals for paper_id, signals in outside_signals_by_paper_id.items() if paper_id not in normalized}
    )
    for field_name in SIGNAL_FIELD_NAMES:
        references = text_class_references(signals_by_paper_id, field_name, title_only_paper_ids)
        sorted_references = {text_class: sorted(values) for text_class, values in references.items()}
        for paper_id, signals in normalized.items():
            raw_value = getattr(signals, field_name)
            in_pool = paper_id in signals_by_paper_id
            if raw_value is None:
                if in_pool:
                    continue  # unavailable for this pool paper: stays None
                percentile: float | None = None
            else:
                reference = sorted_references[_text_class(paper_id, field_name, title_only_paper_ids, references)]
                percentile = percentile_against(reference, raw_value) if reference else None
            update: dict[str, Any] = {field_name: percentile}
            normalized[paper_id] = replace(signals, **update)
    return normalized


def compute_pool_normalized_scores(
    signals_by_paper_and_topic: dict[str, dict[str, ScreeningSignals]], weights: SignalWeights
) -> dict[str, dict[str, float]]:
    """{paper id: {topic id: normalized screening score}} for every (paper, topic) pair the pool holds."""
    signals_by_topic: dict[str, dict[str, ScreeningSignals]] = {}
    for paper_id, signals_by_topic_id in signals_by_paper_and_topic.items():
        for topic_id, signals in signals_by_topic_id.items():
            signals_by_topic.setdefault(topic_id, {})[paper_id] = signals
    normalized_scores: dict[str, dict[str, float]] = {}
    for topic_id, topic_signals in signals_by_topic.items():
        for paper_id, normalized_signals in normalize_topic_signals_within_pool(topic_signals).items():
            combined_score = combine_screening_signals(normalized_signals, weights)
            if combined_score is not None:
                normalized_scores.setdefault(paper_id, {})[topic_id] = combined_score
    return normalized_scores


def standardize_topic_signals_within_pool(
    signals_by_paper_id: dict[str, ScreeningSignals],
    outside_signals_by_paper_id: dict[str, ScreeningSignals] | None = None,
    title_only_paper_ids: frozenset[str] = frozenset(),
) -> dict[str, ScreeningSignals]:
    """One topic: replace each signal by its clipped standard score within the POOL (module docstring); a text signal
    of a paper within the pool papers of its own text class when that class has a reference of its own
    (`text_class_references`). Papers in `outside_signals_by_paper_id` (labelled papers outside the pool) are
    standardized with the pool's (class's) mean and deviation without joining them; they are returned too."""
    outside_signals_by_paper_id = outside_signals_by_paper_id or {}
    standardized = dict(signals_by_paper_id)
    standardized.update(
        {paper_id: signals for paper_id, signals in outside_signals_by_paper_id.items() if paper_id not in standardized}
    )
    for field_name in SIGNAL_FIELD_NAMES:
        references = text_class_references(signals_by_paper_id, field_name, title_only_paper_ids)
        statistics = {text_class: _mean_and_deviation(values) for text_class, values in references.items()}
        for paper_id, signals in standardized.items():
            raw_value = getattr(signals, field_name)
            mean, deviation = statistics[_text_class(paper_id, field_name, title_only_paper_ids, references)]
            if deviation <= 1e-12:
                standard_score: float | None = None
            elif raw_value is None:
                standard_score = 0.0
            else:
                standard_score = max(-STANDARD_SCORE_CLIP, min(STANDARD_SCORE_CLIP, (raw_value - mean) / deviation))
            update: dict[str, Any] = {field_name: standard_score}
            standardized[paper_id] = replace(signals, **update)
    return standardized


def _mean_and_deviation(values: list[float]) -> tuple[float, float]:
    """The mean and the population standard deviation of `values` ((0, 0) without any value)."""
    if not values:
        return 0.0, 0.0
    mean = math.fsum(values) / len(values)
    return mean, math.sqrt(math.fsum((value - mean) ** 2 for value in values) / len(values))


def text_class_references(
    signals_by_paper_id: dict[str, ScreeningSignals], field_name: str, title_only_paper_ids: frozenset[str]
) -> dict[TextClass, list[float]]:
    """The reference values one signal is scaled against, by text class: always the whole pool's values (POOL);
    for a text signal (TEXT_CLASS_SIGNALS) also the values of the pool papers without an abstract (TITLE_ONLY) and
    of those with one (WITH_ABSTRACT), each only when it has at least MINIMUM_TEXT_CLASS_SIZE values that are not
    all equal. A paper of a class without its own reference is scaled against the whole pool."""
    pool_values = {
        paper_id: value
        for paper_id, signals in signals_by_paper_id.items()
        if (value := getattr(signals, field_name)) is not None
    }
    references: dict[TextClass, list[float]] = {TextClass.POOL: list(pool_values.values())}
    if field_name not in TEXT_CLASS_SIGNAL_FIELD_NAMES or not title_only_paper_ids:
        return references
    for text_class, is_title_only in ((TextClass.TITLE_ONLY, True), (TextClass.WITH_ABSTRACT, False)):
        class_values = [
            value for paper_id, value in pool_values.items() if (paper_id in title_only_paper_ids) == is_title_only
        ]
        if len(class_values) >= MINIMUM_TEXT_CLASS_SIZE and len(set(class_values)) > 1:
            references[text_class] = class_values
    return references


def _text_class(
    paper_id: str,
    field_name: str,
    title_only_paper_ids: frozenset[str],
    references: dict[TextClass, list[float]],
) -> TextClass:
    """The reference a paper's signal is scaled against: its own text class's, when that class has one."""
    if field_name not in TEXT_CLASS_SIGNAL_FIELD_NAMES:
        return TextClass.POOL
    own_class = TextClass.TITLE_ONLY if paper_id in title_only_paper_ids else TextClass.WITH_ABSTRACT
    return own_class if own_class in references else TextClass.POOL


def title_only_class_has_own_reference(class_size: int) -> bool:
    """Whether the title-only class is large enough to be compared within itself (MINIMUM_TEXT_CLASS_SIZE)."""
    return class_size >= MINIMUM_TEXT_CLASS_SIZE
