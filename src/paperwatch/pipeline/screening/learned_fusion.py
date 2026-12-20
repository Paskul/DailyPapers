"""The learned fusion: per-topic signal weights fitted on the labels the program already has, made safe by
construction because those labels are few and biased.

Labels for one topic (assembled in candidate_ranking.py):
    relevant        an assessed reading whose topic score reaches `learned_relevant_assessment_score`; a paper the
                    user marked relevant or seed; a seed of the topic whose signals were stored before it became one
    not relevant    an assessed reading below that score; a paper the user marked not relevant
    weak negative   a deterministic sample of low-scoring candidates of today's pool (never promoted), with a small
                    weight: the readings are all near misses of the current ranker, so without these the model would
                    never see an ordinary irrelevant paper. They train, but never count as labels or get evaluated.

The model is a logistic regression on the signals' pool percentiles (a missing signal counts as the neutral 0.5),
with numpy only and no randomness:
  * every weight is constrained to be non-negative (projected gradient descent), since every signal is built so
    that more is better;
  * the weights are pulled towards the DEFAULT weights, not towards zero: first a one-dimensional fit finds the
    scale c at which the default weighted score best predicts the labels, then the penalty
    PRIOR_STRENGTH / 2 x |w - c x default|^2 keeps the weights near c x default. The fused score is the weighted
    mean of the percentiles with the fitted weights, which does not depend on c: with little evidence the learned
    ranker IS the weighted ranker;
  * only signals whose default weight is above 0 take part (an operator's 0 switches a signal off for good);
  * fixed folds (labels sorted by class and a hash of the paper id, dealt round robin), a fixed iteration count,
    and the default weights as the starting point.

Evidence gate: the fitted weights are used only with at least `minimum_labels` labels, at least
`minimum_labels_per_class` of each class, AND a mean cross-validated ROC AUC on the labelled papers at least that of
the default weights on the same folds. Otherwise the topic uses the weighted fusion, and the reason is returned.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from paperwatch.core.ranking_signals import FusionMode, RankingSignal

LEARNED_FUSION_VERSION = "learned-fusion-v1"  # bump when the training or the labels change meaning
CROSS_VALIDATION_FOLDS = 5
TRAINING_ITERATIONS = 400
SCALE_FIT_ITERATIONS = 25
PRIOR_STRENGTH = 20.0  # in units of one label's weight: noise in a few dozen labels barely moves the weights
MINIMUM_PRIOR_SCALE = 1.0  # the prior never centres on weights that are (nearly) zero
NEUTRAL_PERCENTILE = 0.5
SCALE_FIT_RIDGE = 1e-3


class LabelSource(StrEnum):
    ASSESSMENT = "assessment"
    FEEDBACK = "feedback"
    SEED = "seed"
    WEAK_NEGATIVE = "weak_negative"
    TRIAGE = "triage"  # the model's abstract rating (3-4 relevant, 0-1 not; 2 is no label)


# How much one label of each source weighs in training: the user's own verdict counts most.
LABEL_WEIGHT_BY_SOURCE: dict[LabelSource, float] = {
    LabelSource.ASSESSMENT: 1.0,
    LabelSource.FEEDBACK: 2.0,
    LabelSource.SEED: 1.0,
    LabelSource.WEAK_NEGATIVE: 0.2,
    LabelSource.TRIAGE: 0.5,  # judged from the abstract alone, by the model: below an assessed full reading
}


@dataclass(frozen=True)
class LabelledPaper:
    """One training example: its pool percentiles in `fitted_signals` order (None = unavailable)."""

    paper_id: str
    relevant: bool
    source: LabelSource
    features: tuple[float | None, ...]

    @property
    def counts_as_label(self) -> bool:
        return self.source != LabelSource.WEAK_NEGATIVE

    @property
    def sample_weight(self) -> float:
        return LABEL_WEIGHT_BY_SOURCE[self.source]


@dataclass(frozen=True)
class LearnedFusionDecision:
    """What one topic ranks by, the fitted weights (empty when not fitted), and the evidence behind the decision."""

    fusion: FusionMode  # LEARNED or WEIGHTED
    reason: str
    weights: dict[RankingSignal, float]
    relevant_labels: int
    not_relevant_labels: int
    weak_negatives: int
    learned_quality: float | None = None
    default_quality: float | None = None


def _feature_matrix(examples: list[LabelledPaper], signal_count: int) -> np.ndarray:
    return np.array(
        [[np.nan if value is None else value for value in example.features] for example in examples], dtype=np.float64
    ).reshape(len(examples), signal_count)


def fused_scores(features: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """The weighted mean over the AVAILABLE features with weight above 0 (as the weighted fusion), 0.5 if none."""
    available = ~np.isnan(features) & (weights > 0)[None, :]
    filled = np.where(available, features, 0.0)
    weight_sums = available.astype(np.float64) @ weights
    numerators = filled @ weights
    return np.where(weight_sums > 0, numerators / np.where(weight_sums > 0, weight_sums, 1.0), NEUTRAL_PERCENTILE)


def ranking_auc(scores: np.ndarray, relevant: np.ndarray) -> float | None:
    """ROC AUC: the share of (relevant, not relevant) pairs ranked correctly, ties counting half; None without both."""
    positive_scores = scores[relevant]
    negative_scores = scores[~relevant]
    if positive_scores.size == 0 or negative_scores.size == 0:
        return None
    wins = (positive_scores[:, None] > negative_scores[None, :]).sum()
    ties = (positive_scores[:, None] == negative_scores[None, :]).sum()
    return float((wins + 0.5 * ties) / (positive_scores.size * negative_scores.size))


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(values, -40.0, 40.0))), dtype=np.float64)


def _fit_prior_scale(default_scores: np.ndarray, labels: np.ndarray, sample_weights: np.ndarray) -> tuple[float, float]:
    """(scale, intercept) of a one-feature logistic regression on the default fused score (fixed Newton steps)."""
    design = np.column_stack([default_scores, np.ones_like(default_scores)])
    parameters = np.zeros(2, dtype=np.float64)
    for _iteration in range(SCALE_FIT_ITERATIONS):
        probabilities = _sigmoid(design @ parameters)
        gradient = design.T @ (sample_weights * (probabilities - labels)) + SCALE_FIT_RIDGE * parameters
        curvature = sample_weights * probabilities * (1.0 - probabilities)
        hessian = (design * curvature[:, None]).T @ design + SCALE_FIT_RIDGE * np.eye(2)
        parameters = parameters - np.linalg.solve(hessian, gradient)
    return float(parameters[0]), float(parameters[1])


def fit_nonnegative_weights(
    features: np.ndarray, labels: np.ndarray, sample_weights: np.ndarray, default_weights: np.ndarray
) -> np.ndarray:
    """Weights >= 0 of a logistic regression regularized towards the scaled default weights (module docstring),
    rescaled to the default weights' sum (the fused score does not depend on scale)."""
    filled_features = np.where(np.isnan(features), NEUTRAL_PERCENTILE, features)
    default_direction = default_weights / default_weights.sum()
    scale, intercept = _fit_prior_scale(filled_features @ default_direction, labels, sample_weights)
    prior_center = max(scale, MINIMUM_PRIOR_SCALE) * default_direction
    weights = prior_center.copy()
    design_with_intercept = np.column_stack([filled_features, np.ones(len(filled_features))])
    lipschitz_bound = 0.25 * float(sample_weights.max()) * float(np.linalg.norm(design_with_intercept, 2)) ** 2
    step = 1.0 / (lipschitz_bound + PRIOR_STRENGTH)
    for _iteration in range(TRAINING_ITERATIONS):
        residuals = sample_weights * (_sigmoid(filled_features @ weights + intercept) - labels)
        weights = np.maximum(
            weights - step * (filled_features.T @ residuals + PRIOR_STRENGTH * (weights - prior_center)), 0.0
        )
        intercept -= step * float(residuals.sum())
    if weights.sum() <= 0:
        return default_weights.copy()
    return np.asarray(weights / weights.sum() * default_weights.sum(), dtype=np.float64)


def _fold_of_each_label(labels: list[LabelledPaper]) -> list[int]:
    """Stratified, fixed folds: sorted by class, then by a hash of the paper id, dealt round robin."""
    order = sorted(
        range(len(labels)),
        key=lambda index: (
            labels[index].relevant,
            hashlib.sha256(labels[index].paper_id.encode("utf-8")).hexdigest(),
        ),
    )
    folds = [0] * len(labels)
    for position, index in enumerate(order):
        folds[index] = position % CROSS_VALIDATION_FOLDS
    return folds


# How a label of each source is named where the evidence gate explains itself (status, explain, the dashboard).
LABEL_SOURCE_WORDS: dict[LabelSource, str] = {
    LabelSource.ASSESSMENT: "assessed readings",
    LabelSource.FEEDBACK: "your verdicts",
    LabelSource.SEED: "example papers",
    LabelSource.TRIAGE: "abstract ratings",
}


def describe_too_few_labels(labels: list[LabelledPaper], *, minimum_labels: int, minimum_per_class: int) -> str:
    """Which kind of label is short, how many there are and how many are needed, and what was counted: each labelled
    paper once, under its strongest source (feedback over an example paper over a reading over a triage rating)."""
    relevant_count = sum(label.relevant for label in labels)
    not_relevant_count = len(labels) - relevant_count
    short = []
    if relevant_count < minimum_per_class:
        short.append(f"{relevant_count} relevant, at least {minimum_per_class} needed")
    if not_relevant_count < minimum_per_class:
        short.append(f"{not_relevant_count} not relevant, at least {minimum_per_class} needed")
    if len(labels) < minimum_labels:
        short.append(f"{len(labels)} in all, at least {minimum_labels} needed")
    by_source = [
        f"{words} {count}"
        for source, words in LABEL_SOURCE_WORDS.items()
        if (count := sum(label.source == source for label in labels))
    ]
    counted = (
        f"{len(labels)} labelled papers ({relevant_count} relevant, {not_relevant_count} not relevant): "
        + ", ".join(by_source)
        if by_source
        else "no labelled paper yet"
    )
    return f"too few labels: {'; '.join(short)}. Counted, each paper once: {counted}"


def decide_learned_fusion(
    examples: list[LabelledPaper],
    default_weight_by_signal: Mapping[RankingSignal, float],
    *,
    minimum_labels: int,
    minimum_labels_per_class: int,
) -> LearnedFusionDecision:
    """Fit, cross-validate and decide for one topic. `examples` hold features in the order of
    `default_weight_by_signal`'s keys (the signals whose default weight is above 0)."""
    fitted_signals = tuple(default_weight_by_signal)
    # Sorted, so the floating-point sums do not depend on the order the examples came in.
    ordered_examples = sorted(examples, key=lambda example: (example.source.value, example.paper_id))
    labels = [example for example in ordered_examples if example.counts_as_label]
    weak_negatives = [example for example in ordered_examples if not example.counts_as_label]
    relevant_count = sum(example.relevant for example in labels)
    not_relevant_count = len(labels) - relevant_count

    def weighted_because(
        reason: str,
        weights: dict[RankingSignal, float] | None = None,
        learned_quality: float | None = None,
        default_quality: float | None = None,
    ) -> LearnedFusionDecision:
        return LearnedFusionDecision(
            fusion=FusionMode.WEIGHTED,
            reason=reason,
            weights=weights or {},
            relevant_labels=relevant_count,
            not_relevant_labels=not_relevant_count,
            weak_negatives=len(weak_negatives),
            learned_quality=learned_quality,
            default_quality=default_quality,
        )

    if (
        len(labels) < minimum_labels
        or relevant_count < minimum_labels_per_class
        or not_relevant_count < minimum_labels_per_class
    ):
        return weighted_because(
            describe_too_few_labels(labels, minimum_labels=minimum_labels, minimum_per_class=minimum_labels_per_class)
        )
    if not fitted_signals or sum(default_weight_by_signal.values()) <= 0:
        return weighted_because("no signal has a default weight above 0")

    default_weights = np.array([default_weight_by_signal[signal] for signal in fitted_signals], dtype=np.float64)
    label_features = _feature_matrix(labels, len(fitted_signals))
    label_targets = np.array([float(example.relevant) for example in labels])
    label_weights = np.array([example.sample_weight for example in labels])
    weak_features = _feature_matrix(weak_negatives, len(fitted_signals))
    weak_weights = np.array([example.sample_weight for example in weak_negatives])

    folds = np.array(_fold_of_each_label(labels))
    learned_qualities: list[float] = []
    default_qualities: list[float] = []
    for fold in range(CROSS_VALIDATION_FOLDS):
        held_out = folds == fold
        relevant_held_out = label_targets[held_out] > 0.5
        if relevant_held_out.all() or not relevant_held_out.any():
            continue
        training_features = np.vstack([label_features[~held_out], weak_features])
        training_targets = np.concatenate([label_targets[~held_out], np.zeros(len(weak_negatives))])
        training_weights = np.concatenate([label_weights[~held_out], weak_weights])
        fold_weights = fit_nonnegative_weights(training_features, training_targets, training_weights, default_weights)
        learned_auc = ranking_auc(fused_scores(label_features[held_out], fold_weights), relevant_held_out)
        default_auc = ranking_auc(fused_scores(label_features[held_out], default_weights), relevant_held_out)
        if learned_auc is not None and default_auc is not None:
            learned_qualities.append(learned_auc)
            default_qualities.append(default_auc)
    if not learned_qualities:
        return weighted_because("no cross-validation fold held labels of both kinds")
    learned_quality = float(np.mean(learned_qualities))
    default_quality = float(np.mean(default_qualities))

    final_weights = fit_nonnegative_weights(
        np.vstack([label_features, weak_features]),
        np.concatenate([label_targets, np.zeros(len(weak_negatives))]),
        np.concatenate([label_weights, weak_weights]),
        default_weights,
    )
    weight_by_signal = {signal: float(weight) for signal, weight in zip(fitted_signals, final_weights)}
    if learned_quality < default_quality:
        return weighted_because(
            f"the fitted weights rank the labelled papers worse than the default weights in cross-validation "
            f"(ROC AUC {learned_quality:.3f} < {default_quality:.3f})",
            weights=weight_by_signal,
            learned_quality=learned_quality,
            default_quality=default_quality,
        )
    return LearnedFusionDecision(
        fusion=FusionMode.LEARNED,
        reason=(
            f"enough labels ({relevant_count} relevant, {not_relevant_count} not relevant) and cross-validated "
            f"ROC AUC {learned_quality:.3f} >= {default_quality:.3f} of the default weights"
        ),
        weights=weight_by_signal,
        relevant_labels=relevant_count,
        not_relevant_labels=not_relevant_count,
        weak_negatives=len(weak_negatives),
        learned_quality=learned_quality,
        default_quality=default_quality,
    )
