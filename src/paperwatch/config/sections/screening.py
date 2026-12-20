"""[screening]: cheap CPU screening of every candidate and the daily promotion of the best ones."""

from __future__ import annotations

from dataclasses import dataclass

from paperwatch.config.problems import FRACTION, NOT_NEGATIVE, AllowedRange, reject_out_of_range_settings
from paperwatch.core.errors import ConfigurationError
from paperwatch.core.ranking_signals import FUSION_MODES, SIGNAL_NORMALIZATIONS, RankingSignal

# "onnx" runs the pinned sentence-embedding model in-process on the CPU; "hashing" is a deterministic word-hashing
# stand-in for offline tests (like model.backend = "fake"), never for real screening.
SUPPORTED_EMBEDDING_BACKENDS = ("onnx", "hashing")
# The setting that holds each signal's weight: the one place that ties a signal to its `[screening]` field.
WEIGHT_SETTING_BY_SIGNAL: dict[RankingSignal, str] = {
    RankingSignal.QUESTION_SIMILARITY: "question_similarity_weight",
    RankingSignal.SEED_SIMILARITY: "seed_similarity_weight",
    RankingSignal.PHRASE_MATCH: "phrase_match_weight",
    RankingSignal.LEXICAL_RELEVANCE: "lexical_relevance_weight",
    RankingSignal.FEEDBACK_SIMILARITY: "feedback_similarity_weight",
    RankingSignal.DISCOVERY_EVIDENCE: "discovery_evidence_weight",
    RankingSignal.CITATION_PRIOR: "citation_prior_weight",
}


@dataclass(frozen=True)
class ScreeningSettings:
    """Cheap CPU screening of every candidate and the daily promotion of the best ones to a reading.

    Signals per (candidate, topic), each 0-1 (paperwatch.pipeline.screening has the exact definitions):
        question similarity   max(0, cosine) between the paper and the topic's question (or its phrases)
        seed similarity       mean max(0, cosine) to the `closest_seed_count` most similar active seeds
        phrase match          fraction of the topic's approved public phrases found verbatim in title + abstract
        lexical relevance     BM25 against the topic's text within the topic's pool, divided by the pool's best
        feedback similarity   closeness to papers marked relevant minus closeness to papers marked not relevant
        discovery evidence    independent discovery routes, and routes tied to the topic's seeds and phrases
        citation prior        citation percentile among pool papers of similar age (papers older than a year)
    `fusion` turns them into the topic's fused score (paperwatch.pipeline.screening.signal_fusion): "weighted" is
    the weighted mean of each available signal's percentile within the topic's pool of unpromoted candidates (an
    unavailable signal is omitted and the weights of the rest are renormalized), "rrf" is reciprocal rank fusion,
    and "learned" fits the weights per topic from labels once there is enough evidence. A paper's screening score is
    its best topic's fused score; `minimum_screening_score` is therefore a relative position (0.8 = top fifth of the
    topic's pool). Starting values; calibrate them from hand labels (`paperwatch label-sample`).
    """

    embedding_backend: str = "onnx"
    embedding_model: str = "bge-base-en-v1.5"  # a name from paperwatch/models/embedding_model_registry.py
    embedding_model_dir: str = "models/bge-base-en-v1.5"  # installed by deploy/install_embedding_model.sh
    # CPU threads per batch; 0 = as many as this machine has cores. Measured: 425 abstracts take 30 s at 16 threads
    # and 60 s at 8.
    embedding_threads: int = 0
    embedding_batch_size: int = 32
    question_similarity_weight: float = 0.25
    seed_similarity_weight: float = 0.5
    phrase_match_weight: float = 0.0
    closest_seed_count: int = 3
    daily_promotion_limit: int = 30  # readings promoted per UTC day, across all topics, near-cutoff picks included
    near_cutoff_promotions: int = 3  # of those, the best candidates just below the cutoff (tests what it misses)
    minimum_screening_score: float = 0.0  # pool percentile, 0-1; 0 = rank only (calibrate from hand labels)
    # An absolute floor on the RAW score (the weighted mean of the raw signals, candidate_topic_scores.
    # unnormalized_score): a paper below it on every topic is not promoted, however it ranks in today's pool. 0 = off.
    # Calibrate it from the topic assessor's verdicts with `paperwatch screening-calibration`; it depends on the
    # embedding model and on how each topic is worded, so recalibrate after changing either.
    minimum_unnormalized_score: float = 0.0
    # A candidate without an abstract and without a text to read is never read: when the selection reaches it, it is
    # noted instead ("relevant by title, not read" in the report), at most this many per topic and UTC day, outside
    # the daily promotion limit. 0 = off: such candidates are skipped and stay in the pool.
    title_only_notes_per_topic: int = 5
    # The signals beyond text similarity (paperwatch.pipeline.screening). Each weight 0 leaves the signal out, and
    # with all four at 0 the weighted fusion gives exactly the score of the three text signals alone.
    lexical_relevance_weight: float = 0.25  # BM25 of title + abstract against the topic's text, within the pool
    feedback_similarity_weight: float = 0.25  # closeness to papers you marked relevant (`paperwatch feedback`)
    discovery_evidence_weight: float = 0.1  # found by several independent routes, or through the topic's seeds
    citation_prior_weight: float = 0.05  # cited more than papers of its age (papers older than a year)
    fusion: str = "learned"  # "weighted", "rrf", or "learned" (paperwatch.core.ranking_signals.FusionMode)
    # How the weighted and learned fusions put the signals on one scale: "standard" (clipped standard scores within the
    # pool; the fused value becomes its pool percentile) or "percentile" (each signal's pool percentile). rrf is
    # rank-based either way (paperwatch.pipeline.screening.signal_normalization).
    normalization: str = "standard"
    # A candidate at least this similar (cosine of the screening embeddings) to a paper read, promoted or chosen in
    # this run is a near-duplicate and is not promoted (1 = off). On two real pools, records of the same text sit at
    # 0.996 and above, distinct papers of one topic at most at 0.974.
    duplicate_similarity: float = 0.98
    # Maximal marginal relevance in promotion: 0 = off; higher values trade fused score for dissimilarity to the
    # papers already taken. Below 1. Off by default: in a large pool the fused scores are close together at the top
    # while one topic's good papers are all similar, so the trade reaches far down the ranking.
    diversity: float = 0.0
    new_release_share: float = 0.33  # of each topic's share, reserved for its best new releases (0 = off)
    new_release_minimum_score: float = 0.9  # a new release must reach this fused score (a pool percentile)
    # ... and rank within the best `new_release_rank_window` x the topic's daily share (0 = no rank limit)
    new_release_rank_window: float = 2.0
    # The learned fusion is used for a topic only with this many labels (assessed readings, feedback, scored seeds),
    # at least `learned_minimum_labels_per_class` relevant and as many not relevant, and when it ranks the labelled
    # papers at least as well as the default weights do in cross-validation. Otherwise the topic uses "weighted".
    learned_minimum_labels: int = 30
    learned_minimum_labels_per_class: int = 8
    # A topic assessment (0-100, like [report] minimum_reading_priority) at or above this is a "relevant" label.
    learned_relevant_assessment_score: int = 65


SCREENING_RANGES = {
    "minimum_screening_score": FRACTION,
    "minimum_unnormalized_score": FRACTION,
    "new_release_share": FRACTION,
    "new_release_minimum_score": FRACTION,
    "duplicate_similarity": AllowedRange(minimum=0.5, maximum=1),
    "new_release_rank_window": NOT_NEGATIVE,
    "question_similarity_weight": NOT_NEGATIVE,
    "seed_similarity_weight": NOT_NEGATIVE,
    "phrase_match_weight": NOT_NEGATIVE,
    "lexical_relevance_weight": NOT_NEGATIVE,
    "feedback_similarity_weight": NOT_NEGATIVE,
    "discovery_evidence_weight": NOT_NEGATIVE,
    "citation_prior_weight": NOT_NEGATIVE,
    "title_only_notes_per_topic": NOT_NEGATIVE,  # 0 = off
}


def validate_screening_settings(screening_settings: ScreeningSettings) -> None:
    if screening_settings.embedding_backend not in SUPPORTED_EMBEDDING_BACKENDS:
        raise ConfigurationError(
            f"screening.embedding_backend must be one of {SUPPORTED_EMBEDDING_BACKENDS}, "
            f"got '{screening_settings.embedding_backend}'"
        )
    if not screening_settings.embedding_model_dir.strip():
        raise ConfigurationError("screening.embedding_model_dir must name a directory")
    signal_weights = (
        screening_settings.question_similarity_weight,
        screening_settings.seed_similarity_weight,
        screening_settings.phrase_match_weight,
    )
    if any(weight < 0 for weight in signal_weights) or sum(signal_weights) <= 0:
        raise ConfigurationError("the screening signal weights must not be negative, and at least one must be positive")
    if screening_settings.embedding_threads < 0:
        raise ConfigurationError("screening.embedding_threads must be 0 (every core of this machine) or more")
    if screening_settings.embedding_batch_size <= 0 or screening_settings.closest_seed_count <= 0:
        raise ConfigurationError("screening.embedding_batch_size and closest_seed_count must be positive")
    if (
        screening_settings.daily_promotion_limit < 0
        or screening_settings.near_cutoff_promotions < 0
        or screening_settings.near_cutoff_promotions > screening_settings.daily_promotion_limit
    ):
        raise ConfigurationError(
            "screening.daily_promotion_limit must not be negative, and "
            "screening.near_cutoff_promotions must lie between 0 and the daily limit"
        )
    reject_out_of_range_settings("screening", screening_settings, SCREENING_RANGES)
    _validate_ranking_settings(screening_settings)


def _validate_ranking_settings(screening_settings: ScreeningSettings) -> None:
    additional_weights = (
        screening_settings.lexical_relevance_weight,
        screening_settings.feedback_similarity_weight,
        screening_settings.discovery_evidence_weight,
        screening_settings.citation_prior_weight,
    )
    if any(weight < 0 for weight in additional_weights):
        raise ConfigurationError("the screening signal weights must not be negative")
    if screening_settings.fusion not in FUSION_MODES:
        raise ConfigurationError(
            f"screening.fusion must be one of {', '.join(FUSION_MODES)}, got '{screening_settings.fusion}'"
        )
    if screening_settings.normalization not in SIGNAL_NORMALIZATIONS:
        raise ConfigurationError(
            f"screening.normalization must be one of {', '.join(SIGNAL_NORMALIZATIONS)}, "
            f"got '{screening_settings.normalization}'"
        )
    if not 0.0 <= screening_settings.diversity < 1.0:
        raise ConfigurationError("screening.diversity must be at least 0 and below 1 (0 = off)")
    if (
        screening_settings.learned_minimum_labels_per_class < 1
        or screening_settings.learned_minimum_labels < 2 * screening_settings.learned_minimum_labels_per_class
    ):
        raise ConfigurationError(
            "screening.learned_minimum_labels_per_class must be at least 1, and learned_minimum_labels at least "
            "twice that"
        )
    if not 0 <= screening_settings.learned_relevant_assessment_score <= 100:
        raise ConfigurationError("screening.learned_relevant_assessment_score must lie between 0 and 100")
