"""Rank the candidates of every topic: all signals, each normalized within the topic's pool, then fused.

A topic's POOL is its unpromoted candidates whose stored text signals are current (candidate_screening.py). For each
topic, `rank_candidates`:
  1. takes the stored text signals and feedback similarity of every pool paper;
  2. computes the pool-dependent signals: lexical relevance (BM25 within the pool), discovery evidence (from the
     catalog's routes, and how many of the topic's best candidates cite the paper) and citation prior (against pool
     papers of similar age). Such a signal that has the same value for every pool paper carries no information and
     is treated as unavailable for the topic (so a route kind or a provider count that does not exist yet changes no
     ranking);
  3. puts each signal on a common scale within the pool (signal_normalization.py: percentiles or standard scores;
     a text signal of a paper without an abstract among the pool papers without one, when there are enough);
  4. fuses them (signal_fusion.py) with the configured fusion. For "learned", it assembles the topic's labels,
     reuses the stored fit while the labels are unchanged (else fits anew: learned_fusion.py), and uses the fitted
     weights only if the fit passed the evidence gate; otherwise the topic uses the weighted fusion and keeps the
     reason.
The result holds, per topic and paper, the raw and normalized signals, the fused score and the fusion that produced
it: enough to store and to explain every score. Nothing here writes; promotion stores the result
(review_promotion.py). The same database and moment always give the same ranking.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime

from paperwatch.config import ScreeningSettings
from paperwatch.core.ranking_signals import FusionMode, RankingSignal, SignalNormalization
from paperwatch.core.text_normalization import build_screening_document_text
from paperwatch.pipeline.screening.candidate_screening import CandidateScreeningOutcome, ScreeningCandidate
from paperwatch.pipeline.screening.citation_prior import CitationEvidence, compute_citation_priors
from paperwatch.pipeline.screening.discovery_evidence import (
    DISCOVERY_EVIDENCE_VERSION,
    DiscoverySighting,
    TopicDiscoveryLinks,
    compute_discovery_evidence,
)
from paperwatch.pipeline.screening.learned_fusion import (
    LEARNED_FUSION_VERSION,
    LabelledPaper,
    LabelSource,
    LearnedFusionDecision,
    decide_learned_fusion,
)
from paperwatch.pipeline.screening.lexical_relevance import (
    build_topic_query_terms,
    compute_lexical_relevance,
    count_document_words,
)
from paperwatch.pipeline.screening.screening_score import (
    ScreeningSignals,
    SignalWeights,
    combine_screening_signals,
    compute_unnormalized_score,
)
from paperwatch.pipeline.screening.signal_fusion import reciprocal_rank_fusion, weighted_fusion
from paperwatch.pipeline.screening.signal_normalization import (
    MINIMUM_TEXT_CLASS_SIZE,
    midrank_percentiles,
    normalize_topic_signals_within_pool,
    percentile_against,
    standardize_topic_signals_within_pool,
    title_only_class_has_own_reference,
)
from paperwatch.pipeline.screening.topic_screening_profiles import TopicScreeningProfile
from paperwatch.storage.abstract_triage_store import load_current_ratings
from paperwatch.storage.core_references import TopicCoreReferenceCounts, load_core_reference_counts
from paperwatch.storage.paper_feedback import FeedbackVerdict, load_effective_feedback
from paperwatch.storage.ranking_store import (
    StoredFusionFit,
    load_discovery_sightings,
    load_fusion_fit,
    load_highest_citation_counts,
    load_latest_assessment_scores,
    load_preferred_editions,
)
from paperwatch.storage.screening_scores import load_stored_topic_scores

MAXIMUM_WEAK_NEGATIVES = 100  # per topic; also at most one per real label

TRIAGE_RELEVANT_RATING = 3  # an abstract rating from which the paper is a relevant label of the learned fusion
TRIAGE_NO_LABEL_RATING = 2  # "background": neither relevant nor not relevant


@dataclass(frozen=True)
class RankedPair:
    """One (paper, topic) pair as ranked: raw and pool-normalized signals, the fused and the raw text score."""

    paper_id: str
    raw_signals: ScreeningSignals
    normalized_signals: ScreeningSignals
    fused_score: float | None
    unnormalized_score: float | None
    # normalization "standard" only: the standardized signals and their weighted mean (in pool standard deviations),
    # whose pool percentile is the fused score
    standardized_signals: ScreeningSignals | None = None
    standard_fused_value: float | None = None
    title_only: bool = False  # the paper has no abstract: its text signals were scaled within its text class
    # The raw text score on the scale of papers with an abstract, for the absolute floor
    # (`minimum_unnormalized_score`, calibrated on read papers, which all have text): see floor_comparable_scores.
    floor_comparable_score: float | None = None


@dataclass(frozen=True)
class TopicRanking:
    """One topic's ranked pool. `fusion` produced every fused score; `fusion_note` says why (e.g. why "learned" fell
    back to "weighted"). `weights` are the weights the fused scores used (None for rrf)."""

    topic_id: str
    fusion: FusionMode
    fusion_note: str
    weights: SignalWeights | None
    pairs: dict[str, RankedPair]
    learned_decision: LearnedFusionDecision | None = None
    labels_sha256: str | None = None
    fit_is_new: bool = False  # the learned decision was computed now (store it), not read from the stored fit
    normalization: SignalNormalization = SignalNormalization.PERCENTILE
    title_only_class_size: int = 0  # pool papers without an abstract

    @property
    def title_only_class_has_own_reference(self) -> bool:
        return title_only_class_has_own_reference(self.title_only_class_size)

    @property
    def pool_size(self) -> int:
        return len(self.pairs)

    def fused_scores(self) -> dict[str, float]:
        return {paper_id: pair.fused_score for paper_id, pair in self.pairs.items() if pair.fused_score is not None}

    def rank_of(self, paper_id: str) -> int | None:
        """1-based position by fused score (ties by paper id), or None when the paper has no fused score."""
        fused = self.fused_scores()
        if paper_id not in fused:
            return None
        own_key = (-fused[paper_id], paper_id)
        return 1 + sum((-score, other_id) < own_key for other_id, score in fused.items())

    def explain(self, paper_id: str) -> dict[str, object]:
        """Why the paper ranks where it does for this topic, as plain JSON-ready values."""
        pair = self.pairs[paper_id]
        return {
            "topic_id": self.topic_id,
            "fusion": self.fusion.value,
            "fusion_note": self.fusion_note,
            "normalization": self.normalization.value,
            "fused_score": pair.fused_score,
            "standard_fused_value": pair.standard_fused_value,
            "rank_in_topic": self.rank_of(paper_id),
            "pool_size": self.pool_size,
            "unnormalized_score": pair.unnormalized_score,
            "signals": {
                signal.value: {
                    "raw": pair.raw_signals.value_of(signal),
                    "percentile": pair.normalized_signals.value_of(signal),
                    "standard_score": None
                    if pair.standardized_signals is None
                    else pair.standardized_signals.value_of(signal),
                    "weight": None if self.weights is None else self.weights.weight_of(signal),
                }
                for signal in RankingSignal
            },
            "closest_seed_ids": list(pair.raw_signals.closest_seed_ids),
            "matched_phrases": list(pair.raw_signals.matched_phrases),
            "title_only": pair.title_only,
            "title_only_class_size": self.title_only_class_size,
            "compared_within_title_only_class": pair.title_only and self.title_only_class_has_own_reference,
            "floor_comparable_score": pair.floor_comparable_score,
        }


@dataclass(frozen=True)
class CandidateRanking:
    topics: dict[str, TopicRanking] = field(default_factory=dict)

    def fused_scores_by_paper(self) -> dict[str, dict[str, float]]:
        """{paper id: {topic id: fused score}} over every topic's pool."""
        scores: dict[str, dict[str, float]] = {}
        for topic_id, topic_ranking in self.topics.items():
            for paper_id, fused_score in topic_ranking.fused_scores().items():
                scores.setdefault(paper_id, {})[topic_id] = fused_score
        return scores

    def floor_comparable_scores_by_paper(self) -> dict[str, dict[str, float]]:
        """{paper id: {topic id: raw text score on the with-abstract scale}}: what the absolute floor compares."""
        scores: dict[str, dict[str, float]] = {}
        for topic_id, topic_ranking in self.topics.items():
            for paper_id, pair in topic_ranking.pairs.items():
                if pair.floor_comparable_score is not None:
                    scores.setdefault(paper_id, {})[topic_id] = pair.floor_comparable_score
        return scores

    def title_only_paper_ids(self) -> frozenset[str]:
        """The pool papers, of any topic, that have no abstract."""
        return frozenset(
            paper_id
            for topic_ranking in self.topics.values()
            for paper_id, pair in topic_ranking.pairs.items()
            if pair.title_only
        )


@dataclass
class _PaperFacts:
    """What the pool-dependent signals need of every paper in some pool or label set."""

    word_counts: dict[str, Counter[str]] = field(default_factory=dict)
    title_only: set[str] = field(default_factory=set)  # papers whose text is their title alone (no abstract)
    sightings: dict[str, list[DiscoverySighting]] = field(default_factory=dict)
    citation_evidence: dict[str, CitationEvidence] = field(default_factory=dict)


@dataclass(frozen=True)
class TopicRankingInput:
    """Everything one topic's fusion needs, read from the database and computed from it once: the pool's raw signals
    (the pool-dependent ones included), the percentiles of the pool and of labelled papers outside it, the labels
    of the learned fusion, and its stored fit. Independent of the weights and of the fusion mode."""

    topic_id: str
    raw_pool: dict[str, ScreeningSignals]
    normalized: dict[str, ScreeningSignals]  # percentiles (signal_normalization.py)
    standardized: dict[str, ScreeningSignals] = field(default_factory=dict)  # clipped standard scores
    title_only_paper_ids: frozenset[str] = frozenset()  # pool and outside papers without an abstract
    labels: dict[str, tuple[bool, LabelSource]] = field(default_factory=dict)
    stored_fit: StoredFusionFit | None = None


@dataclass(frozen=True)
class RankingInputs:
    """The gathered inputs of every topic with a pool, and the papers that were kept out of the pools."""

    topics: dict[str, TopicRankingInput]
    excluded_paper_ids: frozenset[str] = frozenset()


def rank_candidates(
    connection: sqlite3.Connection,
    screening_settings: ScreeningSettings,
    topic_profiles: tuple[TopicScreeningProfile, ...],
    screening_outcome: CandidateScreeningOutcome,
    *,
    active_topic_ids: tuple[str, ...],
    moment: datetime,
    excluded_paper_ids: frozenset[str] | set[str] = frozenset(),
    fusion_mode: FusionMode | None = None,
    reuse_stored_fits: bool = True,
    unpromotable_paper_ids: frozenset[str] = frozenset(),
    with_triage_labels: bool = False,
) -> CandidateRanking:
    """Rank every active topic's pool (module docstring). `excluded_paper_ids` leave the pool (papers promoted or
    queued meanwhile); `fusion_mode` overrides `[screening] fusion` (a benchmark compares the modes); with
    `reuse_stored_fits` False the learned fusion always fits anew. Reads the database; never writes.
    The same as gather_ranking_inputs followed by fuse_ranking_inputs."""
    chosen_fusion = fusion_mode or FusionMode(screening_settings.fusion)
    inputs = gather_ranking_inputs(
        connection,
        screening_settings,
        topic_profiles,
        screening_outcome,
        active_topic_ids=active_topic_ids,
        moment=moment,
        excluded_paper_ids=excluded_paper_ids,
        with_labels=chosen_fusion == FusionMode.LEARNED,
        with_stored_fits=reuse_stored_fits,
        unpromotable_paper_ids=unpromotable_paper_ids,
        with_triage_labels=with_triage_labels,
    )
    return fuse_ranking_inputs(inputs, screening_settings, fusion_mode=chosen_fusion)


def gather_ranking_inputs(
    connection: sqlite3.Connection,
    screening_settings: ScreeningSettings,
    topic_profiles: tuple[TopicScreeningProfile, ...],
    screening_outcome: CandidateScreeningOutcome,
    *,
    active_topic_ids: tuple[str, ...],
    moment: datetime,
    excluded_paper_ids: frozenset[str] | set[str] = frozenset(),
    with_labels: bool,
    with_stored_fits: bool = True,
    unpromotable_paper_ids: frozenset[str] = frozenset(),
    with_triage_labels: bool = False,
) -> RankingInputs:
    """Steps 1-3 of the module docstring for every active topic with a pool: reads the database, never writes.
    `with_labels` gathers the learned fusion's labels (needed only for "learned"); `with_stored_fits` reads the
    stored fits so an unchanged label set is not fitted again. `unpromotable_paper_ids`
    (storage/promotion_exclusions.py) are neither in a pool nor a label. `with_triage_labels` (abstract triage on)
    adds the current abstract ratings as the weakest labels."""
    excluded_paper_ids = frozenset(excluded_paper_ids) | unpromotable_paper_ids
    profiles = [profile for profile in topic_profiles if profile.topic_id in active_topic_ids]
    pool_by_topic: dict[str, dict[str, ScreeningSignals]] = {profile.topic_id: {} for profile in profiles}
    for paper_id in sorted(screening_outcome.current_signals_by_paper):
        if paper_id in excluded_paper_ids:
            continue
        for topic_id, signals in screening_outcome.current_signals_by_paper[paper_id].items():
            if topic_id in pool_by_topic:
                pool_by_topic[topic_id][paper_id] = signals

    labels_by_topic: dict[str, dict[str, tuple[bool, LabelSource]]] = {}
    stored_label_signals: dict[tuple[str, str], ScreeningSignals] = {}
    if with_labels:
        labels_by_topic = {
            topic_id: {paper_id: label for paper_id, label in labels.items() if paper_id not in unpromotable_paper_ids}
            for topic_id, labels in _gather_labels(
                connection, screening_settings, profiles, with_triage_labels=with_triage_labels
            ).items()
        }
        labelled_pairs = {(paper_id, topic_id) for topic_id, labels in labels_by_topic.items() for paper_id in labels}
        for stored in load_stored_topic_scores(connection):
            if (stored.paper_id, stored.topic_id) in labelled_pairs:
                stored_label_signals[(stored.paper_id, stored.topic_id)] = ScreeningSignals(
                    stored.question_similarity,
                    stored.seed_similarity,
                    stored.phrase_match_fraction,
                    feedback_similarity=stored.feedback_similarity,
                )
    paper_ids_needed = {paper_id for pool in pool_by_topic.values() for paper_id in pool} | {
        paper_id for paper_id, _topic_id in stored_label_signals
    }
    facts = _load_paper_facts(connection, screening_outcome, paper_ids_needed)
    core_reference_counts = load_core_reference_counts(connection, [profile.topic_id for profile in profiles])

    topics: dict[str, TopicRankingInput] = {}
    for profile in profiles:
        pool = pool_by_topic[profile.topic_id]
        if not pool:
            continue
        outside = {
            paper_id: signals
            for (paper_id, topic_id), signals in stored_label_signals.items()
            if topic_id == profile.topic_id and paper_id not in pool
        }
        raw_pool, raw_outside = _with_pool_dependent_signals(
            profile, pool, outside, facts, moment, core_reference_counts.get(profile.topic_id)
        )
        title_only = frozenset(paper_id for paper_id in (*raw_pool, *raw_outside) if paper_id in facts.title_only)
        topics[profile.topic_id] = TopicRankingInput(
            topic_id=profile.topic_id,
            raw_pool=raw_pool,
            normalized=normalize_topic_signals_within_pool(raw_pool, raw_outside, title_only),
            standardized=standardize_topic_signals_within_pool(raw_pool, raw_outside, title_only),
            title_only_paper_ids=title_only,
            labels=labels_by_topic.get(profile.topic_id, {}),
            stored_fit=load_fusion_fit(connection, profile.topic_id) if with_labels and with_stored_fits else None,
        )
    return RankingInputs(topics, frozenset(excluded_paper_ids))


def fuse_ranking_inputs(
    inputs: RankingInputs, screening_settings: ScreeningSettings, *, fusion_mode: FusionMode | None = None
) -> CandidateRanking:
    """Step 4 of the module docstring: fuse every topic's gathered inputs. Pure: no database, so it can run
    outside a transaction and as often as a benchmark needs (its weights and fusion come from `screening_settings`,
    or `fusion_mode`). "learned" without gathered labels falls back to "weighted" with the reason."""
    chosen_fusion = fusion_mode or FusionMode(screening_settings.fusion)
    normalization = SignalNormalization(screening_settings.normalization)
    default_weights = SignalWeights.from_settings(screening_settings)
    ranking = CandidateRanking()
    for topic_id, topic_input in inputs.topics.items():
        features = _fusion_features(topic_input, normalization)
        default_fused = _weighted_fused_scores(features, topic_input.raw_pool, default_weights, normalization)
        ranking.topics[topic_id] = _fuse_topic(
            screening_settings, topic_input, chosen_fusion, default_weights, default_fused, normalization
        )
    return ranking


def _fusion_features(topic_input: TopicRankingInput, normalization: SignalNormalization) -> dict[str, ScreeningSignals]:
    """The signal values the weighted and learned fusions combine: percentiles, or standard scores."""
    return topic_input.standardized if normalization == SignalNormalization.STANDARD else topic_input.normalized


@dataclass(frozen=True)
class _FusedScores:
    """A weighted fusion's result: the fused score per pool paper (a percentile under "standard") and, under
    "standard", the weighted mean of standard scores it was taken from."""

    scores: dict[str, float]
    standard_values: dict[str, float] = field(default_factory=dict)


def _weighted_fused_scores(
    features: dict[str, ScreeningSignals],
    raw_pool: dict[str, ScreeningSignals],
    weights: SignalWeights,
    normalization: SignalNormalization,
) -> _FusedScores:
    if normalization != SignalNormalization.STANDARD:
        return _FusedScores(weighted_fusion({paper_id: features[paper_id] for paper_id in raw_pool}, weights))
    # A paper with no weighted raw signal has no fused score (as under percentiles: it ranks after every scored
    # paper). A paper with one, in a pool where no signal varies (a pool of one paper, or all equal), stands at the
    # pool's mean: every such paper ties instead of losing its fused score.
    fused = {
        paper_id: combine_screening_signals(features[paper_id], weights) or 0.0
        for paper_id in raw_pool
        if combine_screening_signals(raw_pool[paper_id], weights) is not None
    }
    if not fused:
        return _FusedScores(fused)
    paper_ids = list(fused)
    percentiles = midrank_percentiles([fused[paper_id] for paper_id in paper_ids])
    return _FusedScores(dict(zip(paper_ids, percentiles, strict=True)), fused)


def _gather_labels(
    connection: sqlite3.Connection,
    screening_settings: ScreeningSettings,
    profiles: list[TopicScreeningProfile],
    *,
    with_triage_labels: bool = False,
) -> dict[str, dict[str, tuple[bool, LabelSource]]]:
    """Per topic {paper id: (relevant, source)}: current abstract ratings (with `with_triage_labels`: 3-4 relevant,
    0-1 not, 2 none), then assessments of the current definition, then scored seeds, then the user's verdicts, each
    overriding the one before. Only the topic's own id counts, so a replaced or archived topic lends no label to
    another."""
    ratings = (
        load_current_ratings(connection, {profile.topic_id: profile.relevance_sha256 for profile in profiles})
        if with_triage_labels
        else {}
    )
    feedback_by_topic: dict[str, list[tuple[str, FeedbackVerdict]]] = {}
    for feedback in load_effective_feedback(connection, tuple(profile.topic_id for profile in profiles)):
        feedback_by_topic.setdefault(feedback.topic_id, []).append((feedback.paper_id, feedback.verdict))
    labels_by_topic: dict[str, dict[str, tuple[bool, LabelSource]]] = {}
    for profile in profiles:
        labels: dict[str, tuple[bool, LabelSource]] = {
            paper_id: (by_topic[profile.topic_id] >= TRIAGE_RELEVANT_RATING, LabelSource.TRIAGE)
            for paper_id, by_topic in sorted(ratings.items())
            if profile.topic_id in by_topic and by_topic[profile.topic_id] != TRIAGE_NO_LABEL_RATING
        }
        labels.update(
            {
                paper_id: (topic_score >= screening_settings.learned_relevant_assessment_score, LabelSource.ASSESSMENT)
                for paper_id, topic_score in load_latest_assessment_scores(
                    connection, profile.topic_id, profile.relevance_sha256
                ).items()
            }
        )
        for seed_paper_id in sorted(profile.seed_paper_ids):
            labels[seed_paper_id] = (True, LabelSource.SEED)
        for paper_id, verdict in feedback_by_topic.get(profile.topic_id, []):
            labels[paper_id] = (verdict != FeedbackVerdict.NOT_RELEVANT, LabelSource.FEEDBACK)
        labels_by_topic[profile.topic_id] = labels
    return labels_by_topic


def _load_paper_facts(
    connection: sqlite3.Connection, screening_outcome: CandidateScreeningOutcome, paper_ids: set[str]
) -> _PaperFacts:
    known_papers: dict[str, ScreeningCandidate] = {**screening_outcome.reviewed_papers, **screening_outcome.candidates}
    facts = _PaperFacts()
    texts_and_dates: dict[str, tuple[str, str | None]] = {
        paper_id: (known_papers[paper_id].document_text, known_papers[paper_id].first_published_date)
        for paper_id in paper_ids
        if paper_id in known_papers
    }
    facts.title_only.update(paper_id for paper_id in texts_and_dates if known_papers[paper_id].title_only)
    for record in load_preferred_editions(connection, paper_ids - set(texts_and_dates)):
        texts_and_dates[record.paper_id] = (
            build_screening_document_text(record.title, record.abstract),
            record.first_published_date,
        )
        if not (record.abstract and record.abstract.strip()):
            facts.title_only.add(record.paper_id)
    citation_counts = load_highest_citation_counts(connection, paper_ids)
    for paper_id, (document_text, first_published_date) in texts_and_dates.items():
        facts.word_counts[paper_id] = count_document_words(document_text)
        facts.citation_evidence[paper_id] = CitationEvidence(first_published_date, citation_counts.get(paper_id))
    for paper_id, sightings in load_discovery_sightings(connection, paper_ids).items():
        facts.sightings[paper_id] = [DiscoverySighting(route, rank) for route, rank in sightings]
    return facts


def _informative(values: dict[str, float | None], pool_paper_ids: list[str]) -> dict[str, float | None]:
    """The values, or all None when every pool paper has the same value (or none): no information to rank by."""
    pool_values = {values.get(paper_id) for paper_id in pool_paper_ids} - {None}
    if len(pool_values) <= 1:
        return dict.fromkeys(values)
    return values


def _with_pool_dependent_signals(
    profile: TopicScreeningProfile,
    pool: dict[str, ScreeningSignals],
    outside: dict[str, ScreeningSignals],
    facts: _PaperFacts,
    moment: datetime,
    core_reference_counts: TopicCoreReferenceCounts | None = None,
) -> tuple[dict[str, ScreeningSignals], dict[str, ScreeningSignals]]:
    pool_ids = list(pool)
    outside_ids = [paper_id for paper_id in outside if paper_id in facts.word_counts]
    lexical = _informative(
        compute_lexical_relevance(
            build_topic_query_terms(profile.lexical_query_texts),
            {paper_id: facts.word_counts.get(paper_id, Counter()) for paper_id in pool_ids},
            {paper_id: facts.word_counts[paper_id] for paper_id in outside_ids},
        ),
        pool_ids,
    )
    citing_best_candidates = core_reference_counts.citing_parents_by_paper if core_reference_counts else {}
    links = TopicDiscoveryLinks(
        profile.topic_id,
        profile.seed_paper_ids,
        frozenset(profile.approved_query_ids),
        core_reference_counts.parent_count if core_reference_counts else 0,
    )
    evidence = _informative(
        {
            paper_id: compute_discovery_evidence(
                facts.sightings.get(paper_id, []), links, citing_best_candidates.get(paper_id, 0)
            )
            for paper_id in pool_ids + outside_ids
        },
        pool_ids,
    )
    no_citation_evidence = CitationEvidence(None, None)
    citations = _informative(
        compute_citation_priors(
            {paper_id: facts.citation_evidence.get(paper_id, no_citation_evidence) for paper_id in pool_ids},
            moment.date(),
            {paper_id: facts.citation_evidence.get(paper_id, no_citation_evidence) for paper_id in outside_ids},
        ),
        pool_ids,
    )

    def with_signals(paper_id: str, signals: ScreeningSignals) -> ScreeningSignals:
        return replace(
            signals,
            lexical_relevance=lexical.get(paper_id),
            discovery_evidence=evidence.get(paper_id),
            citation_prior=citations.get(paper_id),
        )

    return (
        {paper_id: with_signals(paper_id, signals) for paper_id, signals in pool.items()},
        {paper_id: with_signals(paper_id, outside[paper_id]) for paper_id in outside_ids},
    )


def _fuse_topic(
    screening_settings: ScreeningSettings,
    topic_input: TopicRankingInput,
    chosen_fusion: FusionMode,
    default_weights: SignalWeights,
    default_fused_scores: _FusedScores,
    normalization: SignalNormalization = SignalNormalization.PERCENTILE,
) -> TopicRanking:
    topic_id = topic_input.topic_id
    raw_pool = topic_input.raw_pool
    normalized = topic_input.normalized
    features = _fusion_features(topic_input, normalization)
    labels = topic_input.labels
    default_fused = default_fused_scores.scores
    standard = normalization == SignalNormalization.STANDARD
    title_only = topic_input.title_only_paper_ids
    title_only_class_size = sum(paper_id in title_only for paper_id in raw_pool)
    unnormalized = {
        paper_id: compute_unnormalized_score(raw_signals, default_weights) for paper_id, raw_signals in raw_pool.items()
    }
    floor_comparable = floor_comparable_scores(unnormalized, title_only)

    def pairs_with(
        fused_scores: dict[str, float], standard_values: dict[str, float] | None = None
    ) -> dict[str, RankedPair]:
        return {
            paper_id: RankedPair(
                paper_id,
                raw_signals,
                normalized[paper_id],
                fused_scores.get(paper_id),
                unnormalized[paper_id],
                features[paper_id] if standard and standard_values is not None else None,
                (standard_values or {}).get(paper_id),
                paper_id in title_only,
                floor_comparable[paper_id],
            )
            for paper_id, raw_signals in raw_pool.items()
        }

    if chosen_fusion == FusionMode.WEIGHTED:
        return TopicRanking(
            topic_id,
            FusionMode.WEIGHTED,
            "",
            default_weights,
            pairs_with(default_fused, default_fused_scores.standard_values),
            normalization=normalization,
            title_only_class_size=title_only_class_size,
        )
    if chosen_fusion == FusionMode.RRF:
        return TopicRanking(
            topic_id,
            FusionMode.RRF,
            "",
            None,
            # Ranks of the percentiles: the pool ranks of the raw values, except that a text signal of a paper
            # without an abstract is ranked within its text class (signal_normalization.py).
            pairs_with(
                reciprocal_rank_fusion({paper_id: normalized[paper_id] for paper_id in raw_pool}, default_weights)
            ),
            title_only_class_size=title_only_class_size,
        )

    fitted_signals = {signal: weight for signal, weight in default_weights.as_mapping().items() if weight > 0}
    labels_sha256 = _labels_sha256(screening_settings, fitted_signals, labels, normalization)
    stored_fit = topic_input.stored_fit
    if stored_fit is not None and stored_fit.labels_sha256 == labels_sha256:
        decision = _decision_from_stored_fit(stored_fit)
        fit_is_new = False
    else:
        decision = decide_learned_fusion(
            _labelled_examples(topic_id, labels, features, raw_pool, default_fused, fitted_signals),
            fitted_signals,
            minimum_labels=screening_settings.learned_minimum_labels,
            minimum_labels_per_class=screening_settings.learned_minimum_labels_per_class,
        )
        fit_is_new = True
    if decision.fusion != FusionMode.LEARNED:
        return TopicRanking(
            topic_id,
            FusionMode.WEIGHTED,
            f"learned fusion not used: {decision.reason}",
            default_weights,
            pairs_with(default_fused, default_fused_scores.standard_values),
            decision,
            labels_sha256,
            fit_is_new,
            normalization,
            title_only_class_size,
        )
    learned_weights = SignalWeights.from_mapping(decision.weights)
    learned_fused = _weighted_fused_scores(features, raw_pool, learned_weights, normalization)
    # A paper none of whose available signals has a learned weight above 0 keeps its default score.
    fused = {paper_id: learned_fused.scores.get(paper_id, score) for paper_id, score in default_fused.items()}
    return TopicRanking(
        topic_id,
        FusionMode.LEARNED,
        decision.reason,
        learned_weights,
        pairs_with(fused, learned_fused.standard_values),
        decision,
        labels_sha256,
        fit_is_new,
        normalization,
        title_only_class_size,
    )


def floor_comparable_scores(
    unnormalized_scores: dict[str, float | None], title_only_paper_ids: frozenset[str]
) -> dict[str, float | None]:
    """Each pool paper's raw text score as the absolute floor (`minimum_unnormalized_score`) should see it.

    The floor is calibrated on read papers, which all have text, and a title alone scores lower, so the floor would
    otherwise remove nearly every paper without an abstract. The rule: a paper with an abstract keeps its raw score;
    a paper without one gets the raw score that stands at the same mid-rank percentile among the papers WITH an
    abstract as its own raw score stands among the papers without one (quantile matching, linear between ranks).
    So the floor removes the same share of each class. When either class has fewer than MINIMUM_TEXT_CLASS_SIZE
    scored papers, every paper keeps its raw score (the floor applies unchanged, as for one class)."""
    title_only_scores = sorted(
        score
        for paper_id, score in unnormalized_scores.items()
        if score is not None and paper_id in title_only_paper_ids
    )
    with_abstract_scores = sorted(
        score
        for paper_id, score in unnormalized_scores.items()
        if score is not None and paper_id not in title_only_paper_ids
    )
    if min(len(title_only_scores), len(with_abstract_scores)) < MINIMUM_TEXT_CLASS_SIZE:
        return dict(unnormalized_scores)

    def on_with_abstract_scale(score: float) -> float:
        position = percentile_against(title_only_scores, score) * (len(with_abstract_scores) - 1)
        lower_index = min(int(position), len(with_abstract_scores) - 1)
        upper_index = min(lower_index + 1, len(with_abstract_scores) - 1)
        fraction = position - lower_index
        return with_abstract_scores[lower_index] * (1 - fraction) + with_abstract_scores[upper_index] * fraction

    return {
        paper_id: score if score is None or paper_id not in title_only_paper_ids else on_with_abstract_scale(score)
        for paper_id, score in unnormalized_scores.items()
    }


def _labels_sha256(
    screening_settings: ScreeningSettings,
    fitted_signals: dict[RankingSignal, float],
    labels: dict[str, tuple[bool, LabelSource]],
    normalization: SignalNormalization = SignalNormalization.PERCENTILE,
) -> str:
    """What a fit depends on besides the pool: the labels, the default weights, the gate settings and (when not the
    original percentiles) the normalization."""
    fingerprint: dict[str, object] = {
        "version": LEARNED_FUSION_VERSION,
        "default_weights": {signal.value: weight for signal, weight in fitted_signals.items()},
        "minimum_labels": screening_settings.learned_minimum_labels,
        "minimum_labels_per_class": screening_settings.learned_minimum_labels_per_class,
        "relevant_assessment_score": screening_settings.learned_relevant_assessment_score,
        "labels": sorted([paper_id, relevant, source.value] for paper_id, (relevant, source) in labels.items()),
    }
    if normalization != SignalNormalization.PERCENTILE:
        fingerprint["normalization"] = normalization.value
    # The features of papers without an abstract are scaled within their text class (signal_normalization.py).
    fingerprint["minimum_text_class_size"] = MINIMUM_TEXT_CLASS_SIZE
    # The discovery-evidence feature's definition (discovery_evidence.py).
    fingerprint["discovery_evidence"] = DISCOVERY_EVIDENCE_VERSION
    return hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode("utf-8")).hexdigest()


def _labelled_examples(
    topic_id: str,
    labels: dict[str, tuple[bool, LabelSource]],
    normalized: dict[str, ScreeningSignals],
    raw_pool: dict[str, ScreeningSignals],
    default_fused: dict[str, float],
    fitted_signals: dict[RankingSignal, float],
) -> list[LabelledPaper]:
    """The labelled papers that have signals, then the weak negatives: pool papers below the pool's median default
    score that carry no label, in the order of a hash of topic and paper id (a fixed, unbiased sample)."""

    def features(paper_id: str) -> tuple[float | None, ...]:
        return tuple(normalized[paper_id].value_of(signal) for signal in fitted_signals)

    examples = [
        LabelledPaper(paper_id, relevant, source, features(paper_id))
        for paper_id, (relevant, source) in sorted(labels.items())
        if paper_id in normalized
    ]
    if not default_fused:
        return examples
    ordered_scores = sorted(default_fused.values())
    median_score = ordered_scores[len(ordered_scores) // 2]
    low_scoring = sorted(
        (
            paper_id
            for paper_id in raw_pool
            if paper_id not in labels and default_fused.get(paper_id, 1.0) < median_score
        ),
        key=lambda paper_id: hashlib.sha256(f"{topic_id}:{paper_id}".encode()).hexdigest(),
    )
    weak_negative_count = min(MAXIMUM_WEAK_NEGATIVES, len(examples))
    examples.extend(
        LabelledPaper(paper_id, False, LabelSource.WEAK_NEGATIVE, features(paper_id))
        for paper_id in low_scoring[:weak_negative_count]
    )
    return examples


def _decision_from_stored_fit(stored_fit: StoredFusionFit) -> LearnedFusionDecision:
    return LearnedFusionDecision(
        fusion=FusionMode(stored_fit.decision),
        reason=stored_fit.decision_reason,
        weights={RankingSignal(name): weight for name, weight in stored_fit.weights.items()},
        relevant_labels=stored_fit.relevant_labels,
        not_relevant_labels=stored_fit.not_relevant_labels,
        weak_negatives=stored_fit.weak_negatives,
        learned_quality=stored_fit.learned_quality,
        default_quality=stored_fit.default_quality,
    )
