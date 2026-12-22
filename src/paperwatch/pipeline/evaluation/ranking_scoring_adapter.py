"""The one place where the ranking benchmark touches the production ranking path.

The benchmark ranks candidates with the functions `collect` uses (paperwatch.pipeline.screening), never with a copy:

    score_topic_pools         screen_candidates (the text signals, as `collect` scores them), then
                              gather_ranking_inputs (the pool-dependent signals, the percentiles and the labels of the
                              learned fusion, as promotion gathers them), plus the cached embeddings diversity uses
    order_pool                fuse_ranking_inputs (the fusion promotion uses) under one configuration's settings, then
                              the diversity step of promotion (maximal marginal relevance) over the top of the order
    pool_from_signals         a pool from given raw signals (stored scores, or a test's invented ones)
    profile_without_seeds     a topic profile built from only part of the topic's seeds

A change to how screening computes, normalizes or fuses its signals is fixed here and nowhere else. Nothing in this
module chooses which signals or fusion modes exist; ranking_configurations reads them from the ranker's own lists.
"""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime

import numpy as np

from paperwatch.config import ScreeningSettings
from paperwatch.core.text_normalization import build_screening_document_text
from paperwatch.core.topic_records import ActiveTopic
from paperwatch.models.text_embedders import TextEmbedder, configured_embedder_identity
from paperwatch.pipeline.screening.candidate_ranking import (
    RankingInputs,
    TopicRankingInput,
    fuse_ranking_inputs,
    gather_ranking_inputs,
)
from paperwatch.pipeline.screening.candidate_screening import CandidateScreeningOutcome, screen_candidates
from paperwatch.pipeline.screening.promotion_diversity import RedundancyTracker, selection_value
from paperwatch.pipeline.screening.screening_score import ScreeningSignals
from paperwatch.pipeline.screening.signal_normalization import (
    normalize_topic_signals_within_pool,
    standardize_topic_signals_within_pool,
)
from paperwatch.pipeline.screening.topic_screening_profiles import (
    TopicScreeningProfile,
    build_topic_screening_profiles,
)
from paperwatch.storage.embedding_cache import hash_model_input_text, load_cached_vectors
from paperwatch.storage.ranking_store import load_preferred_editions
from paperwatch.storage.screening_scores import load_stored_topic_scores
from paperwatch.topics.research_profile import build_research_profiles

_POOL_TOPIC_ID = "pool"  # the topic id of a pool built from given signals; fusion only needs a name for it


@dataclass(frozen=True)
class RankablePool:
    """One topic's pool, ready to be ranked under any configuration: the gathered ranking inputs (which do not depend
    on the weights or the fusion) and the cached embedding of every paper that has one (for diversity)."""

    topic_id: str
    inputs: RankingInputs
    vectors: Mapping[str, np.ndarray] = field(default_factory=dict)

    @property
    def paper_ids(self) -> tuple[str, ...]:
        return tuple(self.inputs.topics[self.topic_id].raw_pool) if self.topic_id in self.inputs.topics else ()


def topic_profiles_for(
    connection: sqlite3.Connection, topics: tuple[ActiveTopic, ...], screening_settings: ScreeningSettings
) -> tuple[TopicScreeningProfile, ...]:
    """The screening profiles of `topics`, as `collect` builds them."""
    return build_topic_screening_profiles(
        connection, topics, screening_settings, configured_embedder_identity(screening_settings)
    )


def score_topic_pools(
    connection: sqlite3.Connection,
    screening_settings: ScreeningSettings,
    topic_profiles: tuple[TopicScreeningProfile, ...],
    *,
    active_seed_paper_ids: frozenset[str],
    build_embedder: Callable[[], TextEmbedder],
    moment: datetime,
) -> dict[str, RankablePool]:
    """{topic id: pool} for `topic_profiles`, scored and gathered exactly as `collect` does before promotion.

    It WRITES the scores (and cached embeddings) into `connection`, as screening does, so call it only on a scratch
    database or an in-memory copy. Papers in `active_seed_paper_ids` are not candidates. The learned fusion's labels
    are always gathered (so every fusion mode can be measured) and stored fits are never reused. Raises the
    embedder's ScreeningUnavailable when the embedding model cannot be used.
    """
    screening_outcome = screen_candidates(
        connection,
        screening_settings,
        topic_profiles,
        active_seed_paper_ids=active_seed_paper_ids,
        build_embedder=build_embedder,
    )
    if screening_outcome.embedder_failure is not None:
        raise screening_outcome.embedder_failure
    inputs = gather_ranking_inputs(
        connection,
        screening_settings,
        topic_profiles,
        screening_outcome,
        active_topic_ids=tuple(profile.topic_id for profile in topic_profiles),
        moment=moment,
        with_labels=True,
        with_stored_fits=False,
    )
    texts = {paper_id: candidate.document_text for paper_id, candidate in screening_outcome.candidates.items()}
    vectors = _cached_vectors(connection, screening_outcome, screening_settings, texts)
    return {
        topic_id: RankablePool(
            topic_id,
            RankingInputs({topic_id: topic_input}),
            {paper_id: vectors[paper_id] for paper_id in topic_input.raw_pool if paper_id in vectors},
        )
        for topic_id, topic_input in inputs.topics.items()
    }


def stored_signal_pools(
    connection: sqlite3.Connection,
    screening_settings: ScreeningSettings,
    topics: tuple[ActiveTopic, ...],
    paper_ids_by_topic_id: Mapping[str, set[str]],
    *,
    moment: datetime,
    with_labels: bool = False,
    with_triage_labels: bool = False,
) -> dict[str, RankablePool]:
    """{topic id: pool} of the given papers per topic, from their STORED text signals (no screening runs), with the
    pool-dependent signals computed among them. Reads the database, never writes.

    By default no labels are gathered: the learned fusion falls back to the weighted one, so papers that are
    themselves labels (rated papers) never rank by a fit made on their labels. `with_labels` gathers the labels
    promotion gathers (`with_triage_labels`: with abstract triage on) and reuses the stored fits, so the learned
    fusion ranks as promotion would."""
    wanted_pairs = {
        (paper_id, topic_id) for topic_id, paper_ids in paper_ids_by_topic_id.items() for paper_id in paper_ids
    }
    signals_by_paper: dict[str, dict[str, ScreeningSignals]] = {}
    for stored in load_stored_topic_scores(connection):
        if (stored.paper_id, stored.topic_id) in wanted_pairs:
            signals_by_paper.setdefault(stored.paper_id, {})[stored.topic_id] = ScreeningSignals(
                stored.question_similarity,
                stored.seed_similarity,
                stored.phrase_match_fraction,
                feedback_similarity=stored.feedback_similarity,
            )
    topic_profiles = topic_profiles_for(connection, topics, screening_settings)
    outcome = CandidateScreeningOutcome(current_signals_by_paper=signals_by_paper)
    inputs = gather_ranking_inputs(
        connection,
        screening_settings,
        topic_profiles,
        outcome,
        active_topic_ids=tuple(paper_ids_by_topic_id),
        moment=moment,
        with_labels=with_labels,
        with_triage_labels=with_triage_labels,
    )
    texts = {
        record.paper_id: build_screening_document_text(record.title, record.abstract)
        for record in load_preferred_editions(connection, set(signals_by_paper))
    }
    vectors = _cached_vectors(connection, outcome, screening_settings, texts)
    return {
        topic_id: RankablePool(
            topic_id,
            RankingInputs({topic_id: topic_input}),
            {paper_id: vectors[paper_id] for paper_id in topic_input.raw_pool if paper_id in vectors},
        )
        for topic_id, topic_input in inputs.topics.items()
    }


def pool_from_signals(signals_by_paper_id: Mapping[str, ScreeningSignals]) -> RankablePool:
    """A pool from given raw signals, with no pool-dependent signals, labels or vectors (tests)."""
    raw_pool = dict(signals_by_paper_id)
    topic_input = TopicRankingInput(
        _POOL_TOPIC_ID,
        raw_pool,
        normalize_topic_signals_within_pool(raw_pool),
        standardize_topic_signals_within_pool(raw_pool),
    )
    return RankablePool(_POOL_TOPIC_ID, RankingInputs({_POOL_TOPIC_ID: topic_input}))


def order_pool(
    pool: RankablePool,
    screening_settings: ScreeningSettings,
    *,
    tie_break: Callable[[str], str],
    diverse_prefix_length: int,
) -> list[str]:
    """The pool's papers, best first, as promotion would order them under `screening_settings`: by fused score (ties
    by `tie_break`), and with `diversity` > 0 the first `diverse_prefix_length` places chosen one by one by
    promotion's selection value against the papers already placed. Papers without a fused score come last."""
    ranking = fuse_ranking_inputs(pool.inputs, screening_settings)
    topic_ranking = ranking.topics.get(pool.topic_id)
    fused = topic_ranking.fused_scores() if topic_ranking is not None else {}
    scored = sorted(fused, key=lambda paper_id: (-fused[paper_id], tie_break(paper_id)))
    unscored = sorted((paper_id for paper_id in pool.paper_ids if paper_id not in fused), key=tie_break)
    diversity = screening_settings.diversity
    if diversity <= 0 or not pool.vectors or diverse_prefix_length <= 0:
        return _without_near_duplicates(scored, pool, screening_settings, diverse_prefix_length) + unscored
    tracker = RedundancyTracker(
        {paper_id: pool.vectors[paper_id] for paper_id in scored if paper_id in pool.vectors}, {}
    )
    remaining = list(scored)
    placed: list[str] = []
    while remaining and len(placed) < diverse_prefix_length:
        best_index = max(
            range(len(remaining)),
            key=lambda index: (
                selection_value(fused[remaining[index]], tracker.redundancy(remaining[index]), diversity),
                -index,
            ),
        )
        chosen = remaining.pop(best_index)
        tracker.take(chosen)
        placed.append(chosen)
    return _without_near_duplicates(placed + remaining, pool, screening_settings, diverse_prefix_length) + unscored


def _without_near_duplicates(
    order: list[str], pool: RankablePool, screening_settings: ScreeningSettings, prefix_length: int
) -> list[str]:
    """`order` with promotion's near-duplicate rule applied to its first `prefix_length` places: a paper at least
    `duplicate_similarity` similar to one placed before it moves behind them (promotion would skip it)."""
    if screening_settings.duplicate_similarity >= 1.0 or not pool.vectors or prefix_length <= 0:
        return order
    tracker = RedundancyTracker(
        {paper_id: pool.vectors[paper_id] for paper_id in order if paper_id in pool.vectors}, {}
    )
    placed: list[str] = []
    skipped: list[str] = []
    for position, paper_id in enumerate(order):
        if len(placed) >= prefix_length:
            return placed + skipped + order[position:]
        if tracker.redundancy(paper_id) >= screening_settings.duplicate_similarity:
            skipped.append(paper_id)
            continue
        tracker.take(paper_id)
        placed.append(paper_id)
    return placed + skipped


def load_topic_seed_paper_ids(connection: sqlite3.Connection, topic: ActiveTopic) -> dict[str, str]:
    """{seed id: catalog paper id} of the topic's active seeds, which is what a held-out fold hides."""
    (research_profile,) = build_research_profiles(connection, (topic,))
    return {seed.seed_id: seed.paper_id for seed in research_profile.active_seeds}


def profile_without_seeds(profile: TopicScreeningProfile, hidden_seed_ids: frozenset[str]) -> TopicScreeningProfile:
    """The profile with the hidden seeds removed. Its fingerprint changes with the seeds that remain, so scores stored
    for another fold are never reused."""
    remaining_seeds = tuple(seed for seed in profile.seeds if seed.seed_id not in hidden_seed_ids)
    remaining_fingerprint = hashlib.sha256(
        "\n".join([profile.screening_fingerprint, *sorted(seed.seed_id for seed in remaining_seeds)]).encode()
    ).hexdigest()
    return replace(profile, seeds=remaining_seeds, screening_fingerprint=remaining_fingerprint)


def _cached_vectors(
    connection: sqlite3.Connection,
    screening_outcome: CandidateScreeningOutcome,
    screening_settings: ScreeningSettings,
    texts: Mapping[str, str],
) -> dict[str, np.ndarray]:
    """{paper id: cached screening embedding} of the given texts, as promotion's diversity step reads them."""
    embedder_identity = screening_outcome.embedder_identity or configured_embedder_identity(screening_settings)
    hash_by_paper_id = {paper_id: hash_model_input_text(text) for paper_id, text in texts.items()}
    cached = load_cached_vectors(connection, embedder_identity, set(hash_by_paper_id.values()))
    return {paper_id: cached[text_hash] for paper_id, text_hash in hash_by_paper_id.items() if text_hash in cached}
