"""Score every candidate for every topic, cheaply, on the CPU.

A CANDIDATE is a catalog paper that screening has not promoted and that has no job yet, excluding the user's active
seeds (comparison anchors, never recommendations) and withdrawn or retracted works. It is scored on the text of the
edition a reading would use (storage.reading_queue.PREFERRED_EDITION_ORDER_SQL), so the score and the later reading agree.

Each (candidate, topic) score is stored with the hash of its inputs (paper text + topic screening fingerprint) and the
topic's relevance hash. A run recomputes only missing or stale scores, so an unchanged catalog costs one SQL pass and
no embedding at all, while a changed question, seed set, phrase list, weight, or embedding model rescores the
unpromoted candidates locally. Papers that were already READ are scored the same way (never to be promoted again):
a new or changed topic thereby learns which earlier readings fit it, which selects them for re-assessment
(paperwatch.pipeline.reading.topic_reassessment). A paper promoted and not yet read keeps the scores it was promoted
with. Scores of paused and archived topics are kept as they are.
What is stored here are the RAW text signals, the feedback similarity, and the raw weighted mean of the text signals
(`unnormalized_score`, for inspection and the absolute floor). The signals that depend on the pool or on the catalog
(lexical relevance, discovery evidence, citation prior) and the fused score are computed when promotion ranks the
pool (candidate_ranking.py) and written then.

The slow part (embedding) happens outside any write transaction; the scores are then stored in one transaction.
If the embedder is unavailable, nothing is scored on partial signals: stale or new candidates wait, and candidates
whose stored scores are still current remain eligible for promotion.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from paperwatch.config import ScreeningSettings
from paperwatch.core.clock import utc_now_timestamp
from paperwatch.core.errors import ScreeningUnavailable
from paperwatch.core.plurals import choose_by_count, count_noun
from paperwatch.core.text_normalization import build_screening_document_text
from paperwatch.models.text_embedders import TextEmbedder, embed_texts_with_cache
from paperwatch.pipeline.screening.embedding_progress import EMBEDDING_PROGRESS_BATCH_SIZE, EmbeddingProgressLines
from paperwatch.pipeline.screening.feedback_similarity import compute_feedback_similarity
from paperwatch.pipeline.screening.phrase_matching import find_matched_phrases, split_into_match_words
from paperwatch.pipeline.screening.screening_score import (
    ScreeningSignals,
    SignalWeights,
    closest_seed_similarity,
    compute_unnormalized_score,
    normalize_cosine_similarity,
)
from paperwatch.pipeline.screening.topic_screening_profiles import (
    FeedbackExample,
    TopicScreeningProfile,
    compute_screening_input_sha256,
)
from paperwatch.storage.database import write_transaction
from paperwatch.storage.screening_scores import (
    CandidateEditionRecord,
    NewTopicScore,
    load_candidate_editions,
    load_reviewed_paper_editions,
    load_stored_topic_scores,
    replace_topic_scores,
)


@dataclass(frozen=True)
class ScreeningCandidate:
    paper_id: str
    edition_id: str
    document_text: str
    title_only: bool
    first_published_date: str | None


@dataclass(frozen=True)
class TopicScore:
    """One stored (candidate, topic) score: the raw signals and their raw weighted mean (candidate_topic_scores)."""

    topic_id: str
    unnormalized_score: float
    signals: ScreeningSignals
    topic_relevance_sha256: str


@dataclass
class CandidateScreeningOutcome:
    candidates: dict[str, ScreeningCandidate] = field(default_factory=dict)
    reviewed_papers: dict[str, ScreeningCandidate] = field(default_factory=dict)  # scored, never promoted
    # Raw signals of the up-to-date (candidate, topic) pairs only: {paper id: {topic id: signals}}.
    current_signals_by_paper: dict[str, dict[str, ScreeningSignals]] = field(default_factory=dict)
    pairs_scored_now: int = 0
    pairs_already_current: int = 0
    reviewed_pairs_scored_now: int = 0
    candidates_waiting_for_embedder: int = 0
    title_only_candidates: int = 0
    embedder_failure: ScreeningUnavailable | None = None
    embedder_identity: str | None = None  # of the embedder built in this run (None: every score was current)

    def describe(self, topic_count: int) -> str:
        description = (
            f"Screening: {count_noun(len(self.candidates), 'candidate')} across {count_noun(topic_count, 'topic')}; "
            f"{count_noun(self.pairs_scored_now, 'topic score')} computed now, {self.pairs_already_current} already "
            f"current"
        )
        if self.reviewed_pairs_scored_now:
            description += f"; {count_noun(self.reviewed_pairs_scored_now, 'score')} of already read papers computed for new or changed topics"
        if self.title_only_candidates:
            description += (
                f"; {count_noun(self.title_only_candidates, 'candidate')} scored on the title only (no abstract)"
            )
        if self.candidates_waiting_for_embedder:
            description += (
                f"; {count_noun(self.candidates_waiting_for_embedder, 'candidate')} {choose_by_count(self.candidates_waiting_for_embedder, 'WAITS', 'WAIT')} unscored until the "
                "embedding model is available"
            )
        return description


def load_screening_candidates(
    connection: sqlite3.Connection, active_seed_paper_ids: frozenset[str]
) -> dict[str, ScreeningCandidate]:
    return _screening_inputs(load_candidate_editions(connection), active_seed_paper_ids)


def _screening_inputs(
    edition_rows: list[CandidateEditionRecord], active_seed_paper_ids: frozenset[str]
) -> dict[str, ScreeningCandidate]:
    return {
        candidate_row.paper_id: ScreeningCandidate(
            paper_id=candidate_row.paper_id,
            edition_id=candidate_row.edition_id,
            document_text=build_screening_document_text(candidate_row.title, candidate_row.abstract),
            title_only=not (candidate_row.abstract and candidate_row.abstract.strip()),
            first_published_date=candidate_row.first_published_date,
        )
        for candidate_row in edition_rows
        if candidate_row.paper_id not in active_seed_paper_ids
    }


def screen_candidates(
    connection: sqlite3.Connection,
    screening_settings: ScreeningSettings,
    topic_profiles: tuple[TopicScreeningProfile, ...],
    *,
    active_seed_paper_ids: frozenset[str],
    build_embedder: Callable[[], TextEmbedder],
    report_progress: Callable[[str], None] | None = None,
) -> CandidateScreeningOutcome:
    """Bring every candidate's topic scores up to date. `build_embedder` is called only if something must be scored.
    `report_progress` receives a line before a long embedding step and while it runs (embedding_progress.py)."""
    outcome = CandidateScreeningOutcome(
        candidates=load_screening_candidates(connection, active_seed_paper_ids),
        reviewed_papers=_screening_inputs(load_reviewed_paper_editions(connection), active_seed_paper_ids),
    )
    outcome.title_only_candidates = sum(candidate.title_only for candidate in outcome.candidates.values())
    stored_rows = {(score.paper_id, score.topic_id): score for score in load_stored_topic_scores(connection)}

    stale_pairs: list[tuple[ScreeningCandidate, TopicScreeningProfile, str]] = []
    for candidate in outcome.candidates.values():
        for topic_profile in topic_profiles:
            input_sha256 = compute_screening_input_sha256(candidate.document_text, topic_profile.screening_fingerprint)
            stored_row = stored_rows.get((candidate.paper_id, topic_profile.topic_id))
            if stored_row is not None and stored_row.screening_input_sha256 == input_sha256:
                outcome.current_signals_by_paper.setdefault(candidate.paper_id, {})[topic_profile.topic_id] = (
                    ScreeningSignals(
                        stored_row.question_similarity,
                        stored_row.seed_similarity,
                        stored_row.phrase_match_fraction,
                        feedback_similarity=stored_row.feedback_similarity,
                    )
                )
                outcome.pairs_already_current += 1
            else:
                stale_pairs.append((candidate, topic_profile, input_sha256))
    for reviewed_paper in outcome.reviewed_papers.values():
        for topic_profile in topic_profiles:
            input_sha256 = compute_screening_input_sha256(
                reviewed_paper.document_text, topic_profile.screening_fingerprint
            )
            stored_row = stored_rows.get((reviewed_paper.paper_id, topic_profile.topic_id))
            if stored_row is None or stored_row.screening_input_sha256 != input_sha256:
                stale_pairs.append((reviewed_paper, topic_profile, input_sha256))
    if not stale_pairs:
        return outcome

    try:
        embedder = build_embedder()
        outcome.embedder_identity = embedder.identity
        computed_scores = _compute_topic_scores(
            connection, embedder, stale_pairs, screening_settings, report_progress=report_progress
        )
    except ScreeningUnavailable as embedder_failure:
        outcome.embedder_failure = embedder_failure
        outcome.candidates_waiting_for_embedder = len(
            {candidate.paper_id for candidate, _p, _h in stale_pairs if candidate.paper_id in outcome.candidates}
        )
        return outcome

    _store_topic_scores(connection, computed_scores)
    for candidate, topic_score, _input_sha256 in computed_scores:
        if topic_score is not None and candidate.paper_id in outcome.reviewed_papers:
            outcome.reviewed_pairs_scored_now += 1
        elif topic_score is not None:
            outcome.current_signals_by_paper.setdefault(candidate.paper_id, {})[topic_score.topic_id] = (
                topic_score.signals
            )
            outcome.pairs_scored_now += 1
    return outcome


def _compute_topic_scores(
    connection: sqlite3.Connection,
    embedder: TextEmbedder,
    stale_pairs: list[tuple[ScreeningCandidate, TopicScreeningProfile, str]],
    screening_settings: ScreeningSettings,
    *,
    report_progress: Callable[[str], None] | None = None,
) -> list[tuple[ScreeningCandidate, TopicScore | None, str]]:
    """Embed the candidates (cached) and score each stale pair with simple NumPy matrix products."""
    signal_weights = SignalWeights.from_settings(screening_settings)
    candidates_to_embed = list({candidate.paper_id: candidate for candidate, _p, _h in stale_pairs}.values())
    row_by_paper_id = {candidate.paper_id: row_index for row_index, candidate in enumerate(candidates_to_embed)}
    candidate_matrix = embed_texts_with_cache(
        connection,
        embedder,
        [candidate.document_text for candidate in candidates_to_embed],
        on_progress=EmbeddingProgressLines(report_progress) if report_progress is not None else None,
        progress_batch_size=EMBEDDING_PROGRESS_BATCH_SIZE,
    )
    words_by_paper_id = {
        candidate.paper_id: split_into_match_words(candidate.document_text) for candidate in candidates_to_embed
    }

    computed: list[tuple[ScreeningCandidate, TopicScore | None, str]] = []
    profiles_by_topic_id = {profile.topic_id: profile for _c, profile, _h in stale_pairs}
    for topic_id, topic_profile in profiles_by_topic_id.items():
        topic_pairs = [
            (candidate, input_sha256)
            for candidate, profile, input_sha256 in stale_pairs
            if profile.topic_id == topic_id
        ]
        topic_rows = candidate_matrix[[row_by_paper_id[candidate.paper_id] for candidate, _h in topic_pairs]]
        question_cosines = (
            topic_rows
            @ embed_texts_with_cache(connection, embedder, [embedder.prepare_query_text(topic_profile.question_text)])[
                0
            ]
            if topic_profile.question_text
            else None
        )
        seed_cosines = (
            topic_rows
            @ embed_texts_with_cache(connection, embedder, [seed.document_text for seed in topic_profile.seeds]).T
            if topic_profile.seeds
            else np.zeros((len(topic_pairs), 0), dtype=np.float32)
        )
        relevant_cosines = _cosines_to_feedback(connection, embedder, topic_rows, topic_profile.relevant_feedback)
        not_relevant_cosines = _cosines_to_feedback(
            connection, embedder, topic_rows, topic_profile.not_relevant_feedback
        )
        relevant_paper_ids = tuple(example.paper_id for example in topic_profile.relevant_feedback)
        not_relevant_paper_ids = tuple(example.paper_id for example in topic_profile.not_relevant_feedback)
        for pair_index, (candidate, input_sha256) in enumerate(topic_pairs):
            seed_similarity, closest_seed_ids = closest_seed_similarity(
                seed_cosines[pair_index], topic_profile.seed_ids, screening_settings.closest_seed_count
            )
            matched_phrases = find_matched_phrases(
                topic_profile.approved_phrases, words_by_paper_id[candidate.paper_id]
            )
            signals = ScreeningSignals(
                question_similarity=(
                    normalize_cosine_similarity(question_cosines[pair_index]) if question_cosines is not None else None
                ),
                seed_similarity=seed_similarity,
                phrase_match_fraction=(
                    len(matched_phrases) / len(topic_profile.approved_phrases)
                    if topic_profile.approved_phrases
                    else None
                ),
                closest_seed_ids=closest_seed_ids,
                matched_phrases=matched_phrases,
                feedback_similarity=compute_feedback_similarity(
                    relevant_cosines[pair_index],
                    relevant_paper_ids,
                    not_relevant_cosines[pair_index],
                    not_relevant_paper_ids,
                    candidate.paper_id,
                    screening_settings.closest_seed_count,
                ),
            )
            unnormalized_score = compute_unnormalized_score(signals, signal_weights)
            computed.append(
                (
                    candidate,
                    (
                        None
                        if unnormalized_score is None
                        else TopicScore(topic_id, unnormalized_score, signals, topic_profile.relevance_sha256)
                    ),
                    input_sha256,
                )
            )
    return computed


def _cosines_to_feedback(
    connection: sqlite3.Connection,
    embedder: TextEmbedder,
    topic_rows: np.ndarray,
    feedback_examples: tuple[FeedbackExample, ...],
) -> np.ndarray:
    """Cosines of each candidate row to each feedback paper (vectors cached like every other text)."""
    if not feedback_examples:
        return np.zeros((len(topic_rows), 0), dtype=np.float32)
    feedback_matrix = embed_texts_with_cache(
        connection, embedder, [example.document_text for example in feedback_examples]
    )
    return np.asarray(topic_rows @ feedback_matrix.T)


def _store_topic_scores(
    connection: sqlite3.Connection,
    computed_scores: list[tuple[ScreeningCandidate, TopicScore | None, str]],
) -> None:
    """Scores of paused and archived topics are kept: they are history, and a resumed topic needs no rescoring."""
    scored_at = utc_now_timestamp()
    with write_transaction(connection):
        replace_topic_scores(
            connection,
            [
                NewTopicScore(
                    paper_id=candidate.paper_id,
                    topic_id=topic_score.topic_id,
                    edition_id=candidate.edition_id,
                    unnormalized_score=topic_score.unnormalized_score,
                    question_similarity=topic_score.signals.question_similarity,
                    seed_similarity=topic_score.signals.seed_similarity,
                    phrase_match_fraction=topic_score.signals.phrase_match_fraction,
                    feedback_similarity=topic_score.signals.feedback_similarity,
                    closest_seed_ids_json=json.dumps(list(topic_score.signals.closest_seed_ids)),
                    matched_phrases_json=json.dumps(list(topic_score.signals.matched_phrases)),
                    title_only=candidate.title_only,
                    screening_input_sha256=input_sha256,
                    topic_relevance_sha256=topic_score.topic_relevance_sha256,
                    scored_at=scored_at,
                )
                for candidate, topic_score, input_sha256 in computed_scores
                if topic_score is not None
            ],
        )
