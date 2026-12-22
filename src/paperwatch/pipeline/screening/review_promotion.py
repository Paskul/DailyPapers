"""Promote screened candidates to a reading, within the daily limit, in their priority class.

How papers reach the reading queue:
  * page ingestion only catalogs records; a NEW paper waits for screening (status `waiting_input`);
  * after collection, screening scores every candidate. `promote_screened_candidates` ranks each topic's pool of
    still-unpromoted candidates (candidate_ranking.py: every signal as its percentile within the pool, fused by the
    configured fusion), stores each pair's fused score (`candidate_topic_scores.fused_score`, the score promotion
    orders by) and the learned fusion's fits, chooses today's papers from those scores with diversity
    (promotion_selection.py), and queues each reading as class 1 (inside its seven-day fresh window) or class 2,
    ordered by that score (paperwatch.storage.dispatch_order). The promotion row keeps the fused score, the raw
    score, the pool size, the fusion, and an explanation (signals, weights, rank, redundancy) that is enough to say
    why the paper was chosen without recomputing. The rest become `screened_out`: they stay searchable in SQLite,
    are rescored when the profile changes, and can be promoted on a later day;
  * an already promoted paper whose text changes (a new arXiv version, an abstract appearing, or full text
    extracted by the source-text stage) gets its new reading queued without spending another slot: it was already
    chosen once;
  * `collect` holds the readings it promotes until its source-text stage has run (paperwatch.storage.reading_queue), so the
    worker reads the full text instead of the abstract when the PDF is fetched in the same run.
The daily limit counts promotions per day of the report timezone, like every daily limit paperwatch sets itself, so the
papers announced overnight find the new day's slots. The selection plus its queueing commit in one write transaction,
so two collectors running at once cannot exceed the limit. The ranking itself is computed before that transaction (it
only reads, and takes seconds on a large pool), and so are the vectors of the papers already taken loaded, against
which near-duplicates are recognized (promotion_diversity.py). Inside it, the promoted papers are read again and the
pools ranked again only if a concurrent run promoted one of their papers meanwhile. Active seeds and withdrawn works
are never promoted. Source text is then acquired for the promoted papers by the same `collect` run.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from zoneinfo import ZoneInfo

import numpy as np

from paperwatch.config import ScreeningSettings, TriageSettings
from paperwatch.core.clock import day_start_timestamp_at, format_utc_timestamp, utc_now
from paperwatch.core.plurals import choose_by_count, count_noun
from paperwatch.core.publication_dates import ReleaseClass, classify_release
from paperwatch.core.ranking_signals import RankingSignal
from paperwatch.core.text_normalization import build_screening_document_text
from paperwatch.pipeline.admission_filter import ADMIT_EVERYTHING, AdmissionFilter
from paperwatch.pipeline.screening.candidate_ranking import CandidateRanking, TopicRanking, rank_candidates
from paperwatch.pipeline.screening.candidate_screening import CandidateScreeningOutcome
from paperwatch.pipeline.screening.promotion_diversity import RedundancyTracker
from paperwatch.pipeline.screening.promotion_selection import (
    PromotionCandidate,
    PromotionDecision,
    PromotionReason,
    SlotsAvailable,
    compute_slots_available,
    select_papers_for_promotion,
)
from paperwatch.pipeline.screening.rated_promotion_selection import select_rated_papers_for_promotion
from paperwatch.pipeline.screening.title_only_notes import (
    ReadableTextFinder,
    TitleOnlyNotebook,
    find_papers_with_extracted_text,
    notes_left_today,
)
from paperwatch.pipeline.screening.topic_screening_profiles import TopicScreeningProfile
from paperwatch.pipeline.screening.triage_promotion import (
    RatedChoice,
    TriageInputs,
    TriageRunSummary,
    choose_rated_promotions,
    load_triage_inputs,
    mark_shortlists_and_queue_triage,
)
from paperwatch.storage.abstract_triage_store import load_stored_rating
from paperwatch.storage.database import write_transaction
from paperwatch.storage.dispatch_order import (
    dispatch_order_for_promoted_paper,
)
from paperwatch.storage.embedding_cache import hash_model_input_text, load_cached_vectors
from paperwatch.storage.promotion_exclusions import (
    Unpromotable,
    load_possible_match_partners,
    load_unpromotable_papers,
    replace_stored_exclusions,
)
from paperwatch.storage.promotions import PromotionScoreRecord, queue_reading_and_mark_paper, record_promotion
from paperwatch.storage.ranking_store import (
    RankedPairUpdate,
    StoredFusionFit,
    clear_and_store_pool_ranking,
    load_preferred_editions,
    load_promoted_unread_paper_ids,
    store_fusion_fit,
)
from paperwatch.storage.screening_scores import (
    count_new_release_promotions_by_topic_since,
    count_promotions_since,
    count_topic_share_promotions_by_topic_since,
    load_promoted_or_queued_paper_ids,
    mark_waiting_papers_screened_out,
)
from paperwatch.storage.title_only_notes import (
    NewTitleOnlyNote,
    NoteReason,
    count_selection_notes_by_topic_since,
    load_noted_paper_ids_without_text,
    record_title_only_note,
)

SCREENING_PROMOTION_REASONS = tuple(reason.value for reason in PromotionReason)


@dataclass
class PromotionRunOutcome:
    promoted: list[PromotionDecision] = field(default_factory=list)
    newly_screened_out: int = 0
    promoted_today_before_this_run: int = 0
    daily_promotion_limit: int = 0
    below_unnormalized_floor: int = 0  # candidates whose raw score reaches screening.minimum_unnormalized_score nowhere
    title_only_below_unnormalized_floor: int = 0  # ... of them, candidates without an abstract
    kept_out_by_kind: dict[str, int] = field(default_factory=dict)  # candidates kept out of the pools, per rule
    triage: TriageRunSummary | None = None  # abstract triage on: what this run marked and queued
    title_only_noted: int = 0  # candidates without an abstract or a text to read, noted instead of promoted
    title_only_skipped: int = 0  # ... reached with no note left today (they stay in the pool)
    awaiting_text: int = 0  # promoted papers without an abstract whose full text is expected (no reading queued yet)

    def describe(self) -> str:
        reason_counts = {
            reason: sum(decision.promotion_reason == reason for decision in self.promoted) for reason in PromotionReason
        }
        promoted_today = self.promoted_today_before_this_run + len(self.promoted)
        return (
            f"Promotion: {count_noun(len(self.promoted), 'paper')} queued for review now "
            f"({reason_counts[PromotionReason.NEW_RELEASE]} as new releases, "
            f"{reason_counts[PromotionReason.TOPIC_SHARE]} by topic share, "
            f"{reason_counts[PromotionReason.SPARE_SLOT]} by spare slot, "
            f"{reason_counts[PromotionReason.NEAR_CUTOFF]} near the cutoff); {promoted_today} of "
            f"{self.daily_promotion_limit} promoted today; {self.newly_screened_out} newly screened out"
            + (
                f"; {count_noun(self.below_unnormalized_floor, 'candidate')} below the raw-score floor"
                + (
                    f" ({self.title_only_below_unnormalized_floor} without an abstract)"
                    if self.title_only_below_unnormalized_floor
                    else ""
                )
                if self.below_unnormalized_floor
                else ""
            )
            + "".join(
                f"; {count_noun(count, 'candidate')} not ranked ({kind.replace('_', ' ')})"
                for kind, count in sorted(self.kept_out_by_kind.items())
            )
            + (
                f"; {count_noun(self.title_only_noted, 'candidate')} without an abstract or a text to read noted, not read"
                if self.title_only_noted
                else ""
            )
            + (
                f"; {count_noun(self.title_only_skipped, 'such candidate')} skipped, no note left today (they stay in the pool)"
                if self.title_only_skipped
                else ""
            )
            + (
                f"; {count_noun(self.awaiting_text, 'promoted paper')} without an abstract {choose_by_count(self.awaiting_text, 'waits', 'wait')} for {choose_by_count(self.awaiting_text, 'its', 'their')} full text"
                if self.awaiting_text
                else ""
            )
        )


def count_screening_promotions_today(
    connection: sqlite3.Connection, moment: datetime, report_timezone: ZoneInfo
) -> dict[str, int]:
    """Today's screening promotions as {"regular_count": ..., "near_cutoff_count": ...}."""
    day_start = day_start_timestamp_at(moment, report_timezone)
    counts = count_promotions_since(connection, day_start, SCREENING_PROMOTION_REASONS)
    return {"regular_count": counts.regular_count, "near_cutoff_count": counts.near_cutoff_count}


def promote_screened_candidates(
    connection: sqlite3.Connection,
    screening_settings: ScreeningSettings,
    screening_outcome: CandidateScreeningOutcome,
    active_topic_ids: tuple[str, ...],
    *,
    max_attempts_per_job: int,
    topic_profiles: tuple[TopicScreeningProfile, ...],
    embedder_identity: str,
    report_timezone: ZoneInfo,
    topic_priorities: dict[str, float] | None = None,
    moment: datetime | None = None,
    hold_new_readings_until: datetime | None = None,
    active_seed_paper_ids: frozenset[str] = frozenset(),
    admission_filter: AdmissionFilter = ADMIT_EVERYTHING,
    triage_settings: TriageSettings | None = None,
    readable_text_finder: ReadableTextFinder = find_papers_with_extracted_text,
    await_ratings: bool = False,
) -> PromotionRunOutcome:
    """Rank the pools, store the ranking, choose and queue today's papers: one write transaction (module docstring).
    `embedder_identity` names the cached vectors diversity compares (nothing is embedded here). The daily limits count
    from midnight in `report_timezone`. Papers that
    storage/promotion_exclusions.py lists are kept out of the pools: possible copies of `active_seed_paper_ids`
    or of a paper already read or queued, and works of a type or language `admission_filter` leaves out.
    With `triage_settings` enabled, the model's abstract ratings decide (triage_promotion.py); otherwise, or with
    triage disabled, promotion is by fused score alone and touches nothing of abstract triage. A candidate without
    an abstract for which `readable_text_finder` finds no text to read is noted where the selection reaches it, not
    promoted (title_only_notes.py); a noted paper stays out of the pools while it still has nothing to read.
    `await_ratings` (abstract triage on, a follow-up pass will come): a topic whose new short list waits for ratings
    keeps its slots open for that pass (triage_promotion.py)."""
    moment = moment or utc_now()
    day_start = day_start_timestamp_at(moment, report_timezone)
    active_triage = triage_settings if triage_settings is not None and triage_settings.enabled else None
    triage_inputs: TriageInputs | None = None
    outcome = PromotionRunOutcome(daily_promotion_limit=screening_settings.daily_promotion_limit)

    def rank_without(taken_paper_ids: frozenset[str], unpromotable: frozenset[str]) -> CandidateRanking:
        return rank_candidates(
            connection,
            screening_settings,
            topic_profiles,
            screening_outcome,
            active_topic_ids=active_topic_ids,
            moment=moment,
            excluded_paper_ids=taken_paper_ids,
            unpromotable_paper_ids=unpromotable,
            with_triage_labels=active_triage is not None,
        )

    def load_unpromotable() -> dict[str, Unpromotable]:
        return load_unpromotable_papers(
            connection,
            active_seed_paper_ids,
            excluded_work_types=sorted(admission_filter.excluded_work_types),
            languages=sorted(admission_filter.languages),
        )

    def load_taken() -> frozenset[str]:
        """Papers out of the pools: promoted or queued, and noted papers that still have nothing to read."""
        noted = load_noted_paper_ids_without_text(connection)
        return frozenset(load_promoted_or_queued_paper_ids(connection)) | (
            noted - readable_text_finder(connection, noted)
        )

    # Rank BEFORE taking the write lock: ranking only reads, and on a large pool it takes seconds that would otherwise
    # block every other writer (a worker finishing a reading, another collector).
    taken_when_ranked = load_taken()
    unpromotable_when_ranked = frozenset(load_unpromotable())
    ranking = rank_without(taken_when_ranked, unpromotable_when_ranked)
    compares_with_taken_papers = screening_settings.diversity > 0 or screening_settings.duplicate_similarity < 1.0
    taken_papers = TakenPaperVectors(connection, embedder_identity)
    if compares_with_taken_papers:
        taken_papers.load(screening_outcome)
    with write_transaction(connection):
        # Re-check inside the transaction: a concurrent collector may have promoted some of these meanwhile (which
        # also makes their possible copies unpromotable). Only then is the ranking computed again, under the lock
        # (the pools changed, so every percentile may move).
        already_taken_paper_ids = load_taken()
        unpromotable = load_unpromotable()
        left_the_pools = (already_taken_paper_ids - taken_when_ranked) | (
            frozenset(unpromotable) - unpromotable_when_ranked
        )
        if any(left_the_pools & topic_ranking.pairs.keys() for topic_ranking in ranking.topics.values()):
            ranking = rank_without(already_taken_paper_ids, frozenset(unpromotable))
        replace_stored_exclusions(connection, unpromotable, format_utc_timestamp(moment))
        kept_out = Counter(
            entry.kind
            for paper_id, entry in unpromotable.items()
            if paper_id in screening_outcome.candidates and paper_id not in already_taken_paper_ids
        )
        outcome.kept_out_by_kind = dict(sorted(kept_out.items()))
        _store_ranking(connection, ranking, moment)
        floor_comparable_scores = ranking.floor_comparable_scores_by_paper()
        promotion_candidates = [
            PromotionCandidate(
                paper_id,
                scores_by_topic,
                floor_comparable_scores.get(paper_id, {}),
                is_new_release=paper_id in screening_outcome.candidates
                and classify_release(screening_outcome.candidates[paper_id].first_published_date, moment)
                == ReleaseClass.NEW_RELEASE,
            )
            for paper_id, scores_by_topic in sorted(ranking.fused_scores_by_paper().items())
        ]

        today_counts = count_screening_promotions_today(connection, moment, report_timezone)
        outcome.promoted_today_before_this_run = today_counts["regular_count"] + today_counts["near_cutoff_count"]
        topic_share_counts = count_topic_share_promotions_by_topic_since(connection, day_start)
        new_release_counts = count_new_release_promotions_by_topic_since(connection, day_start)
        slots = compute_slots_available(
            active_topic_ids=active_topic_ids,
            daily_promotion_limit=screening_settings.daily_promotion_limit,
            # With triage on there are no near-cutoff picks: the rated exploration sample shows what the cutoff misses.
            near_cutoff_promotions=0 if active_triage is not None else screening_settings.near_cutoff_promotions,
            regular_promotions_today=today_counts["regular_count"],
            near_cutoff_promotions_today=today_counts["near_cutoff_count"],
            topic_share_promotions_today_by_topic_id=topic_share_counts,
            topic_priorities=topic_priorities,
            new_release_share=screening_settings.new_release_share,
            new_release_promotions_today_by_topic_id=new_release_counts,
        )
        redundancy_tracker: RedundancyTracker | None = None
        if compares_with_taken_papers:
            taken_papers.load(screening_outcome)  # again: only what a concurrent run promoted meanwhile is new
            redundancy_tracker = RedundancyTracker(
                partial(_cached_vector_of_candidate, connection, embedder_identity, screening_outcome),
                {
                    paper_id: vector
                    for paper_id, vector in taken_papers.vector_by_paper_id.items()
                    if paper_id not in unpromotable  # a possible copy is no paper to compare with
                },
            )
        possible_match_partners = load_possible_match_partners(
            connection, [candidate.paper_id for candidate in promotion_candidates]
        )
        relevance_by_topic_id = {profile.topic_id: profile.relevance_sha256 for profile in topic_profiles}
        notebook = _build_title_only_notebook(
            connection, ranking, promotion_candidates, screening_settings, readable_text_finder, day_start
        )
        rated_choice: RatedChoice | None = None
        if active_triage is not None:
            triage_inputs = load_triage_inputs(
                connection, relevance_by_topic_id, active_triage, moment, report_timezone
            )
            inputs = triage_inputs

            def select_rated(selection_slots: SlotsAvailable) -> list[PromotionDecision]:
                return select_rated_papers_for_promotion(
                    promotion_candidates,
                    selection_slots,
                    screening_settings.minimum_screening_score,
                    screening_settings.minimum_unnormalized_score,
                    ratings=inputs.ratings,
                    rules=inputs.rules,
                    duplicate_similarity=screening_settings.duplicate_similarity,
                    redundancy_tracker=redundancy_tracker,
                    possible_match_partners=possible_match_partners,
                    notebook=notebook,
                )

            rated_choice = choose_rated_promotions(
                select_rated,
                ranking=ranking,
                # A candidate with nothing to read is noted when reached, never read: its rating changes nothing.
                candidates=[
                    candidate
                    for candidate in promotion_candidates
                    if not notebook.has_nothing_to_read(candidate.paper_id)
                ],
                slots=slots,
                inputs=triage_inputs,
                screening_settings=screening_settings,
                triage_settings=active_triage,
                await_ratings=await_ratings,
            )
            decisions = rated_choice.decisions
        else:
            decisions = select_papers_for_promotion(
                promotion_candidates,
                slots,
                screening_settings.minimum_screening_score,
                screening_settings.minimum_unnormalized_score,
                diversity=screening_settings.diversity,
                redundancy_tracker=redundancy_tracker,
                new_release_minimum_score=screening_settings.new_release_minimum_score,
                new_release_rank_window=screening_settings.new_release_rank_window or None,
                duplicate_similarity=screening_settings.duplicate_similarity,
                possible_match_partners=possible_match_partners,
                notebook=notebook,
            )
        below_floor = [
            candidate.paper_id
            for candidate in promotion_candidates
            if screening_settings.minimum_unnormalized_score > 0
            and max(candidate.unnormalized_score_by_topic_id.values(), default=0.0)
            < screening_settings.minimum_unnormalized_score
        ]
        outcome.below_unnormalized_floor = len(below_floor)
        outcome.title_only_below_unnormalized_floor = len(set(below_floor) & ranking.title_only_paper_ids())

        for decision in decisions:
            candidate = screening_outcome.candidates[decision.paper_id]
            dispatch_order = dispatch_order_for_promoted_paper(
                candidate.first_published_date, decision.screening_score, moment
            )
            best_topic_ranking = ranking.topics[decision.best_topic_id]
            selecting_topic_ranking = ranking.topics[decision.selecting_topic_id]
            score_record = PromotionScoreRecord(
                screening_score=decision.screening_score,
                unnormalized_score=best_topic_ranking.pairs[decision.paper_id].unnormalized_score,
                normalization_pool_size=best_topic_ranking.pool_size,
            )
            record_promotion(
                connection,
                decision.paper_id,
                decision.promotion_reason.value,
                decision.selecting_topic_id,
                decision.best_topic_id,
                score_record,
                dispatch_order,
                moment,
                fusion=selecting_topic_ranking.fusion.value,
                explanation_json=json.dumps(
                    _promotion_explanation(decision, selecting_topic_ranking, screening_settings)
                    | (
                        _triage_explanation(connection, decision, triage_inputs.rules.fallback_topic_ids)
                        if triage_inputs is not None
                        else {}
                    ),
                    sort_keys=True,
                ),
            )
            if (
                not queue_reading_and_mark_paper(
                    connection,
                    decision.paper_id,
                    dispatch_order,
                    max_attempts_per_job,
                    hold_until=hold_new_readings_until,
                )
                and candidate.title_only
            ):
                outcome.awaiting_text += 1  # no abstract: its reading is queued when its full text is extracted
            outcome.promoted.append(decision)

        _record_selected_notes(connection, notebook, ranking, triage_inputs, moment)
        outcome.title_only_noted = len(notebook.notes)
        outcome.title_only_skipped = len(notebook.skipped_paper_ids)
        promoted_paper_ids = {decision.paper_id for decision in decisions}
        if active_triage is not None and triage_inputs is not None:
            outcome.triage = mark_shortlists_and_queue_triage(
                connection,
                ranking=ranking,
                candidates=[
                    candidate
                    for candidate in promotion_candidates
                    if candidate.paper_id not in notebook.noted_paper_ids
                ],
                decisions=decisions,
                slots=slots,
                inputs=triage_inputs,
                relevance_by_topic_id=relevance_by_topic_id,
                screening_settings=screening_settings,
                triage_settings=active_triage,
                max_attempts_per_job=max_attempts_per_job,
                moment=moment,
                awaiting=rated_choice,
            )
        outcome.newly_screened_out = mark_waiting_papers_screened_out(
            connection,
            [candidate.paper_id for candidate in promotion_candidates if candidate.paper_id not in promoted_paper_ids],
            format_utc_timestamp(moment),
        )
    return outcome


def _build_title_only_notebook(
    connection: sqlite3.Connection,
    ranking: CandidateRanking,
    promotion_candidates: list[PromotionCandidate],
    screening_settings: ScreeningSettings,
    readable_text_finder: ReadableTextFinder,
    day_start: str,
) -> TitleOnlyNotebook:
    """The candidates without an abstract that have no text to read, and the notes each topic may still make today."""
    candidate_ids = {candidate.paper_id for candidate in promotion_candidates}
    title_only = ranking.title_only_paper_ids() & candidate_ids
    unreadable = title_only - readable_text_finder(connection, title_only) if title_only else frozenset()
    return TitleOnlyNotebook(
        unreadable_paper_ids=frozenset(unreadable),
        notes_left_by_topic_id=notes_left_today(
            ranking.topics,
            screening_settings.title_only_notes_per_topic,
            count_selection_notes_by_topic_since(connection, day_start),
        ),
    )


def _record_selected_notes(
    connection: sqlite3.Connection,
    notebook: TitleOnlyNotebook,
    ranking: CandidateRanking,
    triage_inputs: TriageInputs | None,
    moment: datetime,
) -> None:
    """Store each note the selection made, with why the paper ranked (its topic's signals) and its abstract rating."""
    for note in notebook.notes:
        topic_ranking = ranking.topics[note.topic_id]
        explanation = topic_ranking.explain(note.paper_id)
        rating = triage_inputs.ratings.get(note.paper_id, {}).get(note.topic_id) if triage_inputs is not None else None
        record_title_only_note(
            connection,
            NewTitleOnlyNote(
                paper_id=note.paper_id,
                topic_id=note.topic_id,
                note_reason=NoteReason.NO_TEXT_TO_READ,
                fused_score=topic_ranking.pairs[note.paper_id].fused_score,
                rank_in_topic=topic_ranking.rank_of(note.paper_id),
                pool_size=topic_ranking.pool_size,
                triage_rating=rating,
                explanation_json=json.dumps(
                    explanation
                    | (_stored_triage_reason(connection, note.paper_id, note.topic_id) if rating is not None else {}),
                    sort_keys=True,
                ),
            ),
            format_utc_timestamp(moment),
        )


def _stored_triage_reason(connection: sqlite3.Connection, paper_id: str, topic_id: str) -> dict[str, object]:
    stored = load_stored_rating(connection, paper_id, topic_id)
    if stored is None or stored.rating is None:
        return {}
    return {"triage_rating": stored.rating, "triage_reason": stored.reason}


def _store_ranking(connection: sqlite3.Connection, ranking: CandidateRanking, moment: datetime) -> None:
    """Each topic's fused scores and pool-dependent signals, and every learned-fusion fit computed now."""
    ranked_at = format_utc_timestamp(moment)
    for topic_id, topic_ranking in ranking.topics.items():
        clear_and_store_pool_ranking(
            connection,
            topic_id,
            [
                RankedPairUpdate(
                    paper_id=paper_id,
                    lexical_relevance=pair.raw_signals.lexical_relevance,
                    discovery_evidence=pair.raw_signals.discovery_evidence,
                    citation_prior=pair.raw_signals.citation_prior,
                    fused_score=pair.fused_score,
                    fusion=topic_ranking.fusion.value,
                )
                for paper_id, pair in topic_ranking.pairs.items()
            ],
            ranked_at,
        )
        decision = topic_ranking.learned_decision
        if decision is not None and topic_ranking.fit_is_new and topic_ranking.labels_sha256 is not None:
            store_fusion_fit(
                connection,
                StoredFusionFit(
                    topic_id=topic_id,
                    labels_sha256=topic_ranking.labels_sha256,
                    decision=decision.fusion.value,
                    decision_reason=decision.reason,
                    weights={signal.value: weight for signal, weight in decision.weights.items()},
                    relevant_labels=decision.relevant_labels,
                    not_relevant_labels=decision.not_relevant_labels,
                    weak_negatives=decision.weak_negatives,
                    learned_quality=decision.learned_quality,
                    default_quality=decision.default_quality,
                    fitted_at=ranked_at,
                ),
            )


class TakenPaperVectors:
    """The cached vectors of every paper already taken: read, or promoted and not yet read."""

    def __init__(self, connection: sqlite3.Connection, embedder_identity: str) -> None:
        self._connection = connection
        self._embedder_identity = embedder_identity
        self._looked_up: set[str] = set()
        self.vector_by_paper_id: dict[str, np.ndarray] = {}

    def load(self, screening_outcome: CandidateScreeningOutcome) -> None:
        """Load what is not loaded yet, so a second call reads only the papers promoted since the first."""
        text_by_paper_id = {
            paper_id: paper.document_text
            for paper_id, paper in screening_outcome.reviewed_papers.items()
            if paper_id not in self._looked_up
        }
        self._looked_up |= text_by_paper_id.keys()
        promoted_paper_ids = set(load_promoted_unread_paper_ids(self._connection)) - self._looked_up
        self._looked_up |= promoted_paper_ids
        for record in load_preferred_editions(self._connection, promoted_paper_ids):
            text_by_paper_id[record.paper_id] = build_screening_document_text(record.title, record.abstract)
        self.vector_by_paper_id |= _cached_vectors_of_texts(self._connection, self._embedder_identity, text_by_paper_id)


def _cached_vectors_of_texts(
    connection: sqlite3.Connection, embedder_identity: str, text_by_paper_id: dict[str, str]
) -> dict[str, np.ndarray]:
    """{paper id: the cached vector of its text}; a paper whose text has none is left out."""
    hash_by_paper_id = {paper_id: hash_model_input_text(text) for paper_id, text in text_by_paper_id.items()}
    cached_vectors = load_cached_vectors(connection, embedder_identity, set(hash_by_paper_id.values()))
    return {
        paper_id: cached_vectors[text_hash]
        for paper_id, text_hash in hash_by_paper_id.items()
        if text_hash in cached_vectors
    }


def _cached_vector_of_candidate(
    connection: sqlite3.Connection,
    embedder_identity: str,
    screening_outcome: CandidateScreeningOutcome,
    paper_id: str,
) -> np.ndarray | None:
    candidate = screening_outcome.candidates.get(paper_id)
    if candidate is None:
        return None
    return _cached_vectors_of_texts(connection, embedder_identity, {paper_id: candidate.document_text}).get(paper_id)


def _triage_explanation(
    connection: sqlite3.Connection, decision: PromotionDecision, fallback_topic_ids: frozenset[str]
) -> dict[str, object]:
    """The abstract rating the paper was promoted on (model output: data, shown escaped), or that it was promoted
    unrated because its topic fell back to the fused order."""
    stored = load_stored_rating(connection, decision.paper_id, decision.selecting_topic_id)
    return {
        "triage_rating": stored.rating if stored is not None else None,
        "triage_reason": stored.reason if stored is not None else None,
        "triage_prompt_version": stored.prompt_version if stored is not None else None,
        "triage_fallback": stored is None and decision.selecting_topic_id in fallback_topic_ids,
    }


def _promotion_explanation(
    decision: PromotionDecision, topic_ranking: TopicRanking, screening_settings: ScreeningSettings
) -> dict[str, object]:
    """Why this paper: the selecting topic's signals, weights, fusion and rank, and the diversity step."""
    explanation = topic_ranking.explain(decision.paper_id)
    explanation.update(
        {
            "promotion_reason": decision.promotion_reason.value,
            "diversity": screening_settings.diversity,
            "duplicate_similarity": screening_settings.duplicate_similarity,
            "redundancy": decision.redundancy,
            "most_similar_taken_paper_id": decision.most_similar_taken_paper_id,
            "selection_value": decision.selection_value,
            "minimum_screening_score": screening_settings.minimum_screening_score,
            "minimum_unnormalized_score": screening_settings.minimum_unnormalized_score,
            "signal_order": [signal.value for signal in RankingSignal],
        }
    )
    return explanation
