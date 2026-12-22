"""The screening stage of `collect`: bring every candidate's scores up to date, then promote today's papers.

Runs after collection and before source text acquisition, so the papers it promotes get their text in the same run
and the worker never has to request a URL. Makes no model call and no network request.

Entry points:
    score_active_topic_candidates   score every candidate of the given (active) topics; what `collect` runs first.
                                    Its result, passed to candidate_ranking.rank_candidates with any fusion mode
                                    (paperwatch.core.ranking_signals.FUSION_MODES), gives every topic's ranking
                                    without promoting anything.
    run_screening_and_promotion     the whole stage as `collect` calls it: score, rank, store, promote.
    rank_active_topic_pools         score, then each topic's pool in fused-score order, with the pools promotion
                                    would rank; stores nothing but the scores, promotes nothing (the core-references
                                    route picks its parents from it).
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from paperwatch.config import ScreeningSettings, TriageSettings
from paperwatch.core.errors import ScreeningUnavailable
from paperwatch.core.topic_records import ActiveTopic
from paperwatch.models.text_embedders import TextEmbedder, configured_embedder_identity, load_text_embedder
from paperwatch.pipeline.admission_filter import ADMIT_EVERYTHING, AdmissionFilter
from paperwatch.pipeline.screening.candidate_ranking import rank_candidates
from paperwatch.pipeline.screening.candidate_screening import CandidateScreeningOutcome, screen_candidates
from paperwatch.pipeline.screening.review_promotion import promote_screened_candidates
from paperwatch.pipeline.screening.title_only_notes import ReadableTextFinder, find_papers_with_extracted_text
from paperwatch.pipeline.screening.topic_screening_profiles import (
    TopicScreeningProfile,
    build_topic_screening_profiles,
)
from paperwatch.storage.promotion_exclusions import load_unpromotable_papers
from paperwatch.storage.screening_scores import load_promoted_or_queued_paper_ids
from paperwatch.storage.title_only_notes import load_noted_paper_ids_without_text


@dataclass
class ScreeningStageResult:
    report_lines: list[str] = field(default_factory=list)
    embedder_failure: ScreeningUnavailable | None = None  # candidates wait unscored; the caller reports it


@dataclass(frozen=True)
class ActiveTopicScores:
    """Every candidate's current scores for the topics that can be screened (topics without any relevance input
    have no profile), and the identity of the embedder whose vectors they were computed with."""

    topic_profiles: tuple[TopicScreeningProfile, ...]
    screening_outcome: CandidateScreeningOutcome
    embedder_identity: str

    @property
    def topic_ids(self) -> tuple[str, ...]:
        return tuple(profile.topic_id for profile in self.topic_profiles)


def score_active_topic_candidates(
    connection: sqlite3.Connection,
    topics: tuple[ActiveTopic, ...],
    screening_settings: ScreeningSettings,
    *,
    embedding_model_dir: Path,
    active_seed_paper_ids: frozenset[str],
    build_embedder: Callable[[], TextEmbedder] | None = None,
    report_progress: Callable[[str], None] | None = None,
) -> ActiveTopicScores:
    """Score every candidate (and every read paper) for `topics`, computing only missing or stale scores. The
    embedder is built only if something must be scored; `build_embedder` lets tests inject one with known vectors.
    `report_progress` receives the lines that announce and follow a long embedding step as it happens."""
    topic_profiles = build_topic_screening_profiles(
        connection, topics, screening_settings, configured_embedder_identity(screening_settings)
    )
    screening_outcome = (
        screen_candidates(
            connection,
            screening_settings,
            topic_profiles,
            active_seed_paper_ids=active_seed_paper_ids,
            build_embedder=build_embedder or (lambda: load_text_embedder(screening_settings, embedding_model_dir)),
            report_progress=report_progress,
        )
        if topic_profiles
        else CandidateScreeningOutcome()
    )
    return ActiveTopicScores(
        topic_profiles,
        screening_outcome,
        screening_outcome.embedder_identity or configured_embedder_identity(screening_settings),
    )


def run_screening_and_promotion(
    connection: sqlite3.Connection,
    topics: tuple[ActiveTopic, ...],
    screening_settings: ScreeningSettings,
    *,
    embedding_model_dir: Path,
    max_attempts_per_job: int,
    active_seed_paper_ids: frozenset[str],
    report_timezone: ZoneInfo,
    moment: datetime | None = None,
    build_embedder: Callable[[], TextEmbedder] | None = None,
    hold_new_readings_until: datetime | None = None,
    admission_filter: AdmissionFilter = ADMIT_EVERYTHING,
    triage_settings: TriageSettings | None = None,
    readable_text_finder: ReadableTextFinder = find_papers_with_extracted_text,
    report_progress: Callable[[str], None] | None = None,
    await_ratings: bool = False,
) -> ScreeningStageResult:
    """Score every candidate for `topics` and promote the best. By default the configured embedder is loaded from
    `embedding_model_dir`, and only if some candidate needs a (re)score. The daily limits count from midnight in
    `report_timezone`. `hold_new_readings_until` keeps the new
    readings from being claimed until `collect` has acquired their source text (paperwatch.storage.reading_queue).
    `admission_filter` keeps catalogued works of an excluded type or language out of the pools.
    `readable_text_finder` says which candidates without an abstract have a text to read (title_only_notes.py).
    `await_ratings`: a follow-up pass will promote from the ratings this run asks for (triage_promotion.py)."""
    stage_result = ScreeningStageResult()
    scores = score_active_topic_candidates(
        connection,
        topics,
        screening_settings,
        embedding_model_dir=embedding_model_dir,
        active_seed_paper_ids=active_seed_paper_ids,
        build_embedder=build_embedder,
        report_progress=report_progress,
    )
    if not scores.topic_profiles:
        stage_result.report_lines.append(
            "Screening: no topic has a question, phrases, or seeds yet; nothing is "
            "scored or promoted (see `paperwatch status`)"
        )
        return stage_result
    stage_result.report_lines.append(scores.screening_outcome.describe(len(scores.topic_profiles)))
    stage_result.embedder_failure = scores.screening_outcome.embedder_failure
    promotion_outcome = promote_screened_candidates(
        connection,
        screening_settings,
        scores.screening_outcome,
        scores.topic_ids,
        max_attempts_per_job=max_attempts_per_job,
        topic_profiles=scores.topic_profiles,
        embedder_identity=scores.embedder_identity,
        report_timezone=report_timezone,
        topic_priorities={topic.topic_id: topic.priority for topic in topics},
        moment=moment,
        hold_new_readings_until=hold_new_readings_until,
        active_seed_paper_ids=active_seed_paper_ids,
        admission_filter=admission_filter,
        triage_settings=triage_settings,
        readable_text_finder=readable_text_finder,
        await_ratings=await_ratings,
    )
    stage_result.report_lines.append(promotion_outcome.describe())
    if promotion_outcome.triage is not None:
        stage_result.report_lines.append(promotion_outcome.triage.describe())
    return stage_result


def rank_active_topic_pools(
    connection: sqlite3.Connection,
    topics: tuple[ActiveTopic, ...],
    screening_settings: ScreeningSettings,
    *,
    embedding_model_dir: Path,
    active_seed_paper_ids: frozenset[str],
    moment: datetime,
    admission_filter: AdmissionFilter = ADMIT_EVERYTHING,
    readable_text_finder: ReadableTextFinder = find_papers_with_extracted_text,
    with_triage_labels: bool = False,
    build_embedder: Callable[[], TextEmbedder] | None = None,
    report_progress: Callable[[str], None] | None = None,
) -> dict[str, list[str]] | None:
    """{topic id: its pool's paper ids, best fused score first}, ranked as promotion would rank now (the same pools:
    without promoted, queued and unpromotable papers, nor noted papers that still have nothing to read). Scores what
    is missing first; stores nothing else and promotes nothing. None when the embedder could not score (the screening
    stage reports that failure). `with_triage_labels`: as promotion passes it (abstract triage on).
    `report_progress`: as for score_active_topic_candidates (the scoring here may be the run's long embedding)."""
    scores = score_active_topic_candidates(
        connection,
        topics,
        screening_settings,
        embedding_model_dir=embedding_model_dir,
        active_seed_paper_ids=active_seed_paper_ids,
        build_embedder=build_embedder,
        report_progress=report_progress,
    )
    if scores.screening_outcome.embedder_failure is not None:
        return None
    if not scores.topic_profiles:
        return {}
    noted = load_noted_paper_ids_without_text(connection)
    taken = frozenset(load_promoted_or_queued_paper_ids(connection)) | (noted - readable_text_finder(connection, noted))
    unpromotable = load_unpromotable_papers(
        connection,
        active_seed_paper_ids,
        excluded_work_types=sorted(admission_filter.excluded_work_types),
        languages=sorted(admission_filter.languages),
    )
    ranking = rank_candidates(
        connection,
        screening_settings,
        scores.topic_profiles,
        scores.screening_outcome,
        active_topic_ids=scores.topic_ids,
        moment=moment,
        excluded_paper_ids=taken,
        unpromotable_paper_ids=frozenset(unpromotable),
        with_triage_labels=with_triage_labels,
    )
    return {
        topic_id: [
            paper_id
            for paper_id, _score in sorted(
                topic_ranking.fused_scores().items(),
                key=lambda paper_and_score: (-paper_and_score[1], paper_and_score[0]),
            )
        ]
        for topic_id, topic_ranking in ranking.topics.items()
    }
