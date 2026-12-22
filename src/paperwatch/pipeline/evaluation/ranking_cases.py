"""Three sources of ground truth for the ranking benchmark, each turned into RankingCases (the fourth, a person's own
grades, is operator_grades.py).

    graded corpus     papers with an intended grade per topic (paperwatch.core.graded_corpus), in a database that
                      holds the corpus
    held-out seeds    for each topic with enough seed papers, a few seeds are hidden and ranked among every stored
                      candidate by a profile built from the others; the hidden seeds are the relevant papers
    assessor ratings  the ratings the topic assessor gave after full readings, against the screening order of the
                      papers that were read

Each case's pool is scored and gathered once by the production ranking path and ranked again for every configuration
(ranking_benchmark), so a run costs one screening pass per topic and fold. The screening writes its scores into the connection it is given: pass a scratch
database or an in-memory copy, never the user's database (see paperwatch.app.ranking_evaluation).
"""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from paperwatch.config import ScreeningSettings
from paperwatch.core.clock import utc_now
from paperwatch.core.graded_corpus import GradedCorpus
from paperwatch.core.plurals import count_noun
from paperwatch.core.topic_records import ActiveTopic
from paperwatch.models.text_embedders import TextEmbedder
from paperwatch.pipeline.evaluation.ranking_benchmark import RankingCase
from paperwatch.pipeline.evaluation.ranking_scoring_adapter import (
    load_topic_seed_paper_ids,
    profile_without_seeds,
    score_topic_pools,
    stored_signal_pools,
    topic_profiles_for,
)
from paperwatch.storage.evaluation_queries import load_reviewed_paper_topic_scores
from paperwatch.topics.research_profile import load_active_seed_library_paper_ids

DEFAULT_FOLD_COUNT = 4
MINIMUM_SEEDS_FOR_HELD_OUT = 4  # a fold hides one seed at least and leaves the three the closest-seed mean uses
MINIMUM_RATED_PAPERS = 10  # papers of one topic with an assessor rating before their order says anything


@dataclass(frozen=True)
class CaseSet:
    """The cases of one label source, the topics that could not be measured and why, and notes for the reader."""

    cases: tuple[RankingCase, ...]
    skipped_topics: tuple[tuple[str, str], ...] = ()
    notes: tuple[str, ...] = ()


def build_seed_folds(seed_ids: Sequence[str], fold_count: int) -> tuple[tuple[str, ...], ...]:
    """Split the seeds into `fold_count` disjoint folds (fewer when there are fewer seeds). The split depends only on
    the seed ids: they are put in the order of their hashes and dealt out in turn, so the same seeds always give the
    same folds, whatever order they are listed in, and no seed is in two folds."""
    if fold_count < 2:
        raise ValueError("a held-out run needs at least two folds")
    unique_seed_ids = sorted(set(seed_ids), key=lambda seed_id: (hashlib.sha256(seed_id.encode()).hexdigest(), seed_id))
    effective_fold_count = min(fold_count, len(unique_seed_ids))
    return tuple(tuple(unique_seed_ids[index::effective_fold_count]) for index in range(effective_fold_count))


def build_corpus_cases(
    connection: sqlite3.Connection,
    corpus: GradedCorpus,
    paper_id_by_corpus_id: Mapping[str, str],
    topic_id_by_key: Mapping[str, str],
    topics: tuple[ActiveTopic, ...],
    screening_settings: ScreeningSettings,
    build_embedder: Callable[[], TextEmbedder],
) -> CaseSet:
    """One case per corpus topic: every corpus paper that is not a seed, graded by the corpus. `connection` must hold
    the loaded corpus (`paper_id_by_corpus_id` and `topic_id_by_key` say where each paper and topic ended up);
    screening writes its scores there."""
    pools = score_topic_pools(
        connection,
        screening_settings,
        topic_profiles_for(connection, topics, screening_settings),
        active_seed_paper_ids=load_active_seed_library_paper_ids(connection, topics),
        build_embedder=build_embedder,
        moment=utc_now(),
    )
    corpus_id_by_paper_id = {paper_id: corpus_id for corpus_id, paper_id in paper_id_by_corpus_id.items()}
    cases = []
    skipped = []
    for corpus_topic in corpus.topics:
        pool = pools.get(topic_id_by_key[corpus_topic.topic_key])
        if pool is None or not pool.paper_ids:
            skipped.append((corpus_topic.topic_key, "no paper could be scored for the topic"))
            continue
        cases.append(
            RankingCase(
                topic_key=corpus_topic.topic_key,
                case_label="all papers",
                pool=pool,
                grades={
                    paper_id: float(corpus.paper(corpus_id_by_paper_id[paper_id]).grade_for(corpus_topic.topic_key))
                    for paper_id in pool.paper_ids
                },
                stable_names={paper_id: corpus_id_by_paper_id[paper_id] for paper_id in pool.paper_ids},
            )
        )
    return CaseSet(tuple(cases), tuple(skipped))


def build_held_out_seed_cases(
    connection: sqlite3.Connection,
    topics: tuple[ActiveTopic, ...],
    screening_settings: ScreeningSettings,
    build_embedder: Callable[[], TextEmbedder],
    *,
    fold_count: int = DEFAULT_FOLD_COUNT,
) -> CaseSet:
    """One case per fold of each topic with at least MINIMUM_SEEDS_FOR_HELD_OUT seeds. In a fold the topic's profile
    lacks the hidden seeds (their text enters neither the seed similarity nor the fingerprint), the pool is every
    stored candidate plus the hidden seeds, and the hidden seeds are the only relevant papers. Screening writes its
    scores into `connection`: give it an in-memory copy."""
    profile_by_topic_id = {
        profile.topic_id: profile for profile in topic_profiles_for(connection, topics, screening_settings)
    }
    moment = utc_now()
    all_seed_paper_ids = load_active_seed_library_paper_ids(connection, topics)
    cases: list[RankingCase] = []
    skipped: list[tuple[str, str]] = []
    for topic in topics:
        profile = profile_by_topic_id.get(topic.topic_id)
        if profile is None:
            skipped.append((topic.topic_key, "the topic has no relevance input"))
            continue
        paper_id_by_seed_id = load_topic_seed_paper_ids(connection, topic)
        if len(paper_id_by_seed_id) < MINIMUM_SEEDS_FOR_HELD_OUT:
            skipped.append(
                (
                    topic.topic_key,
                    f"{count_noun(len(paper_id_by_seed_id), 'seed paper')}; at least {MINIMUM_SEEDS_FOR_HELD_OUT} needed",
                )
            )
            continue
        folds = build_seed_folds(sorted(paper_id_by_seed_id), fold_count)
        for fold_index, hidden_seed_ids in enumerate(folds, start=1):
            hidden_paper_ids = {paper_id_by_seed_id[seed_id] for seed_id in hidden_seed_ids}
            pool = score_topic_pools(
                connection,
                screening_settings,
                (profile_without_seeds(profile, frozenset(hidden_seed_ids)),),
                active_seed_paper_ids=all_seed_paper_ids - hidden_paper_ids,
                build_embedder=build_embedder,
                moment=moment,
            ).get(topic.topic_id)
            grades = {paper_id: 1.0 for paper_id in hidden_paper_ids if pool is not None and paper_id in pool.paper_ids}
            if pool is None or not grades:
                skipped.append((topic.topic_key, f"fold {fold_index}: no hidden seed is a rankable candidate"))
                continue
            cases.append(
                RankingCase(
                    topic_key=topic.topic_key,
                    case_label=f"fold {fold_index} of {len(folds)}",
                    pool=pool,
                    grades=grades,
                    stable_names={paper_id: paper_id for paper_id in pool.paper_ids},
                )
            )
    notes = (
        (
            "Every stored paper that is not a hidden seed counts as not relevant, though some of them are relevant: "
            "the numbers are lower than the ranker's true quality and are meant for comparing configurations."
        ),
    )
    return CaseSet(tuple(cases), tuple(skipped), notes)


def build_assessor_rating_cases(
    connection: sqlite3.Connection, topics: tuple[ActiveTopic, ...], screening_settings: ScreeningSettings
) -> CaseSet:
    """One case per topic: the papers that were read, graded by the topic assessor's rating (0-100), against the order
    the ranker gives them from their stored screening signals. Reads only; no screening runs. The learned fusion is
    not fitted here (its labels would include these very ratings), so its row equals the weighted one."""
    topic_key_by_id = {topic.topic_id: topic.topic_key for topic in topics}
    ratings_by_topic_id: dict[str, dict[str, float]] = {}
    for reviewed in load_reviewed_paper_topic_scores(connection):
        if reviewed.topic_id in topic_key_by_id:
            ratings_by_topic_id.setdefault(reviewed.topic_id, {})[reviewed.paper_id] = float(reviewed.topic_score)
    measurable = {
        topic_id: set(ratings)
        for topic_id, ratings in ratings_by_topic_id.items()
        if len(ratings) >= MINIMUM_RATED_PAPERS
    }
    pools = (
        stored_signal_pools(connection, screening_settings, topics, measurable, moment=utc_now()) if measurable else {}
    )
    cases: list[RankingCase] = []
    skipped: list[tuple[str, str]] = []
    for topic in topics:
        ratings = ratings_by_topic_id.get(topic.topic_id, {})
        pool = pools.get(topic.topic_id)
        if len(ratings) < MINIMUM_RATED_PAPERS or pool is None:
            skipped.append(
                (topic.topic_key, f"{count_noun(len(ratings), 'rated paper')}; at least {MINIMUM_RATED_PAPERS} needed")
            )
            continue
        cases.append(
            RankingCase(
                topic_key=topic.topic_key,
                case_label="read papers",
                pool=pool,
                grades={paper_id: rating for paper_id, rating in ratings.items() if paper_id in pool.paper_ids},
                stable_names={paper_id: paper_id for paper_id in pool.paper_ids},
            )
        )
    notes = (
        (
            "Only papers that were read have a rating, and they were read because the screening ranked them high: "
            "the numbers say whether the order inside that shortlist agrees with the assessor, not whether "
            "screening finds the good papers."
        ),
    )
    return CaseSet(tuple(cases), tuple(skipped), notes)
