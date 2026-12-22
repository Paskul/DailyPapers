"""Run the ranking benchmark on each source of ground truth, and keep its runs.

    evaluate_graded_corpus   loads a graded corpus into a scratch database and measures the ranker against its grades
    evaluate_held_out_seeds  measures the ranker on the user's own database, on a private in-memory copy of it: the
                             held-out seeds, and the assessor's ratings of the papers that were read
    evaluate_operator_grades measures the stored ranking of that database against a person's yes/no grades (a filled-in
                             label sheet); no screening runs, so it only reads
    record_ranking_result    appends a result to the database's stored runs (the only write)

The user's database is only read: screening writes its scores into the scratch database or the in-memory copy, which
are discarded. Nothing here reaches the network, and no model server is needed (only the embedder the settings name).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from paperwatch.app.corpus_loading import load_corpus_into_database
from paperwatch.config import ScreeningSettings
from paperwatch.core.clock import utc_now_timestamp
from paperwatch.core.graded_corpus import GradedCorpus, load_graded_corpus
from paperwatch.core.identifiers import RANKING_EVALUATION_RUN_ID_PREFIX, new_internal_id
from paperwatch.models.text_embedders import TextEmbedder, configured_embedder_identity, load_text_embedder
from paperwatch.pipeline.evaluation.label_sheet import LabelSheet
from paperwatch.pipeline.evaluation.operator_grades import OperatorGrades, build_operator_grade_cases
from paperwatch.pipeline.evaluation.ranking_benchmark import (
    BenchmarkResult,
    RankingCase,
    read_stored_mean_metrics,
    run_ranking_benchmark,
)
from paperwatch.pipeline.evaluation.ranking_cases import (
    DEFAULT_FOLD_COUNT,
    CaseSet,
    build_assessor_rating_cases,
    build_corpus_cases,
    build_held_out_seed_cases,
)
from paperwatch.pipeline.evaluation.ranking_configurations import build_ranking_configurations
from paperwatch.pipeline.evaluation.ranking_metrics import DEFAULT_CUTOFFS
from paperwatch.storage.database import initialize_database, open_initialized_database, write_transaction
from paperwatch.storage.in_memory_copy import copy_database_into_memory
from paperwatch.storage.ranking_evaluation_store import (
    StoredRankingRun,
    insert_ranking_evaluation_run,
    load_latest_comparable_run,
)
from paperwatch.topics.active_topics import load_active_topics

LABEL_SOURCE_GRADED_CORPUS = "graded_corpus"
LABEL_SOURCE_HELD_OUT_SEEDS = "held_out_seeds"
LABEL_SOURCE_ASSESSOR_RATINGS = "assessor_ratings"
LABEL_SOURCE_OPERATOR_GRADES = "operator_grades"
CORPUS_RELEVANCE_THRESHOLD = 3.0  # grades 3 and 4 of the corpus's 0-4 scale: "highly relevant"
HELD_OUT_RELEVANCE_THRESHOLD = 1.0  # a hidden seed has grade 1, everything else 0
WOULD_READ_THRESHOLD = 1.0  # a person's yes has grade 1, a no 0
SCRATCH_DATABASE_NAME = "ranking-evaluation.sqlite3"


@dataclass(frozen=True)
class RankingEvaluationOptions:
    cutoffs: tuple[int, ...] = DEFAULT_CUTOFFS
    fusion_modes: tuple[str, ...] = ()  # empty: every mode the ranker offers
    fold_count: int = DEFAULT_FOLD_COUNT
    oracle_triage: bool = False  # add the triage:oracle row (ranking_configurations.py)


@dataclass(frozen=True)
class PreviousRun:
    """The stored run a new result is compared with."""

    run_at: str
    settings_fingerprint: str
    mean_metrics_by_configuration: dict[str, dict[str, float]]


def _embedder_builder(screening_settings: ScreeningSettings, embedding_model_dir: Path) -> Callable[[], TextEmbedder]:
    """Builds the configured embedder once, however many configurations and folds ask for it."""
    built: list[TextEmbedder] = []

    def build_embedder() -> TextEmbedder:
        if not built:
            built.append(load_text_embedder(screening_settings, embedding_model_dir))
        return built[0]

    return build_embedder


def evaluate_graded_corpus(
    screening_settings: ScreeningSettings,
    embedding_model_dir: Path,
    options: RankingEvaluationOptions = RankingEvaluationOptions(),
    *,
    corpus: GradedCorpus | None = None,
    build_embedder: Callable[[], TextEmbedder] | None = None,
) -> BenchmarkResult:
    """Measure every configuration on `corpus` (default: the bundled one), loaded into a scratch database that is
    deleted afterwards. `build_embedder` replaces the configured embedder (tests)."""
    graded_corpus = corpus if corpus is not None else load_graded_corpus()
    configurations = build_ranking_configurations(
        screening_settings, options.fusion_modes, oracle_triage=options.oracle_triage
    )
    with tempfile.TemporaryDirectory(prefix="paperwatch-ranking-") as scratch_dir:
        scratch_path = Path(scratch_dir) / SCRATCH_DATABASE_NAME
        initialize_database(scratch_path)
        scratch_connection = open_initialized_database(scratch_path)
        try:
            loaded_corpus = load_corpus_into_database(scratch_connection, graded_corpus)
            case_set = build_corpus_cases(
                scratch_connection,
                graded_corpus,
                loaded_corpus.paper_id_by_corpus_id,
                loaded_corpus.topic_id_by_key,
                load_active_topics(scratch_connection),
                screening_settings,
                build_embedder or _embedder_builder(screening_settings, embedding_model_dir),
            )
        finally:
            scratch_connection.close()
    return run_ranking_benchmark(
        case_set.cases,
        screening_settings,
        configurations,
        label_source=LABEL_SOURCE_GRADED_CORPUS,
        label_source_detail=graded_corpus.sha256,
        embedder_identity=configured_embedder_identity(screening_settings),
        cutoffs=options.cutoffs,
        relevance_threshold=CORPUS_RELEVANCE_THRESHOLD,
        notes=case_set.notes,
        skipped_topics=case_set.skipped_topics,
    )


def evaluate_held_out_seeds(
    source_connection: sqlite3.Connection,
    screening_settings: ScreeningSettings,
    embedding_model_dir: Path,
    minimum_reading_priority: int,
    options: RankingEvaluationOptions = RankingEvaluationOptions(),
    *,
    build_embedder: Callable[[], TextEmbedder] | None = None,
) -> list[BenchmarkResult]:
    """The held-out-seed result and, when enough papers were read, the assessor-rating result, in that order (a source
    that cannot be measured yields no result). `source_connection` is only read: all scoring happens on an in-memory
    copy. `minimum_reading_priority` is the assessor rating from which a read paper counts as relevant."""
    configurations = build_ranking_configurations(
        screening_settings, options.fusion_modes, oracle_triage=options.oracle_triage
    )
    embedder_identity = configured_embedder_identity(screening_settings)
    scratch_connection = copy_database_into_memory(source_connection)
    try:
        topics = load_active_topics(scratch_connection)
        case_sets: list[tuple[str, str, float, CaseSet]] = [
            (
                LABEL_SOURCE_HELD_OUT_SEEDS,
                f"folds={options.fold_count}",
                HELD_OUT_RELEVANCE_THRESHOLD,
                build_held_out_seed_cases(
                    scratch_connection,
                    topics,
                    screening_settings,
                    build_embedder or _embedder_builder(screening_settings, embedding_model_dir),
                    fold_count=options.fold_count,
                ),
            ),
            (
                LABEL_SOURCE_ASSESSOR_RATINGS,
                f"threshold={minimum_reading_priority}",
                float(minimum_reading_priority),
                build_assessor_rating_cases(scratch_connection, topics, screening_settings),
            ),
        ]
    finally:
        scratch_connection.close()
    results = []
    for label_source, label_source_detail, relevance_threshold, case_set in case_sets:
        if not any(any(grade >= relevance_threshold > 0 for grade in case.grades.values()) for case in case_set.cases):
            continue
        results.append(
            run_ranking_benchmark(
                case_set.cases,
                screening_settings,
                configurations,
                label_source=label_source,
                label_source_detail=label_source_detail,
                embedder_identity=embedder_identity,
                cutoffs=options.cutoffs,
                relevance_threshold=relevance_threshold,
                notes=case_set.notes,
                skipped_topics=case_set.skipped_topics,
            )
        )
    return results


def evaluate_operator_grades(
    connection: sqlite3.Connection,
    screening_settings: ScreeningSettings,
    label_sheet: LabelSheet,
    options: RankingEvaluationOptions = RankingEvaluationOptions(),
    *,
    with_triage_labels: bool = False,
) -> tuple[OperatorGrades, BenchmarkResult | None]:
    """What the sheet's grades are, and every configuration measured against them (None when no topic has both a yes
    and a no). `connection` is only read. `with_triage_labels`: abstract triage is on, so its ratings are labels of the
    learned fusion here as in promotion; the grades never are."""
    configurations = build_ranking_configurations(screening_settings, options.fusion_modes)
    grades, case_set = build_operator_grade_cases(
        connection,
        load_active_topics(connection),
        screening_settings,
        label_sheet,
        with_triage_labels=with_triage_labels,
    )
    if not case_set.cases:
        return grades, None
    return grades, run_ranking_benchmark(
        case_set.cases,
        screening_settings,
        configurations,
        label_source=LABEL_SOURCE_OPERATOR_GRADES,
        label_source_detail=f"grades={_hash_of_grades(case_set.cases)}",
        embedder_identity=configured_embedder_identity(screening_settings),
        cutoffs=options.cutoffs,
        relevance_threshold=WOULD_READ_THRESHOLD,
        notes=case_set.notes,
        skipped_topics=case_set.skipped_topics,
    )


def _hash_of_grades(cases: Sequence[RankingCase]) -> str:
    """Names the measured grades: the next run is compared with this one only when it measures the same ones."""
    measured = sorted((case.topic_key, paper_id, grade) for case in cases for paper_id, grade in case.grades.items())
    return hashlib.sha256(json.dumps(measured).encode("utf-8")).hexdigest()[:16]


def record_ranking_result(connection: sqlite3.Connection, result: BenchmarkResult) -> str:
    """Append the result to the stored runs of `connection` and return the run id. This is the evaluation's only
    write to a database the user owns."""
    run_id = new_internal_id(RANKING_EVALUATION_RUN_ID_PREFIX)
    stored_run = StoredRankingRun(
        run_id=run_id,
        run_at=utc_now_timestamp(),
        label_source=result.label_source,
        label_source_detail=result.label_source_detail,
        embedder_identity=result.embedder_identity,
        settings_fingerprint=result.settings_fingerprint,
        cutoffs_json=json.dumps(list(result.cutoffs)),
        relevance_threshold=result.relevance_threshold,
        topic_count=len(result.topics_evaluated),
        result_json=json.dumps(result.to_json_dict(), sort_keys=True),
    )
    with write_transaction(connection):
        insert_ranking_evaluation_run(connection, stored_run, result.mean_metrics_by_configuration())
    return run_id


def load_previous_run(connection: sqlite3.Connection, result: BenchmarkResult) -> PreviousRun | None:
    """The newest stored run on the same labels and embedder as `result` (call before recording `result`)."""
    stored_run = load_latest_comparable_run(
        connection, result.label_source, result.label_source_detail, result.embedder_identity
    )
    if stored_run is None:
        return None
    return PreviousRun(
        run_at=stored_run.run_at,
        settings_fingerprint=stored_run.settings_fingerprint,
        mean_metrics_by_configuration=read_stored_mean_metrics(stored_run.result_json),
    )
