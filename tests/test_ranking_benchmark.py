"""The ranking benchmark: configurations found in the code, folds without leaks, ties without bias, the stored runs,
the guarantee that a user's database is only read, and the report."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from conftest import open_test_database

from paperwatch.app.corpus_loading import load_corpus_into_database
from paperwatch.app.ranking_evaluation import (
    LABEL_SOURCE_ASSESSOR_RATINGS,
    LABEL_SOURCE_GRADED_CORPUS,
    LABEL_SOURCE_HELD_OUT_SEEDS,
    RankingEvaluationOptions,
    evaluate_graded_corpus,
    evaluate_held_out_seeds,
    load_previous_run,
    record_ranking_result,
)
from paperwatch.config import ScreeningSettings
from paperwatch.core.errors import ConfigurationError
from paperwatch.core.graded_corpus import load_graded_corpus
from paperwatch.core.ranking_signals import FUSION_MODES, RANKING_SIGNALS
from paperwatch.models.text_embedders import HashingTestEmbedder
from paperwatch.pipeline.evaluation import ranking_cases as ranking_cases_module
from paperwatch.pipeline.evaluation.ranking_benchmark import (
    BenchmarkResult,
    RankingCase,
    rank_case,
    run_ranking_benchmark,
)
from paperwatch.pipeline.evaluation.ranking_cases import build_seed_folds
from paperwatch.pipeline.evaluation.ranking_configurations import (
    CONFIGURED_RANKER_NAME,
    DIVERSITY_PROBE,
    ConfigurationKind,
    RankingConfiguration,
    build_ranking_configurations,
    signal_weight_settings,
)
from paperwatch.pipeline.evaluation.ranking_report import format_ranking_report, printable
from paperwatch.pipeline.evaluation.ranking_scoring_adapter import (
    RankablePool,
    load_topic_seed_paper_ids,
    order_pool,
    pool_from_signals,
    profile_without_seeds,
    score_topic_pools,
)
from paperwatch.pipeline.screening.candidate_screening import screen_candidates
from paperwatch.pipeline.screening.screening_score import ScreeningSignals
from paperwatch.pipeline.screening.topic_screening_profiles import ScreeningSeed, TopicScreeningProfile
from paperwatch.storage.read_only_database import open_read_only_database

HASHING_SETTINGS = replace(ScreeningSettings(), embedding_backend="hashing")
UNUSED_MODEL_DIR = Path("/nonexistent-model-dir")


def _with(settings: ScreeningSettings, overrides: dict[str, float]) -> ScreeningSettings:
    return replace(settings, **overrides)  # type: ignore[arg-type]


def _hashing_embedder() -> HashingTestEmbedder:
    return HashingTestEmbedder()


# --------------------------------------------------------------------------------------------------------------------
# Configurations are found in the code, not listed in the benchmark
# --------------------------------------------------------------------------------------------------------------------


def test_the_signals_are_the_rankers_own_list_each_with_the_setting_of_its_weight() -> None:
    weight_settings = signal_weight_settings()
    assert list(weight_settings) == [signal.value for signal in RANKING_SIGNALS]
    settings_fields = {settings_field.name for settings_field in dataclasses.fields(ScreeningSettings)}
    assert set(weight_settings.values()) <= settings_fields
    assert len(set(weight_settings.values())) == len(RANKING_SIGNALS)


def test_the_configurations_are_every_fusion_with_and_without_diversity_each_signal_alone_and_left_out() -> None:
    settings = _with(HASHING_SETTINGS, {setting: 0.1 for setting in signal_weight_settings().values()})
    configurations = build_ranking_configurations(settings)
    names = [configuration.name for configuration in configurations]
    assert names[0] == CONFIGURED_RANKER_NAME and configurations[0].apply_to(settings) == settings
    for mode in FUSION_MODES:
        off = next(c for c in configurations if c.name == f"fusion:{mode}")
        on = next(c for c in configurations if c.name == f"fusion:{mode}+diversity")
        assert (off.apply_to(settings).fusion, off.apply_to(settings).diversity) == (mode, 0.0)
        assert (on.apply_to(settings).fusion, on.apply_to(settings).diversity) == (
            mode,
            settings.diversity or DIVERSITY_PROBE,
        )
    weight_settings = signal_weight_settings()
    signals = list(weight_settings)
    assert {f"only:{signal}" for signal in signals} <= set(names)
    assert {f"without:{signal}" for signal in signals} <= set(names)
    only_first = next(configuration for configuration in configurations if configuration.name == f"only:{signals[0]}")
    applied = only_first.apply_to(settings)
    assert getattr(applied, weight_settings[signals[0]]) == 1.0
    assert all(getattr(applied, weight_settings[other]) == 0.0 for other in signals[1:])
    without_first = next(c for c in configurations if c.name == f"without:{signals[0]}")
    assert getattr(without_first.apply_to(settings), weight_settings[signals[0]]) == 0.0
    assert {c.kind for c in configurations} == set(ConfigurationKind) - {ConfigurationKind.ORACLE_TRIAGE}
    with_oracle = build_ranking_configurations(settings, oracle_triage=True)
    assert {c.kind for c in with_oracle} == set(ConfigurationKind)  # the triage:oracle row only when asked for


def test_with_diversity_off_the_diversity_rows_probe_a_fixed_level() -> None:
    settings = replace(HASHING_SETTINGS, diversity=0.0)
    on_rows = [c for c in build_ranking_configurations(settings) if c.name.endswith("+diversity")]
    assert len(on_rows) == len(FUSION_MODES)
    assert {c.apply_to(settings).diversity for c in on_rows} == {DIVERSITY_PROBE}


def test_a_signal_with_weight_zero_has_no_left_out_row_and_a_lone_signal_has_none_either() -> None:
    weight_settings = signal_weight_settings()
    first, second = list(weight_settings)[:2]
    settings = _with(HASHING_SETTINGS, {weight_settings[second]: 0.0})
    names = {configuration.name for configuration in build_ranking_configurations(settings)}
    assert f"without:{second}" not in names and f"without:{first}" in names
    only_one = _with(HASHING_SETTINGS, {setting: 0.0 for setting in weight_settings.values()})
    only_one = _with(only_one, {weight_settings[first]: 1.0})
    assert not any(name.startswith("without:") for name in {c.name for c in build_ranking_configurations(only_one)})


def test_the_fusion_rows_can_be_limited_and_an_unknown_mode_is_refused_with_a_hint() -> None:
    chosen = FUSION_MODES[-1].value
    names = [c.name for c in build_ranking_configurations(HASHING_SETTINGS, [chosen])]
    assert [name for name in names if name.startswith("fusion:")] == [f"fusion:{chosen}", f"fusion:{chosen}+diversity"]
    with pytest.raises(ConfigurationError, match="unknown fusion mode 'nope'") as raised:
        build_ranking_configurations(HASHING_SETTINGS, ["nope"])
    assert all(mode.value in (raised.value.operator_hint or "") for mode in FUSION_MODES)


# --------------------------------------------------------------------------------------------------------------------
# Folds and the held-out profile
# --------------------------------------------------------------------------------------------------------------------


def test_folds_are_disjoint_cover_every_seed_and_differ_in_size_by_at_most_one() -> None:
    seed_ids = [f"seed-{number}" for number in range(11)]
    folds = build_seed_folds(seed_ids, 4)
    assert len(folds) == 4
    flattened = [seed_id for fold in folds for seed_id in fold]
    assert sorted(flattened) == sorted(seed_ids)
    assert max(map(len, folds)) - min(map(len, folds)) <= 1


def test_folds_depend_only_on_the_seed_ids_not_on_their_order() -> None:
    seed_ids = [f"seed-{number}" for number in range(9)]
    assert build_seed_folds(seed_ids, 3) == build_seed_folds(list(reversed(seed_ids)), 3)
    assert build_seed_folds(seed_ids, 3) == build_seed_folds(seed_ids, 3)


def test_there_are_never_more_folds_than_seeds_and_a_single_fold_is_refused() -> None:
    assert len(build_seed_folds(["a", "b", "c"], 10)) == 3
    with pytest.raises(ValueError, match="at least two folds"):
        build_seed_folds(["a", "b", "c"], 1)


def _profile(seed_ids: tuple[str, ...]) -> TopicScreeningProfile:
    return TopicScreeningProfile(
        topic_id="tpc_1",
        question_text="a question",
        seeds=tuple(ScreeningSeed(seed_id, f"text of {seed_id}", False) for seed_id in seed_ids),
        approved_phrases=("a phrase",),
        screening_fingerprint="original-fingerprint",
        relevance_sha256="relevance",
    )


def test_a_held_out_profile_has_neither_the_hidden_seeds_nor_a_fingerprint_that_could_reuse_their_scores() -> None:
    profile = _profile(("s1", "s2", "s3", "s4"))
    hiding_one = profile_without_seeds(profile, frozenset({"s1"}))
    hiding_two = profile_without_seeds(profile, frozenset({"s2"}))
    assert hiding_one.seed_ids == ("s2", "s3", "s4")
    assert hiding_one.question_text == profile.question_text and hiding_one.approved_phrases == profile.approved_phrases
    assert len({profile.screening_fingerprint, hiding_one.screening_fingerprint, hiding_two.screening_fingerprint}) == 3


def _corpus_database(tmp_path: Path, name: str = "paperwatch.sqlite3") -> sqlite3.Connection:
    connection = open_test_database(tmp_path / "state" / name)
    load_corpus_into_database(connection, load_graded_corpus())
    return connection


def test_a_hidden_seed_never_reaches_the_profile_it_is_ranked_by(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from paperwatch.topics.active_topics import load_active_topics

    connection = _corpus_database(tmp_path)
    seen_profiles: list[tuple[TopicScreeningProfile, frozenset[str]]] = []

    def recording_score(connection_, settings, topic_profiles, *, active_seed_paper_ids, build_embedder, moment):
        seen_profiles.extend((profile, active_seed_paper_ids) for profile in topic_profiles)
        return score_topic_pools(
            connection_,
            settings,
            topic_profiles,
            active_seed_paper_ids=active_seed_paper_ids,
            build_embedder=build_embedder,
            moment=moment,
        )

    monkeypatch.setattr(ranking_cases_module, "score_topic_pools", recording_score)
    case_set = ranking_cases_module.build_held_out_seed_cases(
        connection, load_active_topics(connection), HASHING_SETTINGS, _hashing_embedder, fold_count=4
    )
    assert len(case_set.cases) == 12  # three topics, four folds each
    assert len(seen_profiles) == 12
    for case, (profile, active_seed_paper_ids) in zip(case_set.cases, seen_profiles):
        hidden_paper_ids = {paper_id for paper_id, grade in case.grades.items() if grade > 0}
        assert len(hidden_paper_ids) == 1 and len(profile.seeds) == 3
        assert hidden_paper_ids.isdisjoint(active_seed_paper_ids)  # it is a candidate in this fold, so it is ranked
        assert hidden_paper_ids <= set(case.pool.paper_ids)
        for hidden_paper_id in hidden_paper_ids:
            hidden_title = connection.execute(
                "SELECT title FROM paper_editions WHERE paper_id = ?", (hidden_paper_id,)
            ).fetchone()[0]
            assert not any(hidden_title in seed.document_text for seed in profile.seeds)
    # Every seed of a topic is hidden in exactly one fold.
    for topic_key in {case.topic_key for case in case_set.cases}:
        hidden = [paper_id for case in case_set.cases if case.topic_key == topic_key for paper_id in case.grades]
        assert len(hidden) == len(set(hidden)) == 4
    connection.close()


def test_a_hidden_seed_is_not_among_the_closest_seeds_of_its_own_score(tmp_path: Path) -> None:
    from paperwatch.topics.active_topics import load_active_topics

    connection = _corpus_database(tmp_path)
    topics = load_active_topics(connection)
    case_set = ranking_cases_module.build_held_out_seed_cases(
        connection, topics, HASHING_SETTINGS, _hashing_embedder, fold_count=4
    )
    last_fold_of_topic = {case.topic_key: case for case in case_set.cases}
    for topic in topics:
        case = last_fold_of_topic[topic.topic_key]
        (hidden_paper_id,) = [paper_id for paper_id, grade in case.grades.items() if grade > 0]
        stored = connection.execute(
            "SELECT closest_seed_ids_json FROM candidate_topic_scores WHERE paper_id = ? AND topic_id = ?",
            (hidden_paper_id, topic.topic_id),
        ).fetchone()
        closest_seed_ids = json.loads(stored["closest_seed_ids_json"])
        assert len(closest_seed_ids) == 3
        seed_paper_ids = load_topic_seed_paper_ids(connection, topic)
        hidden_seed_id = next(seed_id for seed_id, paper_id in seed_paper_ids.items() if paper_id == hidden_paper_id)
        assert hidden_seed_id not in closest_seed_ids
    connection.close()


# --------------------------------------------------------------------------------------------------------------------
# The arithmetic of the benchmark
# --------------------------------------------------------------------------------------------------------------------


def _benchmark(
    cases: list[RankingCase],
    settings: ScreeningSettings,
    configurations: tuple[RankingConfiguration, ...],
    cutoffs: tuple[int, ...] = (1,),
) -> BenchmarkResult:
    return run_ranking_benchmark(
        cases,
        settings,
        configurations,
        label_source="test",
        label_source_detail="",
        embedder_identity="test",
        cutoffs=cutoffs,
        relevance_threshold=1.0,
    )


def _case_with_signals(
    question_values: dict[str, float], grades: dict[str, float], topic_key: str = "t"
) -> RankingCase:
    return RankingCase(
        topic_key=topic_key,
        case_label="all",
        pool=pool_from_signals(
            {paper_id: ScreeningSignals(value, 0.5, None) for paper_id, value in question_values.items()}
        ),
        grades=grades,
        stable_names={paper_id: paper_id for paper_id in question_values},
    )


def test_a_signal_that_orders_the_pool_perfectly_beats_one_that_orders_it_backwards() -> None:
    papers = [f"p{number}" for number in range(10)]
    good_case = _case_with_signals(
        {paper_id: 1.0 - number / 10 for number, paper_id in enumerate(papers)}, {"p0": 4.0, "p1": 3.0, "p2": 1.0}
    )
    backwards_case = _case_with_signals(
        {paper_id: number / 10 for number, paper_id in enumerate(papers)}, {"p0": 4.0, "p1": 3.0, "p2": 1.0}
    )
    settings = replace(HASHING_SETTINGS, seed_similarity_weight=0.0, phrase_match_weight=0.0)
    configurations = build_ranking_configurations(settings)[:1]
    good = _benchmark([good_case], settings, configurations, cutoffs=(3,))
    backwards = _benchmark([backwards_case], settings, configurations, cutoffs=(3,))
    assert good.configurations[0].mean.ndcg[3] == pytest.approx(1.0)
    assert good.configurations[0].mean.reciprocal_rank == 1.0
    assert backwards.configurations[0].mean.ndcg[3] < 0.1
    assert backwards.configurations[0].mean.recall[3] == 0.0


def test_ties_are_broken_by_a_hash_of_the_stable_name_not_by_the_order_papers_were_stored() -> None:
    values = {"a": 0.5, "b": 0.5, "c": 0.5, "d": 0.5}
    forward = _case_with_signals(values, {"a": 1.0})
    reverse = _case_with_signals(dict(reversed(list(values.items()))), {"a": 1.0})
    assert rank_case(forward, HASHING_SETTINGS, diverse_prefix_length=4) == rank_case(
        reverse, HASHING_SETTINGS, diverse_prefix_length=4
    )
    expected = sorted(values, key=lambda name: hashlib.sha256(name.encode()).hexdigest())
    assert rank_case(forward, HASHING_SETTINGS, diverse_prefix_length=4) == expected


def test_a_paper_that_no_signal_can_score_is_ranked_after_every_scored_paper() -> None:
    case = RankingCase(
        topic_key="t",
        case_label="all",
        pool=pool_from_signals(
            {"scored": ScreeningSignals(0.01, None, None), "unscored": ScreeningSignals(None, None, None)}
        ),
        grades={"scored": 1.0},
        stable_names={"scored": "scored", "unscored": "unscored"},
    )
    assert rank_case(case, HASHING_SETTINGS, diverse_prefix_length=2) == ["scored", "unscored"]


def test_a_topic_without_a_relevant_paper_is_reported_as_skipped_not_averaged_in() -> None:
    measurable = _case_with_signals({"a": 0.9, "b": 0.1}, {"a": 1.0}, topic_key="has-answers")
    hopeless = _case_with_signals({"a": 0.9, "b": 0.1}, {}, topic_key="has-none")
    configurations = build_ranking_configurations(HASHING_SETTINGS)[:1]
    result = run_ranking_benchmark(
        [measurable, hopeless],
        HASHING_SETTINGS,
        configurations,
        label_source="test",
        label_source_detail="",
        embedder_identity="test",
        cutoffs=(1,),
        relevance_threshold=1.0,
    )
    assert result.topics_evaluated == ("has-answers",)
    assert [topic for topic, _reason in result.topics_skipped] == ["has-none"]
    with pytest.raises(ValueError, match="nothing to measure"):
        run_ranking_benchmark(
            [hopeless],
            HASHING_SETTINGS,
            configurations,
            label_source="test",
            label_source_detail="",
            embedder_identity="test",
            cutoffs=(1,),
            relevance_threshold=1.0,
        )


def test_the_cases_of_one_topic_are_averaged_before_topics_are_averaged() -> None:
    first_fold = _case_with_signals({"a": 0.9, "b": 0.1}, {"a": 1.0}, topic_key="big")
    second_fold = _case_with_signals({"a": 0.1, "b": 0.9}, {"a": 1.0}, topic_key="big")
    other_topic = _case_with_signals({"a": 0.9, "b": 0.1}, {"a": 1.0}, topic_key="small")
    result = run_ranking_benchmark(
        [first_fold, second_fold, other_topic],
        HASHING_SETTINGS,
        build_ranking_configurations(HASHING_SETTINGS)[:1],
        label_source="test",
        label_source_detail="",
        embedder_identity="test",
        cutoffs=(1,),
        relevance_threshold=1.0,
    )
    full = result.configurations[0]
    assert full.per_topic["big"].reciprocal_rank == pytest.approx(0.75)  # (1 + 1/2) / 2
    assert full.mean.reciprocal_rank == pytest.approx((0.75 + 1.0) / 2)


# --------------------------------------------------------------------------------------------------------------------
# The graded corpus, end to end
# --------------------------------------------------------------------------------------------------------------------


def test_the_benchmark_on_the_graded_corpus_is_repeatable() -> None:
    first = evaluate_graded_corpus(HASHING_SETTINGS, UNUSED_MODEL_DIR)
    second = evaluate_graded_corpus(HASHING_SETTINGS, UNUSED_MODEL_DIR)
    assert first.to_json_dict() == second.to_json_dict()
    assert first.label_source == LABEL_SOURCE_GRADED_CORPUS
    assert first.embedder_identity == "hashing-test-v1:256"
    assert len(first.topics_evaluated) == 3 and not first.topics_skipped


def test_the_corpus_benchmark_measures_every_configuration_on_every_topic() -> None:
    result = evaluate_graded_corpus(HASHING_SETTINGS, UNUSED_MODEL_DIR, RankingEvaluationOptions(cutoffs=(5, 20)))
    assert [c.configuration.name for c in result.configurations] == [
        c.name for c in build_ranking_configurations(HASHING_SETTINGS)
    ]
    for configuration_result in result.configurations:
        assert set(configuration_result.mean.recall) == {5, 20}
        assert len(configuration_result.per_topic) == 3


def test_a_signal_alone_ranks_worse_than_nothing_would_if_it_cannot_score_the_topics() -> None:
    result = evaluate_graded_corpus(HASHING_SETTINGS, UNUSED_MODEL_DIR)
    by_name = {c.configuration.name: c for c in result.configurations}
    # Matching approved phrases verbatim finds little on its own, while the combination does clearly better.
    assert (
        by_name["only:phrase_match_fraction"].mean.ndcg[10]
        < by_name[result.configurations[0].configuration.name].mean.ndcg[10]
    )


def test_the_benchmark_runs_the_production_screening_and_not_a_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    original = screen_candidates

    def counting_screen_candidates(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(
        "paperwatch.pipeline.evaluation.ranking_scoring_adapter.screen_candidates", counting_screen_candidates
    )
    evaluate_graded_corpus(HASHING_SETTINGS, UNUSED_MODEL_DIR)
    assert len(calls) == 1  # one screening pass serves every configuration


# --------------------------------------------------------------------------------------------------------------------
# The user's database is only read
# --------------------------------------------------------------------------------------------------------------------


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _insert_read_papers_with_ratings(connection: sqlite3.Connection, topic_id: str, ratings: dict[str, int]) -> None:
    """Make each paper a read, promoted paper whose topic assessment carries the given 0-100 rating."""
    for index, (paper_id, rating) in enumerate(ratings.items()):
        edition_id = connection.execute(
            "SELECT edition_id FROM paper_editions WHERE paper_id = ?", (paper_id,)
        ).fetchone()[0]
        review_id = f"r_test{index:04d}"
        connection.execute(
            """INSERT INTO paper_promotions (paper_id, promotion_reason, priority_class, promoted_at)
               VALUES (?, 'direct', 1, '2026-01-01T00:00:00Z')""",
            (paper_id,),
        )
        connection.execute(
            """INSERT INTO reviews (review_id, paper_id, edition_id, review_input_key, source_text_sha256,
                   reading_generation, coverage, review_json, reading_record_json, role_name, prompt_version,
                   model_identity, backend_build, completed_at)
               VALUES (?, ?, ?, ?, 'h', 'initial', 'abstract_only', '{"method": {}}', '{}', 'reviewer', 'v1', 'm',
                       'b', '2026-01-02T00:00:00Z')""",
            (review_id, paper_id, edition_id, f"key-{index}"),
        )
        connection.execute(
            """INSERT INTO review_topic_assessments (review_id, topic_id, topic_profile_sha256,
                   topic_relevance_sha256, topic_score, score_scale, assessment_json, role_name, prompt_version,
                   assessed_at)
               VALUES (?, ?, 'h', 'h', ?, 'priority_0_to_100', '{}', 'topic_assessor', 'v1', '2026-01-03T00:00:00Z')""",
            (review_id, topic_id, rating),
        )


def _database_with_corpus_and_ratings(tmp_path: Path) -> Path:
    from paperwatch.pipeline.screening.topic_screening_profiles import build_topic_screening_profiles
    from paperwatch.topics.active_topics import load_active_topics
    from paperwatch.topics.research_profile import load_active_seed_library_paper_ids

    corpus = load_graded_corpus()
    connection = open_test_database(tmp_path / "state" / "paperwatch.sqlite3")
    loaded = load_corpus_into_database(connection, corpus)
    topic_key = "rag-evaluation"
    topic_id = loaded.topic_id_by_key[topic_key]
    ratings = {
        loaded.paper_id_by_corpus_id[paper.paper_id]: paper.grade_for(topic_key) * 25
        for paper in corpus.papers
        if not paper.is_seed
    }
    _insert_read_papers_with_ratings(connection, topic_id, dict(list(ratings.items())[:30]))
    topics = load_active_topics(connection)
    profiles = build_topic_screening_profiles(connection, topics, HASHING_SETTINGS, "hashing-test-v1:256")
    screen_candidates(
        connection,
        HASHING_SETTINGS,
        profiles,
        active_seed_paper_ids=load_active_seed_library_paper_ids(connection, topics),
        build_embedder=_hashing_embedder,
    )
    connection.close()
    return tmp_path / "state" / "paperwatch.sqlite3"


def test_the_held_out_benchmark_leaves_a_database_it_may_only_read_exactly_as_it_was(tmp_path: Path) -> None:
    database_path = _database_with_corpus_and_ratings(tmp_path)
    digest_before = _file_digest(database_path)
    row_counts_before = _row_counts(database_path)
    read_only_connection = open_read_only_database(database_path)  # any write through it raises
    results = evaluate_held_out_seeds(read_only_connection, HASHING_SETTINGS, UNUSED_MODEL_DIR, 65)
    read_only_connection.close()

    assert {result.label_source for result in results} == {LABEL_SOURCE_HELD_OUT_SEEDS, LABEL_SOURCE_ASSESSOR_RATINGS}
    assert _file_digest(database_path) == digest_before
    assert _row_counts(database_path) == row_counts_before


def _row_counts(database_path: Path) -> dict[str, int]:
    connection = sqlite3.connect(f"file:{database_path}?mode=ro", uri=True)
    try:
        table_names = [row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        return {
            name: connection.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]  # noqa: S608  # names come from sqlite_master
            for name in table_names
        }
    finally:
        connection.close()


def test_the_held_out_benchmark_writes_no_score_into_the_database_it_measures(tmp_path: Path) -> None:
    database_path = _database_with_corpus_and_ratings(tmp_path)
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    scores_before = connection.execute(
        "SELECT paper_id, topic_id, screening_input_sha256, scored_at FROM candidate_topic_scores ORDER BY 1, 2"
    ).fetchall()
    evaluate_held_out_seeds(connection, HASHING_SETTINGS, UNUSED_MODEL_DIR, 65)
    scores_after = connection.execute(
        "SELECT paper_id, topic_id, screening_input_sha256, scored_at FROM candidate_topic_scores ORDER BY 1, 2"
    ).fetchall()
    assert [tuple(row) for row in scores_after] == [tuple(row) for row in scores_before]
    assert connection.execute("SELECT COUNT(*) FROM ranking_evaluation_runs").fetchone()[0] == 0
    connection.close()


def test_the_corpus_benchmark_does_not_need_or_touch_any_database_of_the_user(tmp_path: Path) -> None:
    before = sorted(path.name for path in tmp_path.iterdir())
    evaluate_graded_corpus(HASHING_SETTINGS, UNUSED_MODEL_DIR)
    assert sorted(path.name for path in tmp_path.iterdir()) == before


def test_assessor_ratings_are_compared_with_the_screening_order_of_the_papers_that_were_read(tmp_path: Path) -> None:
    database_path = _database_with_corpus_and_ratings(tmp_path)
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    results = evaluate_held_out_seeds(connection, HASHING_SETTINGS, UNUSED_MODEL_DIR, 65)
    connection.close()
    ratings_result = next(result for result in results if result.label_source == LABEL_SOURCE_ASSESSOR_RATINGS)
    assert ratings_result.relevance_threshold == 65.0
    assert ratings_result.topics_evaluated == ("rag-evaluation",)
    assert {topic for topic, _reason in ratings_result.topics_skipped} == {"model-uncertainty", "battery-health"}
    full = ratings_result.configurations[0]
    assert 0.0 < full.mean.ndcg[10] <= 1.0


def test_a_database_without_seeds_or_ratings_yields_no_held_out_result(tmp_path: Path) -> None:
    connection = open_test_database(tmp_path / "state" / "paperwatch.sqlite3")
    assert evaluate_held_out_seeds(connection, HASHING_SETTINGS, UNUSED_MODEL_DIR, 65) == []
    connection.close()


# --------------------------------------------------------------------------------------------------------------------
# Stored runs
# --------------------------------------------------------------------------------------------------------------------


def test_a_recorded_run_can_be_found_again_as_the_previous_run_of_the_same_labels_and_embedder(tmp_path: Path) -> None:
    connection = open_test_database(tmp_path / "state" / "paperwatch.sqlite3")
    result = evaluate_graded_corpus(HASHING_SETTINGS, UNUSED_MODEL_DIR)
    assert load_previous_run(connection, result) is None
    run_id = record_ranking_result(connection, result)
    previous = load_previous_run(connection, result)
    assert previous is not None
    assert previous.settings_fingerprint == result.settings_fingerprint
    assert previous.mean_metrics_by_configuration == result.mean_metrics_by_configuration()
    stored = connection.execute(
        "SELECT metric_value FROM ranking_evaluation_scores WHERE run_id = ? AND configuration_name = ? AND metric_name = 'mrr'",
        (run_id, result.configurations[0].configuration.name),
    ).fetchone()
    assert stored[0] == pytest.approx(result.configurations[0].mean.reciprocal_rank)
    connection.close()


def test_a_run_is_not_compared_with_one_from_another_embedder_or_other_labels(tmp_path: Path) -> None:
    connection = open_test_database(tmp_path / "state" / "paperwatch.sqlite3")
    result = evaluate_graded_corpus(HASHING_SETTINGS, UNUSED_MODEL_DIR)
    record_ranking_result(connection, result)
    other_embedder = dataclasses.replace(result, embedder_identity="onnx:some-model")
    other_labels = dataclasses.replace(result, label_source_detail="another corpus")
    assert load_previous_run(connection, other_embedder) is None
    assert load_previous_run(connection, other_labels) is None
    connection.close()


def test_the_settings_fingerprint_changes_with_the_weights_and_not_with_the_embedder_directory() -> None:
    base = evaluate_graded_corpus(HASHING_SETTINGS, UNUSED_MODEL_DIR)
    other_directory = evaluate_graded_corpus(
        replace(HASHING_SETTINGS, embedding_model_dir="elsewhere"), UNUSED_MODEL_DIR
    )
    other_weights = evaluate_graded_corpus(replace(HASHING_SETTINGS, phrase_match_weight=0.9), UNUSED_MODEL_DIR)
    assert base.settings_fingerprint == other_directory.settings_fingerprint
    assert base.settings_fingerprint != other_weights.settings_fingerprint


# --------------------------------------------------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------------------------------------------------


def test_the_report_has_one_row_per_configuration_with_the_requested_cutoffs_and_names_the_embedder() -> None:
    result = evaluate_graded_corpus(HASHING_SETTINGS, UNUSED_MODEL_DIR, RankingEvaluationOptions(cutoffs=(5, 15)))
    text = "\n".join(format_ranking_report(result))
    for heading in ("recall@5", "recall@15", "MRR", "nDCG@5", "nDCG@15"):
        assert heading in text
    for configuration_result in result.configurations:
        assert configuration_result.configuration.name in text
    assert "hashing-test-v1:256" in text and "hashing test stand-in" in text
    assert "Change: no earlier run" in text


def test_the_report_shows_the_change_against_a_previous_run() -> None:
    result = evaluate_graded_corpus(HASHING_SETTINGS, UNUSED_MODEL_DIR)
    previous = {
        name: {metric: value - 0.1 for metric, value in metrics.items()}
        for name, metrics in result.mean_metrics_by_configuration().items()
    }
    text = "\n".join(
        format_ranking_report(
            result, previous_run_at="2026-01-01T00:00:00Z", previous_same_settings=True, previous_mean_metrics=previous
        )
    )
    assert "Change since the run of 2026-01-01T00:00:00Z (same settings)" in text
    assert "+0.100" in text


def test_topic_keys_are_shown_without_control_characters() -> None:
    assert printable("ok\x1b[31mred\nline") == "ok?[31mred?line"


# --------------------------------------------------------------------------------------------------------------------
# The production ranking path: diversity, catalog signals, fusion modes
# --------------------------------------------------------------------------------------------------------------------


def test_diversity_moves_a_near_duplicate_below_a_different_paper_in_the_top_places() -> None:
    import numpy as np

    pool = pool_from_signals(
        {
            "best": ScreeningSignals(0.9, None, None),
            "copy-of-best": ScreeningSignals(0.8, None, None),
            "different": ScreeningSignals(0.7, None, None),
        }
    )
    same, other = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    pool = RankablePool(pool.topic_id, pool.inputs, {"best": same, "copy-of-best": same, "different": other})
    without = replace(HASHING_SETTINGS, diversity=0.0, duplicate_similarity=1.0)
    with_diversity = replace(HASHING_SETTINGS, diversity=0.5, duplicate_similarity=1.0)
    with_the_duplicate_rule = replace(HASHING_SETTINGS, diversity=0.0, duplicate_similarity=0.98)
    assert order_pool(pool, without, tie_break=str, diverse_prefix_length=3) == ["best", "copy-of-best", "different"]
    assert order_pool(pool, with_the_duplicate_rule, tie_break=str, diverse_prefix_length=3) == [
        "best",
        "different",
        "copy-of-best",
    ]
    assert order_pool(pool, with_diversity, tie_break=str, diverse_prefix_length=3) == [
        "best",
        "different",
        "copy-of-best",
    ]
    # Only the first places are reordered; the rest stay in score order.
    assert order_pool(pool, with_diversity, tie_break=str, diverse_prefix_length=1) == [
        "best",
        "copy-of-best",
        "different",
    ]


def test_corpus_citation_counts_and_sightings_reach_the_catalog_signals(tmp_path: Path) -> None:
    from paperwatch.core.graded_corpus import CorpusSighting
    from paperwatch.topics.active_topics import load_active_topics

    corpus = load_graded_corpus()
    first_topic = corpus.topics[0]
    papers = tuple(
        dataclasses.replace(
            paper,
            citation_count=index,
            sightings=(CorpusSighting("citing", first_topic.seed_paper_ids[0], rank=1 + index % 5),)
            if index % 3 == 0 and not paper.is_seed
            else (),
        )
        for index, paper in enumerate(corpus.papers)
    )
    enriched = dataclasses.replace(corpus, papers=papers)
    connection = open_test_database(tmp_path / "state" / "paperwatch.sqlite3")
    loaded = load_corpus_into_database(connection, enriched)
    case_set = ranking_cases_module.build_corpus_cases(
        connection,
        enriched,
        loaded.paper_id_by_corpus_id,
        loaded.topic_id_by_key,
        load_active_topics(connection),
        HASHING_SETTINGS,
        _hashing_embedder,
    )
    connection.close()
    first_case = next(case for case in case_set.cases if case.topic_key == first_topic.topic_key)
    raw_pool = first_case.pool.inputs.topics[first_case.pool.topic_id].raw_pool
    evidence = {signals.discovery_evidence for signals in raw_pool.values()}
    citations = {signals.citation_prior for signals in raw_pool.values()} - {None}
    assert len(evidence - {None}) > 1  # papers citing the topic's seed carry evidence, the others none
    assert len(citations) > 1
    # On the bundled corpus neither exists, so both signals are unavailable rather than invented.
    bundled = evaluate_graded_corpus(HASHING_SETTINGS, UNUSED_MODEL_DIR)
    by_name = {c.configuration.name: c for c in bundled.configurations}
    assert by_name["only:discovery_evidence"].mean.ndcg[10] == by_name["only:citation_prior"].mean.ndcg[10]


def test_every_fusion_mode_is_measured_and_learned_without_enough_labels_ranks_like_weighted() -> None:
    result = evaluate_graded_corpus(HASHING_SETTINGS, UNUSED_MODEL_DIR)
    by_name = {c.configuration.name: c.mean.as_flat_dict() for c in result.configurations}
    for mode in FUSION_MODES:
        assert f"fusion:{mode}" in by_name and f"fusion:{mode}+diversity" in by_name
    # Four seeds per topic are far below the learned fusion's evidence gate.
    assert by_name["fusion:learned"] == by_name["fusion:weighted"]


def test_the_adapter_is_the_only_module_of_the_benchmark_that_imports_screening() -> None:
    import ast

    source_root = Path(__file__).resolve().parents[1] / "src" / "paperwatch"
    benchmark_modules = [
        *sorted((source_root / "pipeline" / "evaluation").glob("ranking_*.py")),
        source_root / "app" / "ranking_evaluation.py",
        source_root / "app" / "corpus_loading.py",
    ]
    importers = set()
    for module_path in benchmark_modules:
        for node in ast.walk(ast.parse(module_path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("paperwatch.pipeline.screening"):
                importers.add(module_path.name)
    assert importers == {"ranking_scoring_adapter.py"}
