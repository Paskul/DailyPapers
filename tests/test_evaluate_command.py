"""`paperwatch evaluate ranking` as a user runs it: the tables, the stored runs, the options, the failures."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from conftest import PaperwatchHome

from paperwatch.core.graded_corpus import BUNDLED_CORPUS_PACKAGE
from paperwatch.interfaces.cli.main import NO_NETWORK_COMMAND_NAMES


@pytest.fixture
def home(initialized_home: PaperwatchHome) -> PaperwatchHome:
    initialized_home.use_hashing_test_embedder()
    return initialized_home


def _stored_run_count(home: PaperwatchHome) -> int:
    return home.query("SELECT COUNT(*) FROM ranking_evaluation_runs")[0][0]


def test_evaluate_may_reach_no_network() -> None:
    assert "evaluate" in NO_NETWORK_COMMAND_NAMES


def test_evaluating_the_ranking_prints_one_table_and_the_per_topic_breakdown(home: PaperwatchHome) -> None:
    result = home.run_cli("evaluate", "ranking")
    assert result.exit_code == 0, result.stderr
    for expected in (
        "graded corpus",
        "hashing-test-v1:256",
        "recall@10",
        "recall@30",
        "MRR",
        "nDCG@10",
        "nDCG@30",
        "only:seed_similarity",
        "without:question_similarity",
        "Per topic, configuration",
        "rag-evaluation",
        "battery-health",
    ):
        assert expected in result.stdout, expected


def test_each_run_is_stored_and_the_next_run_prints_its_change_against_the_previous_one(home: PaperwatchHome) -> None:
    first = home.run_cli("evaluate", "ranking")
    assert "no earlier run" in first.stdout
    assert _stored_run_count(home) == 1
    second = home.run_cli("evaluate", "ranking")
    assert second.exit_code == 0, second.stderr
    assert "Change since the run of" in second.stdout and "(same settings)" in second.stdout
    assert "+0.000" in second.stdout
    assert _stored_run_count(home) == 2
    stored = home.query(
        "SELECT label_source, embedder_identity, relevance_threshold FROM ranking_evaluation_runs ORDER BY run_at"
    )[0]
    assert (stored["label_source"], stored["embedder_identity"], stored["relevance_threshold"]) == (
        "graded_corpus",
        "hashing-test-v1:256",
        3.0,
    )
    assert home.query("SELECT COUNT(*) FROM ranking_evaluation_scores")[0][0] > 0


def test_no_record_leaves_the_database_without_a_stored_run(home: PaperwatchHome) -> None:
    result = home.run_cli("evaluate", "ranking", "--no-record")
    assert result.exit_code == 0, result.stderr
    assert _stored_run_count(home) == 0
    assert "Each run is stored" not in result.stdout


def test_json_output_is_the_full_result_for_scripts(home: PaperwatchHome) -> None:
    result = home.run_cli("evaluate", "ranking", "--json", "--k", "5", "--k", "20", "--no-record")
    assert result.exit_code == 0, result.stderr
    document = json.loads(result.stdout)
    (run,) = document["results"]
    assert run["label_source"] == "graded_corpus" and run["cutoffs"] == [5, 20]
    assert run["embedder_identity"] == "hashing-test-v1:256"
    names = [configuration["name"] for configuration in run["configurations"]]
    assert "only:seed_similarity" in names
    full = run["configurations"][0]
    assert {"recall@5", "recall@20", "ndcg@5", "ndcg@20", "mrr", "map"} <= set(full["mean"])
    assert set(full["per_topic"]) == set(run["topics"]) and len(run["topics"]) == 3
    assert run["previous_run"] is None


def test_a_corpus_file_can_be_named(home: PaperwatchHome, tmp_path: Path) -> None:
    corpus_copy = tmp_path / "my-corpus.json"
    shutil.copyfile(Path(__file__).parent.parent / "src" / BUNDLED_CORPUS_PACKAGE / "demo" / "corpus.json", corpus_copy)
    result = home.run_cli("evaluate", "ranking", "--corpus", str(corpus_copy), "--no-record")
    assert result.exit_code == 0, result.stderr
    assert "recall@10" in result.stdout


def test_a_missing_corpus_file_fails_with_its_component_and_the_source_exit_code(home: PaperwatchHome) -> None:
    result = home.run_cli("evaluate", "ranking", "--corpus", str(home.home_dir / "nothing.json"))
    assert result.exit_code == 7
    assert "FAILED [source]" in result.stderr


def test_held_out_seeds_on_a_database_without_seeds_say_what_was_not_measured_and_change_nothing(
    home: PaperwatchHome,
) -> None:
    home.add_example_topic()
    result = home.run_cli("evaluate", "ranking", "--held-out-seeds")
    assert result.exit_code == 0, result.stderr
    assert "Not measured: held_out_seeds" in result.stdout
    assert "Not measured: assessor_ratings" in result.stdout
    assert _stored_run_count(home) == 0


def test_the_two_label_sources_cannot_be_combined(home: PaperwatchHome) -> None:
    result = home.run_cli("evaluate", "ranking", "--held-out-seeds", "--corpus", "x.json")
    assert result.exit_code == 2
    assert "not allowed with" in result.stderr


def test_a_cutoff_below_one_is_refused(home: PaperwatchHome) -> None:
    result = home.run_cli("evaluate", "ranking", "--k", "0")
    assert result.exit_code == 2
    assert "must be at least 1" in result.stderr


def test_a_fusion_mode_the_ranker_does_not_offer_is_refused_with_a_hint(home: PaperwatchHome) -> None:
    result = home.run_cli("evaluate", "ranking", "--fusion", "no-such-mode")
    assert result.exit_code == 2
    assert "FAILED [config]" in result.stderr and "hint:" in result.stderr


def test_the_command_needs_no_model_server(home: PaperwatchHome) -> None:
    home.use_unreachable_model_endpoint()
    assert home.run_cli("evaluate", "ranking", "--no-record").exit_code == 0


def test_held_out_seeds_on_a_database_with_seeds_measure_them_and_store_only_the_run(home: PaperwatchHome) -> None:
    from conftest import open_existing_test_database

    from paperwatch.app.corpus_loading import load_corpus_into_database
    from paperwatch.core.graded_corpus import load_graded_corpus

    connection = open_existing_test_database(home.home_dir / "state" / "paperwatch.sqlite3")
    load_corpus_into_database(connection, load_graded_corpus())
    connection.close()
    counts_before = home.query("SELECT (SELECT COUNT(*) FROM papers), (SELECT COUNT(*) FROM candidate_topic_scores)")[0]

    result = home.run_cli("evaluate", "ranking", "--held-out-seeds")
    assert result.exit_code == 0, result.stderr
    assert "held-out seeds" in result.stdout and "recall@10" in result.stdout
    assert "Not measured: assessor_ratings" in result.stdout  # nothing was read yet
    assert tuple(
        home.query("SELECT (SELECT COUNT(*) FROM papers), (SELECT COUNT(*) FROM candidate_topic_scores)")[0]
    ) == tuple(counts_before)
    assert _stored_run_count(home) == 1
    assert home.query("SELECT label_source FROM ranking_evaluation_runs")[0][0] == "held_out_seeds"
