"""`paperwatch status`: a short default summary, the full text under --all or by section, and the figures in it."""

from __future__ import annotations

import sqlite3

import pytest
from conftest import EXAMPLE_TOPIC_TOML, RECORDED_PAPER_FIXTURE, apply_test_topics, open_test_database, topic_id_by_key

from paperwatch.interfaces.cli.main import build_argument_parser
from paperwatch.storage.status_queries import summarize_reading_priorities, summarize_unused_paid_batch_results


@pytest.fixture
def connection(tmp_path):
    database = open_test_database(tmp_path / "paperwatch.sqlite3")
    apply_test_topics(database, EXAMPLE_TOPIC_TOML)
    database.execute("PRAGMA foreign_keys = OFF")  # the rows under test are the assessments and batch results only
    yield database
    database.close()


def add_assessment(connection: sqlite3.Connection, review_id: str, topic_id: str, score: int, assessed_at: str) -> None:
    connection.execute(
        """INSERT INTO review_topic_assessments (review_id, topic_id, topic_profile_sha256, topic_relevance_sha256,
               topic_score, score_scale, assessment_json, role_name, prompt_version, assessed_at)
           VALUES (?, ?, ?, 'r', ?, 'priority_0_to_100', '{}', 'a', 'v', ?)""",
        (review_id, topic_id, f"profile-{assessed_at}", score, assessed_at),
    )


def test_the_reading_priority_count_uses_the_given_minimum_and_not_a_fixed_65(connection):
    topic_id = topic_id_by_key(connection, "team-safety")
    add_assessment(connection, "r1", topic_id, 55, "2026-01-01T00:00:00Z")
    add_assessment(connection, "r2", topic_id, 70, "2026-01-01T00:00:00Z")
    assert summarize_reading_priorities(connection, 50).at_or_above_minimum_count == 2
    assert summarize_reading_priorities(connection, 60).at_or_above_minimum_count == 1
    assert summarize_reading_priorities(connection, 65).assessed_review_count == 2


def test_only_the_latest_assessment_of_a_review_for_a_topic_counts(connection):
    topic_id = topic_id_by_key(connection, "team-safety")
    add_assessment(connection, "r1", topic_id, 90, "2026-01-01T00:00:00Z")  # made against an earlier definition
    add_assessment(connection, "r1", topic_id, 20, "2026-02-01T00:00:00Z")
    assert summarize_reading_priorities(connection, 65).at_or_above_minimum_count == 0


def test_assessments_for_topics_that_are_not_active_are_not_counted(connection):
    topic_id = topic_id_by_key(connection, "team-safety")
    add_assessment(connection, "r1", topic_id, 90, "2026-01-01T00:00:00Z")
    connection.execute("UPDATE topics SET status = 'paused' WHERE topic_id = ?", (topic_id,))
    counts = summarize_reading_priorities(connection, 65)
    assert (counts.assessed_review_count, counts.at_or_above_minimum_count) == (0, 0)


def add_batch_result(connection, request_id, *, job_status, result_at, consumed_at=None, cost=0.5, status="succeeded"):
    connection.execute(
        """INSERT INTO jobs (job_id, job_key, kind, input_version, input_json, priority, within_class_order_primary,
                             within_class_order_secondary, status, max_attempts, due_at, created_at, updated_at)
           VALUES (?, ?, 'compare_reviews', 'v', '{}', 1, 0, 0, ?, 3, 't', 't', 't')""",
        (f"job-{request_id}", f"key-{request_id}", job_status),
    )
    connection.execute(
        """INSERT INTO batch_requests (request_id, job_id, request_sha256, sequence_number, model_name, role_name,
               request_json, estimated_max_cost_usd, status, cost_usd, created_at, result_at, consumed_at)
           VALUES (?, ?, 'sha', 1, 'm', 'reviewer', '{}', 1.0, ?, ?, 't', ?, ?)""",
        (request_id, f"job-{request_id}", status, cost, result_at, consumed_at),
    )


def test_paid_batch_results_that_nothing_used_are_counted_once_their_job_ended_or_they_waited_long(connection):
    add_batch_result(connection, "unused-job-done", job_status="done", result_at="2026-03-01T00:00:00Z")
    add_batch_result(connection, "unused-and-old", job_status="queued", result_at="2026-01-01T00:00:00Z")
    add_batch_result(connection, "fresh-for-a-queued-job", job_status="queued", result_at="2026-03-01T12:00:00Z")
    add_batch_result(
        connection, "used", job_status="done", result_at="2026-01-01T00:00:00Z", consumed_at="2026-01-02T00:00:00Z"
    )
    add_batch_result(connection, "free", job_status="done", result_at="2026-01-01T00:00:00Z", cost=0.0)
    add_batch_result(connection, "failed-result", job_status="done", result_at="2026-01-01T00:00:00Z", status="errored")
    unused = summarize_unused_paid_batch_results(connection, waited_since_timestamp="2026-03-01T06:00:00Z")
    assert unused.request_count == 2 and unused.cost_usd == pytest.approx(1.0)


def test_status_is_a_short_summary_by_default_and_everything_with_all_or_a_section_name(initialized_home):
    initialized_home.add_example_topic()
    summary = initialized_home.run_cli("status")
    everything = initialized_home.run_cli("status", "--all")
    queue_only = initialized_home.run_cli("status", "queue")
    assert summary.exit_code == everything.exit_code == queue_only.exit_code == 0
    assert len(summary.stdout.splitlines()) <= 14 < len(everything.stdout.splitlines())
    assert "Needs attention:" in summary.stdout and "paperwatch status --all" in summary.stdout
    assert "Topics:" not in summary.stdout and "Topics:" in everything.stdout
    assert "Your own papers:" in queue_only.stdout and "Topics:" not in queue_only.stdout


def test_status_refuses_a_section_name_it_does_not_have(initialized_home):
    result = initialized_home.run_cli("status", "nonsense")
    assert result.exit_code == 2 and "invalid choice" in result.stderr


def test_the_summary_and_the_full_status_name_the_command_that_installs_a_missing_embedding_model(initialized_home):
    initialized_home.replace_in_config('backend = "llama_cpp"', 'backend = "fake"')  # keeps the ONNX embedder
    summary = initialized_home.run_cli("status").stdout
    everything = initialized_home.run_cli("status", "--all").stdout
    assert "the screening embedding model is not installed: run `paperwatch embedder install`" in summary
    assert "MISSING: run `paperwatch embedder install`" in everything
    assert "deploy/install_embedding_model.sh" not in everything


def test_the_summary_warns_about_paid_batch_results_that_were_never_used_with_count_cost_and_what_to_do(
    initialized_home,
):
    import sqlite3 as sqlite

    connection = sqlite.connect(initialized_home.home_dir / "state" / "paperwatch.sqlite3")
    add_batch_result(connection, "never-used", job_status="done", result_at="2026-01-01T00:00:00Z", cost=1.25)
    connection.commit()
    connection.close()
    summary = initialized_home.run_cli("status").stdout
    assert "1 paid batch result ($1.25) never used by a reading" in summary
    assert "paperwatch retry-failed" in summary


def test_collect_counts_phrases_categories_and_searches_separately_and_uses_real_plurals(initialized_home):
    initialized_home.use_hashing_test_embedder()
    initialized_home.add_example_topic()
    result = initialized_home.run_cli("collect", "--fixture", str(RECORDED_PAPER_FIXTURE))
    assert result.exit_code == 0, result.stderr
    assert "1 approved phrase, 1 arXiv category (" in result.stdout and " searches)" in result.stdout
    assert "quer(y/ies)" not in result.stdout


def test_the_next_steps_after_init_point_at_the_offline_demo(tmp_path):
    from paperwatch.interfaces.cli.commands.init_command import describe_next_steps

    assert "`paperwatch demo`" in describe_next_steps(tmp_path)


def test_the_help_does_not_claim_that_a_topic_question_is_never_sent_anywhere():
    import io
    from contextlib import redirect_stdout

    topic_add_help = io.StringIO()
    with redirect_stdout(topic_add_help), pytest.raises(SystemExit):
        build_argument_parser().parse_args(["topic", "add", "--help"])
    text = " ".join(topic_add_help.getvalue().split())
    assert "never sent anywhere" not in text
    assert "never sent to a paper provider" in text and "hosted" in text
