"""Results stay true when topics change: scores per relevance hash, scoring of papers already read, re-assessment,
per-phrase historical plans, and priority shares."""

from __future__ import annotations

import pytest
from conftest import (
    ARXIV_ROUTE_FIXTURE,
    EXAMPLE_TOPIC_TOML,
    RECORDED_PAPER_FIXTURE,
    apply_test_topics,
    build_in_process_app,
    topic_id_by_key,
)

from paperwatch.app.collect_run import run_collection
from paperwatch.app.worker.work_cycle import WorkCycleOutcome, run_single_work_cycle

pytestmark = pytest.mark.usefixtures("every_topic_in_fallback")  # one collect promotes at once

SECOND_TOPIC_TOML = """
[[topics]]
id = "proteins"
question = "Which protein folding benchmarks measure generalization to unseen enzyme families?"
public_queries = ["protein folding benchmark"]
arxiv_categories = ["q-bio.BM"]
"""


def collect(app, *fixtures) -> list[str]:
    lines: list[str] = []
    run_collection(
        app, fixture_paths=list(fixtures), run_live_searches=False, run_mode="test", report_line=lines.append
    )
    return lines


def work_until_idle(app) -> list[WorkCycleOutcome]:
    outcomes: list[WorkCycleOutcome] = []
    while (outcome := run_single_work_cycle(app, probe_paused_model_now=False).outcome) != WorkCycleOutcome.NO_JOB_DUE:
        outcomes.append(outcome)
    return outcomes


def read_one_paper(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    collect(app, RECORDED_PAPER_FIXTURE)
    assert work_until_idle(app) == [WorkCycleOutcome.JOB_COMPLETED]
    return app


def score_rows(app) -> dict[str, tuple[str, str]]:
    return {
        row["topic_key"]: (row["topic_relevance_sha256"], row["screening_input_sha256"])
        for row in app.connection.execute(
            """SELECT topic.topic_key, score.topic_relevance_sha256, score.screening_input_sha256
               FROM candidate_topic_scores AS score JOIN topics AS topic USING (topic_id)"""
        )
    }


def relevance_of(app, topic_key: str) -> str:
    topic_id = topic_id_by_key(app.connection, topic_key)
    return app.connection.execute(
        "SELECT relevance_sha256 FROM topic_revisions WHERE topic_id = ? ORDER BY revision DESC LIMIT 1", (topic_id,)
    ).fetchone()[0]


def test_a_new_topic_is_scored_against_papers_already_read_without_promoting_them_again(tmp_path):
    app = read_one_paper(tmp_path)
    jobs_before = app.connection.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
    apply_test_topics(app.connection, EXAMPLE_TOPIC_TOML + SECOND_TOPIC_TOML)

    lines = collect(app)

    assert set(score_rows(app)) == {"team-safety", "proteins"}
    assert score_rows(app)["proteins"][0] == relevance_of(app, "proteins")
    assert any(" of already read papers computed" in line and " score" in line for line in lines)
    assert app.connection.execute("SELECT COUNT(*) FROM paper_promotions").fetchone()[0] == 1
    assert (
        app.connection.execute("SELECT COUNT(*) FROM jobs WHERE kind = 'review_paper'").fetchone()[0] == 1
        and jobs_before >= 1
    )
    app.close()


def test_a_relevance_change_rescores_and_the_score_names_the_relevance_it_is_valid_for(tmp_path):
    app = read_one_paper(tmp_path)
    collect(app)
    before = score_rows(app)["team-safety"]
    assert before[0] == relevance_of(app, "team-safety")

    collect(app)
    assert score_rows(app)["team-safety"] == before  # nothing changed, nothing rescored

    apply_test_topics(app.connection, EXAMPLE_TOPIC_TOML.replace("blocks a human exit", "slows an evacuation"))
    collect(app)
    after = score_rows(app)["team-safety"]
    assert after[0] == relevance_of(app, "team-safety") != before[0]
    assert after[1] != before[1]
    app.close()


def jobs_of_kind(app, kind: str) -> list:
    return app.connection.execute(
        "SELECT job_id, status, priority, input_json FROM jobs WHERE kind = ? ORDER BY created_at", (kind,)
    ).fetchall()


def model_calls_of_role(app, role_name: str) -> int:
    return app.connection.execute("SELECT COUNT(*) FROM model_calls WHERE role_name = ?", (role_name,)).fetchone()[0]


def test_a_new_topic_re_assesses_saved_readings_with_the_topic_assessor_alone(tmp_path):
    app = read_one_paper(tmp_path)
    reviewer_calls = model_calls_of_role(app, "reviewer")
    apply_test_topics(app.connection, EXAMPLE_TOPIC_TOML + SECOND_TOPIC_TOML)

    lines = collect(app)
    assert any("1 saved reading queued for re-assessment" in line for line in lines)
    [job] = jobs_of_kind(app, "reassess_topic")
    assert job["priority"] == 3 and job["status"] == "queued"
    assert work_until_idle(app) == [WorkCycleOutcome.JOB_COMPLETED]

    proteins_id = topic_id_by_key(app.connection, "proteins")
    stored = app.connection.execute(
        "SELECT reassessment, topic_relevance_sha256 FROM review_topic_assessments WHERE topic_id = ?",
        (proteins_id,),
    ).fetchall()
    assert [(row[0], row[1]) for row in stored] == [(1, relevance_of(app, "proteins"))]
    assert model_calls_of_role(app, "reviewer") == reviewer_calls  # nothing was read again
    collect(app)
    assert len(jobs_of_kind(app, "reassess_topic")) == 1  # done once per topic definition
    app.close()


def test_re_assessments_wait_for_new_readings_and_respect_the_limit(tmp_path):
    app = read_one_paper(tmp_path)
    apply_test_topics(app.connection, EXAMPLE_TOPIC_TOML + SECOND_TOPIC_TOML)
    collect(app, ARXIV_ROUTE_FIXTURE)
    assert [job["status"] for job in jobs_of_kind(app, "reassess_topic")] == ["queued"]
    assert run_single_work_cycle(app, probe_paused_model_now=False).outcome == WorkCycleOutcome.JOB_COMPLETED
    assert [job["status"] for job in jobs_of_kind(app, "review_paper")] == ["done", "done"]  # the new reading first
    assert [job["status"] for job in jobs_of_kind(app, "reassess_topic")] == ["queued"]
    work_until_idle(app)
    assert [job["status"] for job in jobs_of_kind(app, "reassess_topic")] == ["done"]
    app.close()

    limited = build_in_process_app(
        tmp_path / "limited",
        config_replacements={"reassessments_per_topic_change = 30": "reassessments_per_topic_change = 1"},
    )
    collect(limited, RECORDED_PAPER_FIXTURE, ARXIV_ROUTE_FIXTURE)
    work_until_idle(limited)
    apply_test_topics(limited.connection, EXAMPLE_TOPIC_TOML + SECOND_TOPIC_TOML)
    collect(limited)
    collect(limited)
    assert len(jobs_of_kind(limited, "reassess_topic")) == 1
    limited.close()


def test_a_re_assessment_whose_topic_changed_again_makes_no_model_call(tmp_path):
    app = read_one_paper(tmp_path)
    apply_test_topics(app.connection, EXAMPLE_TOPIC_TOML + SECOND_TOPIC_TOML)
    collect(app)
    assessor_calls = model_calls_of_role(app, "topic_assessor")
    apply_test_topics(app.connection, EXAMPLE_TOPIC_TOML + SECOND_TOPIC_TOML.replace("enzyme families", "folds"))
    assert work_until_idle(app) == [WorkCycleOutcome.JOB_COMPLETED]
    assert model_calls_of_role(app, "topic_assessor") == assessor_calls
    collect(app)  # the new definition gets its own re-assessment
    assert len(jobs_of_kind(app, "reassess_topic")) == 2
    app.close()


def test_the_report_labels_an_earlier_reading_that_qualifies_through_a_re_assessment(tmp_path):
    from paperwatch.pipeline.reporting.report_selection import ENTRY_LABEL_TEXT, EntryLabel, select_report_entries

    app = read_one_paper(tmp_path)
    apply_test_topics(app.connection, EXAMPLE_TOPIC_TOML + SECOND_TOPIC_TOML)
    collect(app)
    work_until_idle(app)
    proteins_id = topic_id_by_key(app.connection, "proteins")

    def select(reportable_topic_ids):
        return select_report_entries(
            app.connection,
            report_date="2999-01-01",
            cutoff_at="2999-01-01T00:00:00Z",
            minimum_reading_priority=0,
            maximum_entries=10,
            excluded_paper_ids=frozenset(),
            reportable_topic_ids=reportable_topic_ids,
        )

    [entry] = select(frozenset({proteins_id})).entries
    assert entry.entry_label == EntryLabel.REASSESSED and entry.best_topic_id == proteins_id
    assert ENTRY_LABEL_TEXT[EntryLabel.REASSESSED] == "earlier reading, re-assessed"
    [entry_for_the_original_topic] = select(frozenset({topic_id_by_key(app.connection, "team-safety")})).entries
    assert entry_for_the_original_topic.entry_label != EntryLabel.REASSESSED
    app.close()


def test_reading_slots_are_shared_in_proportion_to_topic_priority():
    from paperwatch.pipeline.screening.promotion_selection import compute_slots_available, split_by_priority

    assert split_by_priority(9, ("a", "b"), {"a": 2.0, "b": 1.0}) == {"a": 6, "b": 3}
    assert split_by_priority(10, ("a", "b", "c"), {}) == {"a": 3, "b": 3, "c": 3}  # no priorities: even
    slots = compute_slots_available(
        active_topic_ids=("a", "b"),
        daily_promotion_limit=9,
        promotions_today=1,
        topic_share_promotions_today_by_topic_id={"a": 1},
        topic_priorities={"a": 2.0, "b": 1.0},
    )
    assert slots.remaining_share_by_topic_id == {"a": 5, "b": 3}


def test_search_budget_and_pages_follow_topic_priority():
    from paperwatch.config.sections.collection import CollectionSettings
    from paperwatch.core.topic_records import ActiveTopic
    from paperwatch.pipeline.discovery.historical_search import (
        plan_budget_share,
        plan_page_share,
        topic_priority_factors,
    )

    topics = (
        ActiveTopic("tpc_a", "a", 1, question="A question?", priority=3.0),
        ActiveTopic("tpc_b", "b", 1, question="B question?", priority=1.0),
    )
    factors = topic_priority_factors(topics)
    assert factors == {"tpc_a": 1.5, "tpc_b": 0.5}
    settings = CollectionSettings(historical_candidates_per_topic=400)
    assert plan_budget_share(settings, 1, factors["tpc_a"]) == 600
    assert plan_budget_share(settings, 2, factors["tpc_b"]) == 100
    assert plan_page_share(settings, 1, factors["tpc_a"]) == 9 and plan_page_share(settings, 3, factors["tpc_b"]) == 1
    assert topic_priority_factors(topics[:1]) == {"tpc_a": 1.0}  # one topic alone keeps the configured budget


def test_a_topic_past_its_expiry_date_pauses_itself_at_the_next_collect(tmp_path):
    from paperwatch.topics.topic_operations import set_topic_expiry

    app = build_in_process_app(tmp_path / "home", topics_toml=EXAMPLE_TOPIC_TOML + SECOND_TOPIC_TOML)
    set_topic_expiry(app.connection, "proteins", "2000-01-01", created_by="test")
    assert {topic.topic_key for topic in app.load_active_topics()} == {"team-safety", "proteins"}

    lines = collect(app, RECORDED_PAPER_FIXTURE)

    assert {topic.topic_key for topic in app.load_active_topics()} == {"team-safety"}
    status_row = app.connection.execute(
        """SELECT topic.status, revision.change_note, revision.created_by FROM topics AS topic
           JOIN topic_revisions AS revision
             ON revision.topic_id = topic.topic_id AND revision.revision = topic.current_revision
           WHERE topic.topic_key = 'proteins'"""
    ).fetchone()
    assert status_row[0] == "paused" and "expiry date 2000-01-01 has passed" in status_row[1]
    assert status_row[2] == "pipeline"
    assert not any("proteins" in line for line in lines)
    app.close()


def test_a_paused_or_archived_topic_reaches_no_provider_and_no_model_call(tmp_path):
    from paperwatch.app.context import provider_gateway_settings
    from paperwatch.providers.public_query_catalog import build_public_query_catalog
    from paperwatch.topics.topic_operations import archive_topic, pause_topic

    app = build_in_process_app(tmp_path / "home", topics_toml=EXAMPLE_TOPIC_TOML + SECOND_TOPIC_TOML)
    proteins_id = topic_id_by_key(app.connection, "proteins")
    pause_topic(app.connection, "proteins", created_by="test")
    topics = app.load_active_topics()
    assert not [query for query in build_public_query_catalog(topics).values() if query.topic_id == proteins_id]
    gateway_settings = provider_gateway_settings(app.config, topics)
    assert "protein folding benchmark" not in repr(gateway_settings) and "q-bio.BM" not in repr(gateway_settings)

    collect(app, RECORDED_PAPER_FIXTURE)
    work_until_idle(app)
    assessed_topic_ids = {row[0] for row in app.connection.execute("SELECT topic_id FROM review_topic_assessments")}
    assert assessed_topic_ids == {topic_id_by_key(app.connection, "team-safety")}
    model_inputs = " ".join(repr(request) for request in app.model_backend.received_requests)
    assert "team-safety" in model_inputs or topic_id_by_key(app.connection, "team-safety") in model_inputs
    assert proteins_id not in model_inputs and "enzyme families" not in model_inputs

    archive_topic(app.connection, "proteins", created_by="test")
    assert proteins_id not in {topic.topic_id for topic in app.load_active_topics()}
    app.close()
