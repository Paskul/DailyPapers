"""Suggested phrases: the phrase suggester proposes public phrases from a topic's best-rated readings; they are stored
as `proposed` and sent nowhere until approved (or at once with discovery.auto_approve_suggested_phrases)."""

from __future__ import annotations

import pytest
from conftest import RECORDED_PAPER_FIXTURE, build_in_process_app, topic_id_by_key

from paperwatch.app.collect_run import run_collection
from paperwatch.app.worker.work_cycle import WorkCycleOutcome, run_single_work_cycle
from paperwatch.providers.public_query_catalog import build_public_query_catalog
from paperwatch.roles.phrase_suggester import find_phrase_suggestion_problems
from paperwatch.storage.database import write_transaction
from paperwatch.storage.topic_store import load_topic_queries
from paperwatch.topics.topic_operations import pause_topic

SUGGESTED_JOB_KIND = "suggest_phrases"


def collect(app) -> list[str]:
    lines: list[str] = []
    run_collection(
        app,
        fixture_paths=[RECORDED_PAPER_FIXTURE],
        run_live_searches=False,
        run_mode="test",
        report_line=lines.append,
    )
    return lines


def work_until_idle(app) -> list[WorkCycleOutcome]:
    outcomes: list[WorkCycleOutcome] = []
    while (outcome := run_single_work_cycle(app, probe_paused_model_now=False).outcome) != WorkCycleOutcome.NO_JOB_DUE:
        outcomes.append(outcome)
    return outcomes


def app_with_a_well_rated_reading(tmp_path, config_replacements: dict[str, str] | None = None):
    app = build_in_process_app(tmp_path / "home", config_replacements=config_replacements)
    collect(app)
    assert work_until_idle(app) == [WorkCycleOutcome.JOB_COMPLETED]  # the reading; its fake rating is modest
    with write_transaction(app.connection):
        app.connection.execute("UPDATE review_topic_assessments SET topic_score = 88")
    return app


def suggestion_jobs(app) -> list:
    return app.connection.execute("SELECT status FROM jobs WHERE kind = ?", (SUGGESTED_JOB_KIND,)).fetchall()


def suggested_phrases(app, topic_key: str = "team-safety") -> list:
    topic_id = topic_id_by_key(app.connection, topic_key)
    return [stored for stored in load_topic_queries(app.connection, topic_id) if stored.origin == "suggested"]


@pytest.mark.usefixtures("every_topic_in_fallback")
def test_a_suggestion_is_stored_as_proposed_sent_nowhere_and_asked_once_per_interval(tmp_path):
    app = app_with_a_well_rated_reading(tmp_path)
    try:
        lines = collect(app)
        assert any("1 topic queued for phrase suggestions" in line for line in lines)
        assert work_until_idle(app) == [WorkCycleOutcome.JOB_COMPLETED]
        [suggestion] = suggested_phrases(app)
        assert suggestion.status == "proposed"
        assert suggestion.suggestion_reason == "Offline fake suggestion."
        assert suggestion.suggested_from_paper_id is not None
        catalog_values = {query.public_value for query in build_public_query_catalog(app.load_active_topics()).values()}
        assert suggestion.phrase not in catalog_values  # a proposed phrase is never sent
        collect(app)
        assert len(suggestion_jobs(app)) == 1  # once per discovery.phrase_suggestion_interval_hours
    finally:
        app.close()


@pytest.mark.usefixtures("every_topic_in_fallback")
def test_auto_approval_makes_a_suggestion_searchable_and_says_so(tmp_path):
    app = app_with_a_well_rated_reading(
        tmp_path, {"auto_approve_suggested_phrases = false": "auto_approve_suggested_phrases = true"}
    )
    try:
        collect(app)
        report = run_single_work_cycle(app, probe_paused_model_now=False)
        assert "APPROVED WITHOUT REVIEW" in report.message
        [suggestion] = suggested_phrases(app)
        assert suggestion.status == "approved"
        assert "auto_approve_suggested_phrases" in (suggestion.decided_by or "")
        catalog_values = {query.public_value for query in build_public_query_catalog(app.load_active_topics()).values()}
        assert suggestion.phrase in catalog_values
    finally:
        app.close()


def test_a_paused_topic_or_switched_off_suggestions_make_no_model_call(tmp_path):
    app = app_with_a_well_rated_reading(tmp_path)
    try:
        collect(app)
        pause_topic(app.connection, "team-safety", created_by="cli")
        work_until_idle(app)
        assert (
            app.connection.execute("SELECT COUNT(*) FROM model_calls WHERE role_name = 'phrase_suggester'").fetchone()[
                0
            ]
            == 0
        )
        assert suggested_phrases(app) == []
    finally:
        app.close()
    off_app = app_with_a_well_rated_reading(
        tmp_path / "off", {"suggest_phrases_enabled = true": "suggest_phrases_enabled = false"}
    )
    try:
        collect(off_app)
        assert suggestion_jobs(off_app) == []
    finally:
        off_app.close()


def test_the_host_rejects_unknown_papers_known_phrases_and_too_many_per_paper():
    role_input = {
        "topic": {"topic_id": "t_1", "question": "private", "phrases": ["robot safety"]},
        "papers": [{"paper_id": "p_1", "title": "A title"}],
    }

    def answer(*suggestions):
        return {
            "suggestions": [{"phrase": phrase, "reason": "why", "paper_id": paper} for phrase, paper in suggestions]
        }

    assert find_phrase_suggestion_problems(answer(("safe control", "p_1")), role_input) == []
    problems = find_phrase_suggestion_problems(
        answer(
            ("Robot  Safety", "p_1"),
            ("a", "p_2"),
            ("line\nbreak", "p_1"),
            ("b", "p_1"),
            ("b", "p_1"),
        ),
        role_input,
    )
    joined = " | ".join(problems)
    assert "already one of the topic's phrases" in joined
    assert "not one of the input papers" in joined
    assert "one line of printable characters" in joined
    assert "suggested twice" in joined
    assert "at most 3" in joined
