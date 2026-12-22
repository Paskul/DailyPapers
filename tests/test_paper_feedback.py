"""`paperwatch feedback` and `paperwatch explain`: verdicts are stored, the latest counts, `seed` goes through the
topic operations (and only it changes the relevance hash), feedback reaches the ranker, and explain prints what is
stored."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime

import pytest
from conftest import apply_test_topics, build_in_process_app, promotion_without_ratings, topic_id_by_key

from paperwatch.app.context import AppContext
from paperwatch.core.errors import TopicChangeRejected
from paperwatch.core.paper_records import CollectedPaperRecord
from paperwatch.interfaces.cli.commands.explain_command import run_explain_command
from paperwatch.interfaces.cli.commands.feedback_command import run_feedback_command
from paperwatch.interfaces.cli.main import build_argument_parser
from paperwatch.pipeline.screening.review_promotion import count_screening_promotions_today
from paperwatch.pipeline.screening.screening_stage import run_screening_and_promotion
from paperwatch.storage.catalog import record_collected_paper
from paperwatch.storage.paper_feedback import FeedbackVerdict, load_effective_feedback
from paperwatch.topics.research_profile import load_active_seed_library_paper_ids

TWO_TOPICS = """
[[topics]]
id = "verification"
question = "Which verified Dafny programs check robot plans?"
public_queries = ["verified Dafny programs"]

[[topics]]
id = "beetles"
question = "What do genomes tell about desert beetles?"
public_queries = ["beetle genome"]
"""
ABSTRACTS = (
    "Verified Dafny programs check robot plans before they run.",
    "Dafny proofs of robot plan checkers.",
    "Desert beetle genome sequencing.",
    "Robot plans checked by runtime monitors.",
)


def catalogue(app: AppContext) -> list[str]:
    return [
        record_collected_paper(
            app.connection,
            CollectedPaperRecord(
                provider="arxiv",
                provider_paper_id=f"2401.0000{number}v1",
                title=f"Paper {number}",
                authors=("A. Author",),
                abstract=abstract,
                first_published_date="2024-01-02",
                latest_revision_date=None,
                source_version=None,
                discovery_route="fixture:feedback-test",
            ),
        ).paper_id
        for number, abstract in enumerate(ABSTRACTS)
    ]


def feedback(app: AppContext, *words: str) -> int:
    return run_feedback_command(app, build_argument_parser().parse_args(["feedback", *words]))


def relevance_hash(app: AppContext, topic_key: str) -> str:
    return next(topic.relevance_sha256 for topic in app.load_active_topics() if topic.topic_key == topic_key)


def screen(app: AppContext, moment: datetime = datetime(2026, 12, 10, tzinfo=UTC)) -> None:
    """One screening that promotes by the ranking alone: no model has rated these papers."""
    topics = app.load_active_topics()
    with promotion_without_ratings():
        run_screening_and_promotion(
            app.connection,
            topics,
            app.config.screening,
            embedding_model_dir=app.config.embedding_model_dir,
            max_attempts_per_job=app.config.worker.max_attempts_per_job,
            active_seed_paper_ids=load_active_seed_library_paper_ids(app.connection, topics),
            report_timezone=app.config.report_timezone,
            triage_settings=app.config.triage,
            moment=moment,
        )


@pytest.fixture
def app(tmp_path):
    app = build_in_process_app(
        tmp_path / "home",
        topics_toml=TWO_TOPICS,
        config_replacements={
            "daily_promotion_limit = 30": "daily_promotion_limit = 0",
        },
    )
    yield app
    app.close()


def test_relevant_and_not_relevant_verdicts_are_stored_and_do_not_change_the_relevance_hash(app, capsys):
    paper_ids = catalogue(app)
    hash_before = relevance_hash(app, "verification")
    assert feedback(app, paper_ids[0], "relevant", "--note", "exactly my question") == 0
    assert feedback(app, "arxiv:2401.00003", "not-relevant", "--topic", "verification") == 0
    assert relevance_hash(app, "verification") == hash_before
    rows = app.connection.execute("SELECT paper_id, topic_id, verdict, note, given_by FROM paper_feedback").fetchall()
    assert [tuple(row) for row in rows] == [
        (paper_ids[0], None, "relevant", "exactly my question", "cli"),
        (paper_ids[3], topic_id_by_key(app.connection, "verification"), "not_relevant", None, "cli"),
    ]
    capsys.readouterr()
    assert feedback(app, "list") == 0
    listing = capsys.readouterr().out
    assert "not_relevant  verification" in listing and "relevant      every topic" in listing


def test_the_latest_verdict_per_paper_and_topic_counts(app):
    paper_ids = catalogue(app)
    feedback(app, paper_ids[1], "relevant")
    feedback(app, paper_ids[1], "not-relevant", "--topic", "verification")
    verification_id = topic_id_by_key(app.connection, "verification")
    beetles_id = topic_id_by_key(app.connection, "beetles")
    effective = {
        (item.topic_id, item.paper_id): item.verdict
        for item in load_effective_feedback(app.connection, (verification_id, beetles_id))
    }
    assert effective[(verification_id, paper_ids[1])] == FeedbackVerdict.NOT_RELEVANT
    assert effective[(beetles_id, paper_ids[1])] == FeedbackVerdict.RELEVANT  # the topic-wide verdict still holds


def test_seed_adds_an_example_paper_through_the_topic_operations_and_changes_the_relevance_hash(app):
    paper_ids = catalogue(app)
    hash_before = relevance_hash(app, "verification")
    with pytest.raises(TopicChangeRejected, match="a seed belongs to one topic"):
        feedback(app, paper_ids[0], "seed")  # two active topics: which one?
    assert feedback(app, paper_ids[0], "seed", "--topic", "verification") == 0
    assert [tuple(row) for row in app.connection.execute("SELECT identifier, added_by FROM topic_seed_papers")] == [
        ("arxiv:2401.00000", "cli")
    ]
    assert relevance_hash(app, "verification") != hash_before
    assert app.connection.execute("SELECT verdict FROM paper_feedback").fetchone()[0] == "seed"
    with pytest.raises(TopicChangeRejected, match="no paper"):
        feedback(app, "arxiv:2999.99999", "relevant")


def test_feedback_reaches_the_ranker_as_the_feedback_similarity_signal(app):
    paper_ids = catalogue(app)
    screen(app)
    assert {row[0] for row in app.connection.execute("SELECT feedback_similarity FROM candidate_topic_scores")} == {
        None
    }
    feedback(app, paper_ids[0], "relevant", "--topic", "verification")
    feedback(app, paper_ids[2], "not-relevant", "--topic", "verification")
    screen(app)  # the feedback is part of the topic's fingerprint: its candidates are rescored
    similarity = dict(
        app.connection.execute(
            "SELECT paper_id, feedback_similarity FROM candidate_topic_scores WHERE topic_id = ?",
            (topic_id_by_key(app.connection, "verification"),),
        ).fetchall()
    )
    assert all(value is not None for value in similarity.values())
    assert similarity[paper_ids[1]] > similarity[paper_ids[3]]  # closer to the relevant Dafny paper
    beetles_similarity = {
        row[0]
        for row in app.connection.execute(
            "SELECT feedback_similarity FROM candidate_topic_scores WHERE topic_id = ?",
            (topic_id_by_key(app.connection, "beetles"),),
        )
    }
    assert beetles_similarity == {None}  # verdicts for one topic do not reach another


def test_explain_prints_the_stored_signals_fusion_and_promotion(tmp_path, capsys):
    app = build_in_process_app(tmp_path / "home", topics_toml=TWO_TOPICS)
    paper_ids = catalogue(app)
    screen(app)
    capsys.readouterr()
    assert run_explain_command(app, argparse.Namespace(paper_reference=paper_ids[0], topic_key="verification")) == 0
    output = capsys.readouterr().out
    assert "Topic verification (active): fused score" in output and "by weighted" in output
    for signal_name in ("question_similarity", "lexical_relevance", "citation_prior"):
        assert signal_name in output
    assert "learned fusion: weighted (too few labels" in output
    assert "Promotion: topic_share" in output and "pool %" in output
    app.close()


def test_a_near_cutoff_promotion_of_an_earlier_version_is_explained_and_counts_against_the_day(tmp_path, capsys):
    app = build_in_process_app(tmp_path / "home", topics_toml=TWO_TOPICS)
    paper_ids = catalogue(app)
    moment = datetime(2026, 12, 10, 12, tzinfo=UTC)
    screen(app, moment)
    promoted_today = count_screening_promotions_today(app.connection, moment, app.config.report_timezone)
    app.connection.execute(
        """UPDATE paper_promotions SET promotion_reason = 'near_cutoff', explanation_json = json_set(explanation_json,
               '$.diversity', 0.3, '$.redundancy', 0.25, '$.selection_value', 0.625) WHERE paper_id = ?""",
        (paper_ids[0],),
    )
    app.connection.commit()
    assert (
        promoted_today
        == len(paper_ids)
        == count_screening_promotions_today(app.connection, moment, app.config.report_timezone)
    )
    capsys.readouterr()
    assert run_explain_command(app, argparse.Namespace(paper_reference=paper_ids[0], topic_key=None)) == 0
    output = capsys.readouterr().out
    assert "Promotion: near_cutoff at " in output
    assert "diversity 0.300: redundancy 0.250" in output and "selection value 0.625" in output
    app.close()


def test_verdicts_for_an_archived_topic_never_count_for_another_topic(app):
    paper_ids = catalogue(app)
    feedback(app, paper_ids[0], "relevant", "--topic", "verification")
    old_topic_id = topic_id_by_key(app.connection, "verification")
    apply_test_topics(app.connection, TWO_TOPICS.replace('id = "verification"', 'id = "verification-two"'))
    new_topic_id = topic_id_by_key(app.connection, "verification-two")
    assert new_topic_id != old_topic_id
    assert load_effective_feedback(app.connection, (new_topic_id, topic_id_by_key(app.connection, "beetles"))) == []


def test_the_learned_fusion_is_refitted_only_when_the_topics_labels_change(app):
    paper_ids = catalogue(app)
    verification_id = topic_id_by_key(app.connection, "verification")

    def fitted_at() -> str:
        return app.connection.execute(
            "SELECT fitted_at FROM topic_fusion_fits WHERE topic_id = ?", (verification_id,)
        ).fetchone()[0]

    screen(app, datetime(2026, 12, 10, tzinfo=UTC))
    first_fit = fitted_at()
    screen(app, datetime(2026, 12, 11, tzinfo=UTC))
    assert fitted_at() == first_fit  # same labels: the stored fit is reused
    feedback(app, paper_ids[3], "not-relevant", "--topic", "verification")
    screen(app, datetime(2026, 12, 12, tzinfo=UTC))
    assert fitted_at() == "2026-12-12T00:00:00Z"
    row = app.connection.execute(
        "SELECT decision, not_relevant_labels FROM topic_fusion_fits WHERE topic_id = ?", (verification_id,)
    ).fetchone()
    assert tuple(row) == ("weighted", 1)
