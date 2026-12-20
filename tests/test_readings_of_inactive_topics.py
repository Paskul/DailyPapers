"""Readings follow the topics that promoted their papers: pausing every such topic holds the paper's queued reading
(the worker does not claim it, `status` can count it) and resuming releases it in its old place; archiving or
replacing ends it with a reason; a paper promoted for two topics is read while one of them is active; and a new
edition queues a reading only while a promoting topic is active."""

from __future__ import annotations

from datetime import UTC, datetime

from conftest import build_in_process_app, topic_id_by_key

from paperwatch.core.paper_records import CollectedPaperRecord
from paperwatch.pipeline.page_ingestion import ingest_records_with_checkpoints
from paperwatch.storage.database import write_transaction
from paperwatch.storage.dispatch_order import dispatch_order_for_promoted_paper
from paperwatch.storage.jobs import claim_next_due_job, find_next_job_due_time
from paperwatch.storage.promotions import PromotionScoreRecord, queue_reading_and_mark_paper, record_promotion
from paperwatch.storage.reading_queue import (
    READING_ENDED_FOR_ARCHIVED_TOPICS,
    count_readings_held_for_inactive_topics,
)
from paperwatch.storage.schedule_history import count_jobs_due_at
from paperwatch.topics.topic_operations import (
    TopicContent,
    archive_topic,
    pause_topic,
    replace_topic,
    resume_topic,
)

TWO_TOPICS = """
[[topics]]
id = "team-safety"
question = "SYNTHETIC: which monitors keep robot teams safe?"
public_queries = ["runtime assurance"]

[[topics]]
id = "exit-planning"
question = "SYNTHETIC: how do planners keep marked exits free?"
public_queries = ["exit planning"]
"""
PROMOTED_AT = datetime(2026, 12, 18, tzinfo=UTC)


def synthetic_record(number: int, version: int = 1) -> CollectedPaperRecord:
    return CollectedPaperRecord(
        provider="arxiv",
        provider_paper_id=f"2608.{number:05d}v{version}",
        title=f"Synthetic paper {number}",
        authors=("A. Synthetic",),
        abstract=f"SYNTHETIC abstract of paper {number}, version {version}.",
        first_published_date="2026-08-01",
        latest_revision_date=None if version == 1 else "2026-12-01",
        source_version=f"v{version}",
        discovery_route="test:arxiv-feed",
    )


def ingest(app, record: CollectedPaperRecord):
    return ingest_records_with_checkpoints(
        app.connection, [record], admission_limit=None, active_seed_paper_ids=frozenset(), max_attempts_per_job=3
    )


def promote_and_queue(app, number: int, selecting_topic_key: str, best_topic_key: str | None = None, score=0.9):
    """Catalog a paper, promote it for the given topics, and queue its reading. Returns the paper id."""
    paper_id = ingest(app, synthetic_record(number)).catalogued_paper_ids[0]
    selecting_topic_id = topic_id_by_key(app.connection, selecting_topic_key)
    best_topic_id = topic_id_by_key(app.connection, best_topic_key or selecting_topic_key)
    dispatch_order = dispatch_order_for_promoted_paper("2026-08-01", score, PROMOTED_AT)
    with write_transaction(app.connection):
        record_promotion(
            app.connection,
            paper_id,
            "topic_share",
            selecting_topic_id,
            best_topic_id,
            PromotionScoreRecord(score, score, 10),
            dispatch_order,
            PROMOTED_AT,
        )
        assert queue_reading_and_mark_paper(app.connection, paper_id, dispatch_order, 3)
    return paper_id


def build_app_with_empty_queue(tmp_path):
    app = build_in_process_app(tmp_path / "home", topics_toml=TWO_TOPICS)
    app.connection.execute("UPDATE jobs SET status = 'done'")  # only the readings these tests queue
    return app


def claimed_paper_ids(app) -> list[str | None]:
    claimed: list[str | None] = []
    while (claimed_job := claim_next_due_job(app.connection, lease_duration_seconds=60)) is not None:
        claimed.append(claimed_job.paper_id)
    return claimed


def test_pausing_the_promoting_topic_holds_its_readings_and_resuming_releases_them_in_their_old_order(tmp_path):
    app = build_app_with_empty_queue(tmp_path)
    first_paper = promote_and_queue(app, 1, "team-safety", score=0.95)
    second_paper = promote_and_queue(app, 2, "team-safety", score=0.5)
    other_topic_paper = promote_and_queue(app, 3, "exit-planning", score=0.1)

    pause_topic(app.connection, "team-safety", created_by="cli")
    assert count_readings_held_for_inactive_topics(app.connection) == 2
    assert count_jobs_due_at(app.connection, datetime.now(UTC)) == 1  # `run --once` does not wait for held readings
    assert claimed_paper_ids(app) == [other_topic_paper]
    assert find_next_job_due_time(app.connection) is not None  # the claimed reading's lease

    resume_topic(app.connection, "team-safety", created_by="cli")
    assert count_readings_held_for_inactive_topics(app.connection) == 0
    assert claimed_paper_ids(app) == [first_paper, second_paper]
    app.close()


def test_a_paper_promoted_for_two_topics_is_read_while_one_of_them_is_active(tmp_path):
    app = build_app_with_empty_queue(tmp_path)
    paper_id = promote_and_queue(app, 1, "team-safety", best_topic_key="exit-planning")
    pause_topic(app.connection, "team-safety", created_by="cli")
    assert count_readings_held_for_inactive_topics(app.connection) == 0
    pause_topic(app.connection, "exit-planning", created_by="cli")
    assert count_readings_held_for_inactive_topics(app.connection) == 1
    archive_topic(app.connection, "team-safety", created_by="cli")  # the paused topic may still come back
    assert app.connection.execute("SELECT status FROM jobs WHERE paper_id = ?", (paper_id,)).fetchone()[0] == "queued"
    resume_topic(app.connection, "exit-planning", created_by="cli")
    assert claimed_paper_ids(app) == [paper_id]
    app.close()


def test_archiving_or_replacing_the_promoting_topic_ends_its_queued_readings_with_a_reason(tmp_path):
    app = build_app_with_empty_queue(tmp_path)
    archived_paper = promote_and_queue(app, 1, "team-safety")
    replaced_paper = promote_and_queue(app, 2, "exit-planning")
    running_paper = promote_and_queue(app, 3, "exit-planning", score=0.99)
    running_job = claim_next_due_job(app.connection, lease_duration_seconds=60)
    assert running_job is not None and running_job.paper_id == running_paper

    archive_topic(app.connection, "team-safety", created_by="cli")
    replace_topic(
        app.connection, "exit-planning", TopicContent(question="SYNTHETIC: another interest"), created_by="cli"
    )

    jobs = {
        row["paper_id"]: (row["status"], row["last_error"])
        for row in app.connection.execute("SELECT paper_id, status, last_error FROM jobs WHERE paper_id IS NOT NULL")
    }
    assert jobs[archived_paper] == ("done", READING_ENDED_FOR_ARCHIVED_TOPICS)
    assert jobs[replaced_paper] == ("done", READING_ENDED_FOR_ARCHIVED_TOPICS)
    assert jobs[running_paper] == ("running", None)  # a running reading finishes
    statuses = dict(app.connection.execute("SELECT paper_id, status FROM papers").fetchall())
    assert statuses[archived_paper] == statuses[replaced_paper] == "waiting_input"
    app.close()


def test_a_new_edition_queues_a_reading_only_while_a_promoting_topic_is_active(tmp_path):
    app = build_app_with_empty_queue(tmp_path)
    kept_paper = promote_and_queue(app, 1, "exit-planning")
    replaced_paper = promote_and_queue(app, 2, "team-safety")
    app.connection.execute("UPDATE jobs SET status = 'done'")  # both first editions were read
    replace_topic(app.connection, "team-safety", TopicContent(question="SYNTHETIC: another interest"), created_by="cli")

    assert ingest(app, synthetic_record(2, version=2)).review_jobs_queued == 0
    assert ingest(app, synthetic_record(1, version=2)).review_jobs_queued == 1
    queued = [row[0] for row in app.connection.execute("SELECT paper_id FROM jobs WHERE status = 'queued'")]
    assert queued == [kept_paper] and replaced_paper not in queued
    app.close()
