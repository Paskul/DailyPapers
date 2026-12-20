"""Re-assessment of saved readings when a topic is added, replaced, or its relevance changes.

A new or changed topic has no assessment of the papers read before it. `collect` queues one `reassess_topic` job per
saved reading for the best-scoring of them (screening score for that topic), up to
reading.reassessments_per_topic_change per topic definition. The job runs the topic assessor alone over the saved
review, against that one topic; nothing is read again. The jobs are claimed after every new reading (class 3, below
the important references). A job whose topic is no longer active, or whose definition changed again, ends without a
model call; the next `collect` queues the new definition's re-assessments.

The assessment is stored with `reassessment = 1`. The daily report lists an earlier reading that now qualifies with
the label "earlier reading, re-assessed".
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from paperwatch.config import ReadingSettings, ScreeningSettings
from paperwatch.core.clock import utc_now_timestamp
from paperwatch.core.reading_priority import SCORE_SCALE_PRIORITY_0_TO_100
from paperwatch.core.topic_records import ActiveTopic
from paperwatch.pipeline.model_work_context import ModelWorkContext
from paperwatch.pipeline.reading.comparison_anchors import assessable_topic_profiles
from paperwatch.pipeline.reading.reading_pipeline import CompletedTopicAssessment, assess_reading_against_topics
from paperwatch.roles.topic_assessor import TOPIC_ASSESSOR_ROLE, TOPIC_ASSESSOR_ROLE_NAME
from paperwatch.storage.catalog import load_edition
from paperwatch.storage.dispatch_order import JobDispatchOrder, JobPriorityClass
from paperwatch.storage.jobs import enqueue_job_if_absent
from paperwatch.storage.reviews import insert_topic_assessment, load_review
from paperwatch.storage.topic_reassessments import (
    REASSESS_TOPIC_JOB_KIND,
    count_reassessments_queued,
    load_reviews_to_reassess,
)
from paperwatch.topics.research_profile import build_research_profiles

# Below every reading: class 3 is the lowest reading class, and a negative order puts these after its references.
REASSESSMENT_ORDER_OFFSET = -1_000_000.0


@dataclass(frozen=True)
class ReassessmentJobInput:
    review_id: str
    topic_id: str
    topic_relevance_sha256: str

    def to_payload(self) -> dict[str, Any]:
        return {
            "review_id": self.review_id,
            "topic_id": self.topic_id,
            "topic_relevance_sha256": self.topic_relevance_sha256,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> ReassessmentJobInput:
        return cls(payload["review_id"], payload["topic_id"], payload["topic_relevance_sha256"])


def queue_topic_reassessments(
    connection: sqlite3.Connection,
    topics: tuple[ActiveTopic, ...],
    *,
    reassessments_per_topic_change: int,
    max_attempts_per_job: int,
) -> int:
    """Queue the re-assessments each assessable topic's current definition still lacks. Call inside a write
    transaction. Returns how many were queued."""
    queued_count = 0
    for profile in assessable_topic_profiles(build_research_profiles(connection, topics)):
        topic = profile.topic
        remaining = reassessments_per_topic_change - count_reassessments_queued(
            connection, topic.topic_id, topic.relevance_sha256
        )
        if remaining <= 0:
            continue
        for rank, review_id in enumerate(
            load_reviews_to_reassess(connection, topic.topic_id, topic.relevance_sha256, remaining)
        ):
            job_input = ReassessmentJobInput(review_id, topic.topic_id, topic.relevance_sha256)
            queued_count += enqueue_job_if_absent(
                connection,
                job_key=f"{REASSESS_TOPIC_JOB_KIND}:{review_id}:{topic.topic_id}:{topic.relevance_sha256[:16]}",
                kind=REASSESS_TOPIC_JOB_KIND,
                paper_id=None,
                input_version=topic.relevance_sha256,
                input_payload=job_input.to_payload(),
                dispatch_order=JobDispatchOrder(
                    JobPriorityClass.IMPORTANT_REFERENCE,
                    within_class_order_primary=REASSESSMENT_ORDER_OFFSET - rank,
                ),
                max_attempts=max_attempts_per_job,
            )
    return queued_count


@dataclass(frozen=True)
class PreparedReassessment:
    job_input: ReassessmentJobInput
    topic_key: str
    assessments: tuple[CompletedTopicAssessment, ...]
    reason_without_model_call: str = ""


def reassess_saved_reading(
    app: ModelWorkContext,
    topics: tuple[ActiveTopic, ...],
    job_input: ReassessmentJobInput,
    *,
    reading_settings: ReadingSettings,
    screening_settings: ScreeningSettings,
    job_id: str | None,
) -> PreparedReassessment:
    """Run the topic assessor over the saved review against the job's topic, if that topic is still active with the
    same definition (else no model call is made)."""
    topic = next((topic for topic in topics if topic.topic_id == job_input.topic_id), None)
    if topic is None:
        return PreparedReassessment(job_input, job_input.topic_id, (), "the topic is no longer active")
    if topic.relevance_sha256 != job_input.topic_relevance_sha256:
        return PreparedReassessment(job_input, topic.topic_key, (), "the topic changed again since it was queued")
    review = load_review(app.connection, job_input.review_id)
    edition = load_edition(app.connection, review.edition_id)
    assessments = assess_reading_against_topics(
        app,
        paper_id=review.paper_id,
        paper_summary={
            "title": edition.title,
            "first_published_date": edition.published_date,
            "coverage": review.coverage,
        },
        review_content=json.loads(review.review_json),
        job_id=job_id,
        topics=(topic,),
        reading_settings=reading_settings,
        screening_settings=screening_settings,
    )
    if not assessments:
        return PreparedReassessment(job_input, topic.topic_key, (), "the topic has no question or seeds to assess")
    return PreparedReassessment(job_input, topic.topic_key, tuple(assessments))


def store_reassessment(connection: sqlite3.Connection, prepared: PreparedReassessment) -> int:
    """Store the new assessments of the saved review. Call inside the job's write transaction."""
    assessed_at = utc_now_timestamp()
    return sum(
        insert_topic_assessment(
            connection,
            review_id=prepared.job_input.review_id,
            topic_id=assessment.topic_id,
            topic_score=assessment.scored.reading_priority_score,
            score_scale=SCORE_SCALE_PRIORITY_0_TO_100,
            assessment=assessment.to_record(),
            role_name=TOPIC_ASSESSOR_ROLE_NAME,
            prompt_version=TOPIC_ASSESSOR_ROLE.prompt_version,
            assessed_at=assessed_at,
            topic_profile_sha256=assessment.topic_profile_sha256,
            topic_relevance_sha256=assessment.topic_relevance_sha256,
            reassessment=True,
        )
        for assessment in prepared.assessments
    )
