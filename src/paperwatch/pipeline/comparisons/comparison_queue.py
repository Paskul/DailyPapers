"""Queue comparisons of two completed reviews on the same question.

"Queue one comparison when two completed reviews address the same question and have comparable assumptions,
guarantees, or evaluation settings. Prefer the closest reviewed neighbor and cap new comparison jobs at five per day."
For a review R (the newest review of its paper):
  1. the questions R addresses: topics whose newest assessment of R rated question_fit >= 2, best score first;
  2. for each, R's neighbours: the newest reviews of other papers that also rated question_fit >= 2 for that topic,
     nearest first by the cached screening embeddings (paperwatch.pipeline.reading.comparison_anchors.rank_comparable_reviews;
     nothing is embedded here, so the worker can do it);
  3. the first neighbour sharing at least comparisons.minimum_shared_evidence_dimensions (evidence_dimensions.py)
     is R's comparison partner. If that pair is already queued or compared, R is done: one comparison per review.
A review that already takes part in any comparison job (queued by itself or by a later neighbour) gets no further
one, even when a closer neighbour is reviewed later; that neighbour's own commit may still pair with it.
The job key is the comparison key (topic, question hash, sorted pair of review ids), so the same pair is compared
once whichever review found it first. At most comparisons.daily_comparison_jobs jobs are created per day, counted
from the jobs table (so the cap holds across restarts). The worker queues for each new review in the review's own
commit; `collect` sweeps recent reviews the cap held back.
Only a review that a report will show is given a comparison: its best topic score (the newest assessments of the
active topics, rounded, as pipeline/reporting/report_selection.py reads them) must reach
report.minimum_reading_priority, otherwise the daily limit would go to whichever low-scoring reviews finished first.
Its partner need not reach it. The sweep takes its candidates best score first, then newest, so a review that a
re-assessment lifts over the threshold is picked up there.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from paperwatch.config import ComparisonSettings
from paperwatch.core.clock import day_start_timestamp_at, format_utc_timestamp
from paperwatch.core.topic_records import ActiveTopic
from paperwatch.pipeline.comparisons.evidence_dimensions import shared_evidence_dimensions
from paperwatch.pipeline.reading.comparison_anchors import CachedVectorLookup, rank_comparable_reviews
from paperwatch.storage.comparison_store import (
    count_comparison_jobs_created_since,
    load_review_for_comparison_queue,
    load_review_ids_without_comparison_job_since,
    review_has_comparison_job,
)
from paperwatch.storage.dispatch_order import dispatch_order_for_comparison
from paperwatch.storage.jobs import COMPARE_REVIEWS_JOB_KIND, enqueue_job_if_absent
from paperwatch.storage.reading_queue import select_edition_to_read
from paperwatch.storage.research_graph import build_comparison_key
from paperwatch.storage.reviews import load_latest_review_id_of_paper, load_latest_topic_assessments

MINIMUM_QUESTION_FIT_FOR_COMPARISON = 2


def compute_question_sha256(question_text: str) -> str:
    return hashlib.sha256(question_text.encode("utf-8")).hexdigest()


def build_compare_reviews_job_key(comparison_key: str) -> str:
    return f"{COMPARE_REVIEWS_JOB_KIND}:{comparison_key}"


@dataclass(frozen=True)
class ComparisonJobInput:
    topic_id: str
    question_sha256: str
    review_id_a: str  # the lower review id of the pair
    review_id_b: str
    shared_dimensions: tuple[str, ...]

    def to_payload(self) -> dict[str, Any]:
        return {
            "topic_id": self.topic_id,
            "question_sha256": self.question_sha256,
            "review_id_a": self.review_id_a,
            "review_id_b": self.review_id_b,
            "shared_dimensions": list(self.shared_dimensions),
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> ComparisonJobInput:
        return cls(
            payload["topic_id"],
            payload["question_sha256"],
            payload["review_id_a"],
            payload["review_id_b"],
            tuple(payload.get("shared_dimensions", [])),
        )

    @property
    def comparison_key(self) -> str:
        return build_comparison_key(self.topic_id, self.question_sha256, self.review_id_a, self.review_id_b)


@dataclass(frozen=True)
class ComparisonQueueSettings:
    """What queueing a comparison needs: the comparisons section (daily limit, sweep window, shared evidence), the
    topics whose questions comparisons answer, the identity of the screening embedder whose cached vectors rank the
    comparable reviews, the attempt limit of the queued jobs, report.minimum_reading_priority, the best topic score a
    review needs to be given a comparison, and the report timezone, which decides when the limit's day began."""

    comparisons: ComparisonSettings
    topics: tuple[ActiveTopic, ...]
    embedder_identity: str
    max_attempts_per_job: int
    minimum_reading_priority: int
    report_timezone: ZoneInfo


def count_comparison_jobs_created_today(
    connection: sqlite3.Connection, moment: datetime, report_timezone: ZoneInfo
) -> int:
    return count_comparison_jobs_created_since(connection, day_start_timestamp_at(moment, report_timezone))


def _daily_limit_is_reached(
    connection: sqlite3.Connection, queue_settings: ComparisonQueueSettings, moment: datetime
) -> bool:
    created_today = count_comparison_jobs_created_today(connection, moment, queue_settings.report_timezone)
    return created_today >= queue_settings.comparisons.daily_comparison_jobs


def best_reportable_score(
    connection: sqlite3.Connection, topics: tuple[ActiveTopic, ...], review_id: str
) -> int | None:
    """The review's best score among the newest assessments of the given topics, rounded as the report's selection
    rounds it; None when no such topic rated it."""
    topic_ids = {topic.topic_id for topic in topics}
    scores = [
        assessment.priority_score_out_of_100
        for assessment in load_latest_topic_assessments(connection, review_id)
        if assessment.topic_id in topic_ids
    ]
    return round(max(scores)) if scores else None


def reaches_report_threshold(best_score: int | None, minimum_reading_priority: int) -> bool:
    """The report's rule: an unrated review reaches the threshold only when it is 0."""
    if best_score is None:
        return minimum_reading_priority <= 0
    return best_score >= minimum_reading_priority


def queue_comparison_for_review(
    connection: sqlite3.Connection, queue_settings: ComparisonQueueSettings, review_id: str, moment: datetime
) -> str | None:
    """Queue the review's comparison with its closest comparable neighbour, if the daily limit allows and the review's
    best topic score reaches the report's threshold. Call inside a write transaction. Returns the new job's
    comparison key, or None if nothing was queued."""
    if _daily_limit_is_reached(connection, queue_settings, moment):
        return None
    if review_has_comparison_job(connection, review_id):
        return None
    review_row = load_review_for_comparison_queue(connection, review_id)
    if review_row is None or load_latest_review_id_of_paper(connection, review_row.paper_id) != review_id:
        return None
    if not reaches_report_threshold(
        best_reportable_score(connection, queue_settings.topics, review_id), queue_settings.minimum_reading_priority
    ):
        return None
    topic_by_id = {topic.topic_id: topic for topic in queue_settings.topics}
    addressed_assessments = sorted(
        (
            assessment
            for assessment in load_latest_topic_assessments(connection, review_id)
            if assessment.question_fit >= MINIMUM_QUESTION_FIT_FOR_COMPARISON and assessment.topic_id in topic_by_id
        ),
        key=lambda assessment: (-assessment.priority_score_out_of_100, assessment.topic_id),
    )
    if not addressed_assessments:
        return None
    review_content = json.loads(review_row.review_json)
    vector_lookup = CachedVectorLookup(connection, queue_settings.embedder_identity)
    edition_row = select_edition_to_read(connection, review_row.paper_id)
    paper_vector = (
        vector_lookup.vector_for_document(edition_row.title, edition_row.abstract) if edition_row is not None else None
    )
    for assessment in addressed_assessments:
        for neighbour_row in rank_comparable_reviews(
            connection, vector_lookup, paper_vector, review_row.paper_id, assessment.topic_id
        ):
            shared_dimensions = shared_evidence_dimensions(review_content, json.loads(neighbour_row.review_json))
            if len(shared_dimensions) < queue_settings.comparisons.minimum_shared_evidence_dimensions:
                continue
            lower_review_id, higher_review_id = sorted((review_id, neighbour_row.review_id))
            job_input = ComparisonJobInput(
                topic_id=assessment.topic_id,
                question_sha256=compute_question_sha256(topic_by_id[assessment.topic_id].question_for_models),
                review_id_a=lower_review_id,
                review_id_b=higher_review_id,
                shared_dimensions=tuple(shared_dimensions),
            )
            was_added = enqueue_job_if_absent(
                connection,
                job_key=build_compare_reviews_job_key(job_input.comparison_key),
                kind=COMPARE_REVIEWS_JOB_KIND,
                paper_id=None,
                input_version=job_input.comparison_key,
                input_payload=job_input.to_payload(),
                dispatch_order=dispatch_order_for_comparison(len(shared_dimensions)),
                max_attempts=queue_settings.max_attempts_per_job,
            )
            return job_input.comparison_key if was_added else None  # the closest comparable neighbour only
    return None


def queue_comparisons_for_recent_reviews(
    connection: sqlite3.Connection, queue_settings: ComparisonQueueSettings, moment: datetime
) -> int:
    """`collect`'s sweep: reviews completed in the last comparisons.sweep_reviews_completed_within_days that are in no
    comparison job yet and reach the report's threshold, best score first, then newest, until today's limit is used.
    Call inside a write transaction."""
    since = format_utc_timestamp(
        moment - timedelta(days=queue_settings.comparisons.sweep_reviews_completed_within_days)
    )
    best_score_by_review_id = {
        review_id: best_reportable_score(connection, queue_settings.topics, review_id)
        for review_id in load_review_ids_without_comparison_job_since(connection, since)  # newest first
    }
    review_ids = sorted(  # stable: equal scores stay newest first
        (
            review_id
            for review_id, best_score in best_score_by_review_id.items()
            if reaches_report_threshold(best_score, queue_settings.minimum_reading_priority)
        ),
        key=lambda review_id: -(best_score_by_review_id[review_id] or 0),
    )
    queued_count = 0
    for review_id in review_ids:
        if _daily_limit_is_reached(connection, queue_settings, moment):
            break
        queued_count += queue_comparison_for_review(connection, queue_settings, review_id, moment) is not None
    return queued_count
