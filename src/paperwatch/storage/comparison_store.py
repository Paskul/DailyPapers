"""The reads behind comparisons: which reviews still need a comparison job, the review fields a comparison reads,
and the latest reviews of other papers that a review can be compared with (tables `jobs`, `reviews`,
`review_topic_assessments`, `candidate_topic_scores`; read-only on `papers`, `paper_editions`).

Queueing and ranking are in `paperwatch.pipeline.comparisons` and `paperwatch.pipeline.reading.comparison_anchors`;
the comparison records themselves are written by `research_graph.record_comparison`.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from paperwatch.storage.jobs import COMPARE_REVIEWS_JOB_KIND


@dataclass(frozen=True)
class ReviewForComparisonQueue:
    """The review fields that decide whether and with what a review is compared."""

    review_id: str
    paper_id: str
    review_json: str


@dataclass(frozen=True)
class ReviewForComparisonInput:
    """A review with its paper's title and date, as the comparison role reads it. The title is untrusted text."""

    review_id: str
    coverage: str
    review_json: str
    title: str
    first_published_date: str | None


@dataclass(frozen=True)
class ComparableReviewCandidate:
    """The latest review of another paper with its newest assessment of one topic. Texts are untrusted."""

    review_id: str
    review_json: str
    title: str
    first_published_date: str | None
    edition_title: str | None
    edition_abstract: str | None
    topic_score: float
    assessment_json: str


def count_comparison_jobs_created_since(connection: sqlite3.Connection, since: str) -> int:
    """Comparison jobs created at or after `since` (a stored UTC timestamp)."""
    return int(
        connection.execute(
            "SELECT COUNT(*) FROM jobs WHERE kind = ? AND created_at >= ?", (COMPARE_REVIEWS_JOB_KIND, since)
        ).fetchone()[0]
    )


def review_has_comparison_job(connection: sqlite3.Connection, review_id: str) -> bool:
    """True if any comparison job, in any state, involves the review."""
    return (
        connection.execute(
            """SELECT 1 FROM jobs WHERE kind = ? AND (json_extract(input_json, '$.review_id_a') = ?
                                                 OR json_extract(input_json, '$.review_id_b') = ?) LIMIT 1""",
            (COMPARE_REVIEWS_JOB_KIND, review_id, review_id),
        ).fetchone()
        is not None
    )


def load_review_for_comparison_queue(connection: sqlite3.Connection, review_id: str) -> ReviewForComparisonQueue | None:
    row = connection.execute(
        "SELECT review_id, paper_id, review_json FROM reviews WHERE review_id = ?", (review_id,)
    ).fetchone()
    if row is None:
        return None
    return ReviewForComparisonQueue(
        review_id=row["review_id"], paper_id=row["paper_id"], review_json=row["review_json"]
    )


def load_review_ids_without_comparison_job_since(connection: sqlite3.Connection, since: str) -> list[str]:
    """Reviews completed at or after `since` that are in no comparison job, newest first."""
    return [
        row["review_id"]
        for row in connection.execute(
            """SELECT review.review_id FROM reviews AS review WHERE review.completed_at >= ?
             AND NOT EXISTS (SELECT 1 FROM jobs WHERE jobs.kind = ?
                             AND (json_extract(jobs.input_json, '$.review_id_a') = review.review_id
                                  OR json_extract(jobs.input_json, '$.review_id_b') = review.review_id))
           ORDER BY review.completed_at DESC, review.review_id""",
            (since, COMPARE_REVIEWS_JOB_KIND),
        )
    ]


def load_review_for_comparison_input(connection: sqlite3.Connection, review_id: str) -> ReviewForComparisonInput | None:
    row = connection.execute(
        """SELECT review.review_id, review.coverage, review.review_json, paper.title, paper.first_published_date
           FROM reviews AS review JOIN papers AS paper ON paper.paper_id = review.paper_id
           WHERE review.review_id = ?""",
        (review_id,),
    ).fetchone()
    if row is None:
        return None
    return ReviewForComparisonInput(
        review_id=row["review_id"],
        coverage=row["coverage"],
        review_json=row["review_json"],
        title=row["title"],
        first_published_date=row["first_published_date"],
    )


def load_screened_closest_seed_ids_json(connection: sqlite3.Connection, paper_id: str, topic_id: str) -> str | None:
    """The JSON list of seed ids closest to the paper that screening stored for the topic, or None if not screened."""
    row = connection.execute(
        "SELECT closest_seed_ids_json FROM candidate_topic_scores WHERE paper_id = ? AND topic_id = ?",
        (paper_id, topic_id),
    ).fetchone()
    return None if row is None else str(row["closest_seed_ids_json"])


def load_comparable_review_candidates(
    connection: sqlite3.Connection, paper_id: str, topic_id: str, *, as_of: str | None = None
) -> list[ComparableReviewCandidate]:
    """The latest review of every other, not withdrawn paper with the newest assessment of the topic. Unordered;
    the caller filters and ranks them. With `as_of` (a stored UTC timestamp), only reviews completed and
    assessments made before it count."""
    return [
        ComparableReviewCandidate(
            review_id=row["review_id"],
            review_json=row["review_json"],
            title=row["title"],
            first_published_date=row["first_published_date"],
            edition_title=row["edition_title"],
            edition_abstract=row["edition_abstract"],
            topic_score=row["topic_score"],
            assessment_json=row["assessment_json"],
        )
        for row in connection.execute(
            """SELECT review.review_id, review.review_json, paper.title, paper.first_published_date,
                      edition.title AS edition_title, edition.abstract AS edition_abstract,
                      assessment.topic_score, assessment.assessment_json
               FROM reviews AS review
               JOIN papers AS paper ON paper.paper_id = review.paper_id
               LEFT JOIN paper_editions AS edition ON edition.edition_id = review.edition_id
               JOIN review_topic_assessments AS assessment ON assessment.review_id = review.review_id
                    AND assessment.topic_id = :topic_id
               WHERE review.paper_id != :paper_id
                 AND review.paper_id NOT IN (SELECT paper_id FROM paper_withdrawals)
                 AND review.review_id = (SELECT newest.review_id FROM reviews AS newest
                                         WHERE newest.paper_id = review.paper_id
                                           AND (:as_of IS NULL OR newest.completed_at < :as_of)
                                         ORDER BY newest.completed_at DESC, newest.review_id DESC LIMIT 1)
                 AND assessment.assessed_at = (SELECT MAX(newer.assessed_at) FROM review_topic_assessments AS newer
                                               WHERE newer.review_id = assessment.review_id
                                                 AND newer.topic_id = assessment.topic_id
                                                 AND (:as_of IS NULL OR newer.assessed_at < :as_of))""",
            {"topic_id": topic_id, "paper_id": paper_id, "as_of": as_of},
        ).fetchall()
    ]
