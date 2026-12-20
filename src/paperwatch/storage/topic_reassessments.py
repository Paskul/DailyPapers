"""Which saved readings to re-assess against a new or changed topic (tables `reviews`, `review_topic_assessments`,
`candidate_topic_scores`, `jobs`; read-only).

A reading needs a re-assessment for a topic when the paper's newest review has no assessment answering the topic's
current definition (its relevance hash). The candidates are ranked by the paper's screening score for that topic, so
the best-fitting earlier readings are re-assessed first; the queueing rules are in
paperwatch.pipeline.reading.topic_reassessment.
"""

from __future__ import annotations

import sqlite3

REASSESS_TOPIC_JOB_KIND = "reassess_topic"  # the topic assessor alone, for one saved review and one topic


def count_reassessments_queued(connection: sqlite3.Connection, topic_id: str, topic_relevance_sha256: str) -> int:
    """Re-assessment jobs ever queued for this topic definition, whatever their status."""
    count_row = connection.execute(
        """SELECT COUNT(*) FROM jobs WHERE kind = ?
             AND json_extract(input_json, '$.topic_id') = ?
             AND json_extract(input_json, '$.topic_relevance_sha256') = ?""",
        (REASSESS_TOPIC_JOB_KIND, topic_id, topic_relevance_sha256),
    ).fetchone()
    return int(count_row[0])


def load_reviews_to_reassess(
    connection: sqlite3.Connection, topic_id: str, topic_relevance_sha256: str, limit: int
) -> list[str]:
    """Review ids, best screening score for the topic first: each paper's newest review that has no assessment for
    this topic definition and no re-assessment job for it yet. Papers without a screening score for the topic wait."""
    return [
        row["review_id"]
        for row in connection.execute(
            """SELECT review.review_id FROM reviews AS review
               JOIN candidate_topic_scores AS score ON score.paper_id = review.paper_id AND score.topic_id = :topic
               WHERE review.paper_id NOT IN (SELECT paper_id FROM paper_withdrawals)
                 AND review.review_id = (SELECT newest.review_id FROM reviews AS newest
                                         WHERE newest.paper_id = review.paper_id
                                         ORDER BY newest.completed_at DESC, newest.review_id DESC LIMIT 1)
                 AND NOT EXISTS (SELECT 1 FROM review_topic_assessments AS assessment
                                 WHERE assessment.review_id = review.review_id AND assessment.topic_id = :topic
                                   AND assessment.topic_relevance_sha256 = :relevance)
                 AND NOT EXISTS (SELECT 1 FROM jobs WHERE jobs.kind = :kind
                                   AND json_extract(jobs.input_json, '$.review_id') = review.review_id
                                   AND json_extract(jobs.input_json, '$.topic_id') = :topic
                                   AND json_extract(jobs.input_json, '$.topic_relevance_sha256') = :relevance)
               ORDER BY score.unnormalized_score DESC, review.paper_id
               LIMIT :limit""",
            {
                "topic": topic_id,
                "relevance": topic_relevance_sha256,
                "kind": REASSESS_TOPIC_JOB_KIND,
                "limit": limit,
            },
        )
    ]
