"""The reads behind the evaluation tools: model capacity, the hand-label sample, the screening calibration, and the
comparison of readings (read-only on `model_calls`, `reviews`, `jobs`, `candidate_topic_scores`, `paper_promotions`,
`paper_aliases`, `review_topic_assessments`). The arithmetic and the reports are in `paperwatch.pipeline.evaluation`.

A "window" is a pair of stored UTC timestamps, both ends inclusive.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelCallTimings:
    """One model call as the capacity measurement needs it. Timings are None when the backend did not report them."""

    role_name: str
    outcome: str
    duration_seconds: float
    prompt_tokens: int | None
    completion_tokens: int | None
    prompt_seconds: float | None
    generation_seconds: float | None
    cached_prompt_tokens: int | None
    draft_tokens: int | None
    draft_tokens_accepted: int | None


@dataclass(frozen=True)
class CompletedReviewModelUsage:
    """The model time and call count spent on one completed review."""

    coverage: str
    model_seconds: float
    call_count: int


@dataclass(frozen=True)
class UnfinishedReviewJobs:
    """The review jobs that are queued or running: how many, and when the oldest was created."""

    count: int
    oldest_created_at: str | None


def load_model_calls_started_in_window(
    connection: sqlite3.Connection, start_text: str, end_text: str
) -> list[ModelCallTimings]:
    """Every model call started inside the window, ordered by role name."""
    return [
        ModelCallTimings(
            role_name=row["role_name"],
            outcome=row["outcome"],
            duration_seconds=row["duration_seconds"],
            prompt_tokens=row["prompt_tokens"],
            completion_tokens=row["completion_tokens"],
            prompt_seconds=row["prompt_seconds"],
            generation_seconds=row["generation_seconds"],
            cached_prompt_tokens=row["cached_prompt_tokens"],
            draft_tokens=row["draft_tokens"],
            draft_tokens_accepted=row["draft_tokens_accepted"],
        )
        for row in connection.execute(
            """SELECT role_name, outcome, duration_seconds,
                      input_tokens + COALESCE(cache_read_tokens, 0) AS prompt_tokens, output_tokens AS completion_tokens,
                      prompt_seconds, generation_seconds, cache_read_tokens AS cached_prompt_tokens, draft_tokens,
                      draft_tokens_accepted
               FROM model_calls WHERE started_at >= ? AND started_at <= ? ORDER BY role_name""",
            (start_text, end_text),
        )
    ]


def load_completed_review_model_usage(
    connection: sqlite3.Connection, start_text: str, end_text: str
) -> list[CompletedReviewModelUsage]:
    """Reviews completed inside the window that came from a job, with the model time of that job."""
    return [
        CompletedReviewModelUsage(
            coverage=row["coverage"], model_seconds=row["model_seconds"], call_count=row["call_count"]
        )
        for row in connection.execute(
            """SELECT review.coverage, review.job_id,
                      (SELECT COALESCE(SUM(call.duration_seconds), 0) FROM model_calls AS call
                       WHERE call.job_id = review.job_id) AS model_seconds,
                      (SELECT COUNT(*) FROM model_calls AS call WHERE call.job_id = review.job_id) AS call_count
               FROM reviews AS review WHERE review.completed_at >= ? AND review.completed_at <= ?
                 AND review.job_id IS NOT NULL""",
            (start_text, end_text),
        ).fetchall()
    ]


def load_unfinished_review_jobs(connection: sqlite3.Connection) -> UnfinishedReviewJobs:
    row = connection.execute(
        """SELECT COUNT(*) AS queued, MIN(created_at) AS oldest FROM jobs
           WHERE kind = 'review_paper' AND status IN ('queued', 'running', 'waiting_for_batch')"""
    ).fetchone()
    return UnfinishedReviewJobs(count=row["queued"], oldest_created_at=row["oldest"])


def count_papers_with_review_jobs_created_in_window(
    connection: sqlite3.Connection, start_text: str, end_text: str
) -> int:
    """Distinct papers: a queued abstract reading replaced by its full-text reading is one paper, not two."""
    return int(
        connection.execute(
            "SELECT COUNT(DISTINCT paper_id) FROM jobs WHERE kind = 'review_paper' AND created_at >= ? "
            "AND created_at <= ?",
            (start_text, end_text),
        ).fetchone()[0]
    )


def load_topic_paper_ids_by_raw_score(connection: sqlite3.Connection, topic_id: str) -> list[str]:
    """Every paper screened for the topic, highest raw score first."""
    return [
        row["paper_id"]
        for row in connection.execute(
            """SELECT paper_id FROM candidate_topic_scores WHERE topic_id = ?
               ORDER BY unnormalized_score DESC, paper_id""",
            (topic_id,),
        )
    ]


def load_paper_ids_promoted_for_topic_by_screening(connection: sqlite3.Connection, topic_id: str) -> set[str]:
    """Papers promoted with the topic as their best topic, by any reason except a direct request."""
    return {
        row["paper_id"]
        for row in connection.execute(
            "SELECT paper_id FROM paper_promotions WHERE topic_id = ? AND promotion_reason != 'direct'", (topic_id,)
        )
    }


def load_paper_aliases_preferred_first(connection: sqlite3.Connection, paper_id: str) -> list[tuple[str, str]]:
    """The paper's (provider, provider paper id) pairs: arXiv first, then DOI, then the rest."""
    return [
        (row["provider"], row["provider_paper_id"])
        for row in connection.execute(
            """SELECT provider, provider_paper_id FROM paper_aliases WHERE paper_id = ?
                   ORDER BY CASE provider WHEN 'arxiv' THEN 0 WHEN 'doi' THEN 1 ELSE 2 END, provider_paper_id""",
            (paper_id,),
        )
    ]


@dataclass(frozen=True)
class ReviewedPaperTopicScore:
    """A reviewed paper's raw screening score for a topic and the assessor's latest verdict on it."""

    topic_id: str
    topic_key: str  # the user's name of the topic, for display
    paper_id: str
    unnormalized_score: float
    topic_score: float


def load_reviewed_paper_topic_scores(connection: sqlite3.Connection) -> list[ReviewedPaperTopicScore]:
    """One row per (topic, paper with a raw screening score and a review): the score and the newest review's
    latest assessment of the topic, ordered by topic and paper."""
    return [
        ReviewedPaperTopicScore(
            topic_id=row["topic_id"],
            topic_key=row["topic_key"],
            paper_id=row["paper_id"],
            unnormalized_score=row["unnormalized_score"],
            topic_score=row["topic_score"],
        )
        for row in connection.execute(
            """SELECT score.topic_id, topic.topic_key, score.paper_id, score.unnormalized_score, assessment.topic_score
               FROM candidate_topic_scores AS score
               JOIN topics AS topic ON topic.topic_id = score.topic_id
               JOIN reviews AS review ON review.paper_id = score.paper_id
               JOIN review_topic_assessments AS assessment
                 ON assessment.review_id = review.review_id AND assessment.topic_id = score.topic_id
               WHERE score.unnormalized_score IS NOT NULL
                 AND review.review_id = (SELECT newest.review_id FROM reviews AS newest
                                         WHERE newest.paper_id = score.paper_id
                                         ORDER BY newest.completed_at DESC, newest.review_id DESC LIMIT 1)
                 AND assessment.assessed_at = (SELECT MAX(latest.assessed_at) FROM review_topic_assessments AS latest
                                               WHERE latest.review_id = review.review_id
                                                 AND latest.topic_id = score.topic_id)
               ORDER BY score.topic_id, score.paper_id"""
        )
    ]


@dataclass(frozen=True)
class ReadingCall:
    """One model call of a reading, as the comparison of readings needs it."""

    prompt_version: str
    outcome: str
    note: str | None  # an accepted answer: what the host corrected; otherwise the error
    model_identity: str | None
    model_seconds: float  # the server's own timings if it reports them, else the call with its wait for a turn
    prompt_tokens: int
    answer_tokens: int


def load_reading_calls(connection: sqlite3.Connection, reading_id: str) -> list[ReadingCall]:
    """The section reader's and the reviewer's calls of one reading, in the order they were made, without those that
    never got an answer because the model was busy or down. `reading_id` is what the log holds as the job."""
    return [
        ReadingCall(
            prompt_version=row["prompt_version"],
            outcome=row["outcome"],
            note=row["error_message"],
            model_identity=row["model_identity"],
            model_seconds=row["model_seconds"],
            prompt_tokens=row["prompt_tokens"],
            answer_tokens=row["answer_tokens"],
        )
        for row in connection.execute(
            """SELECT prompt_version, outcome, error_message, model_identity,
                      COALESCE(prompt_seconds + generation_seconds, duration_seconds) AS model_seconds,
                      COALESCE(input_tokens, 0) + COALESCE(cache_read_tokens, 0)
                        + COALESCE(cache_write_tokens, 0) AS prompt_tokens,
                      COALESCE(output_tokens, 0) AS answer_tokens
               FROM model_calls WHERE job_id = ? AND role_name IN ('section_reader', 'reviewer')
                 AND outcome NOT IN ('lock_timeout', 'unavailable') ORDER BY started_at, call_id""",
            (reading_id,),
        )
    ]


def load_newest_full_text_review_ids(connection: sqlite3.Connection) -> list[str]:
    """The newest review of every paper whose newest review read the full text, latest first."""
    return [
        row["review_id"]
        for row in connection.execute(
            """SELECT review_id FROM reviews AS review
               WHERE coverage = 'full_text'
                 AND review_id = (SELECT newest.review_id FROM reviews AS newest WHERE newest.paper_id = review.paper_id
                                  ORDER BY newest.completed_at DESC, newest.review_id DESC LIMIT 1)
               ORDER BY completed_at DESC, review_id"""
        )
    ]
