"""Screening's stored scores and the queries that pick its candidates and count its promotions
(tables `candidate_topic_scores`, `paper_promotions`; read-only on `papers`, `paper_editions`, `jobs`).

A candidate is a paper that was not promoted, has no job, and is not withdrawn. Its score for a topic is stored with
the hash of its inputs, so a run recomputes only what changed. The scoring itself is
`paperwatch.pipeline.screening.candidate_screening`; the promotion rules are in `review_promotion`.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from paperwatch.storage.reading_queue import PREFERRED_EDITION_ORDER_SQL


@dataclass(frozen=True)
class CandidateEditionRecord:
    """A candidate paper with the edition a reading would use. Title and abstract are untrusted text."""

    paper_id: str
    first_published_date: str | None
    edition_id: str
    title: str
    abstract: str | None


@dataclass(frozen=True)
class StoredTopicScore:
    """The inputs hash and raw signals stored for one (paper, topic) pair."""

    paper_id: str
    topic_id: str
    screening_input_sha256: str
    question_similarity: float | None
    seed_similarity: float | None
    phrase_match_fraction: float | None
    feedback_similarity: float | None = None


@dataclass(frozen=True)
class NewTopicScore:
    """One `candidate_topic_scores` row to store."""

    paper_id: str
    topic_id: str
    edition_id: str
    unnormalized_score: float
    question_similarity: float | None
    seed_similarity: float | None
    phrase_match_fraction: float | None
    feedback_similarity: float | None
    closest_seed_ids_json: str
    matched_phrases_json: str
    title_only: bool
    screening_input_sha256: str
    topic_relevance_sha256: str
    scored_at: str


@dataclass(frozen=True)
class PromotionCountsSince:
    """Screening promotions since a moment: ordinary ones and the extra near-cutoff ones."""

    regular_count: int
    near_cutoff_count: int


def load_candidate_editions(connection: sqlite3.Connection) -> list[CandidateEditionRecord]:
    """Every unpromoted, job-less, not withdrawn paper with its preferred edition, in paper id order."""
    return [
        CandidateEditionRecord(
            paper_id=row["paper_id"],
            first_published_date=row["first_published_date"],
            edition_id=row["edition_id"],
            title=row["title"],
            abstract=row["abstract"],
        )
        for row in connection.execute(
            f"""WITH preferred_editions AS (
                    SELECT edition_id, paper_id, title, abstract,
                           ROW_NUMBER() OVER (PARTITION BY paper_id ORDER BY {PREFERRED_EDITION_ORDER_SQL})
                               AS preference_rank
                    FROM paper_editions)
                SELECT paper.paper_id, paper.first_published_date, edition.edition_id, edition.title, edition.abstract
                FROM papers AS paper
                JOIN preferred_editions AS edition ON edition.paper_id = paper.paper_id AND edition.preference_rank = 1
                WHERE paper.paper_id NOT IN (SELECT paper_id FROM paper_promotions)
                  AND paper.paper_id NOT IN (SELECT paper_id FROM jobs WHERE paper_id IS NOT NULL)
                  AND paper.paper_id NOT IN (SELECT paper_id FROM paper_withdrawals)
                ORDER BY paper.paper_id"""  # noqa: S608  # interpolates module constants only; values are bound
        ).fetchall()
    ]


def load_reviewed_paper_editions(connection: sqlite3.Connection) -> list[CandidateEditionRecord]:
    """Every not withdrawn paper that was read, with the edition its newest review read, in paper id order. Screening
    scores these too (never to promote them again), so a new or changed topic knows which earlier readings fit it."""
    return [
        CandidateEditionRecord(
            paper_id=row["paper_id"],
            first_published_date=row["first_published_date"],
            edition_id=row["edition_id"],
            title=row["title"],
            abstract=row["abstract"],
        )
        for row in connection.execute(
            """SELECT paper.paper_id, paper.first_published_date, edition.edition_id, edition.title, edition.abstract
               FROM papers AS paper
               JOIN reviews AS review ON review.paper_id = paper.paper_id
                    AND review.review_id = (SELECT newest.review_id FROM reviews AS newest
                                            WHERE newest.paper_id = paper.paper_id
                                            ORDER BY newest.completed_at DESC, newest.review_id DESC LIMIT 1)
               JOIN paper_editions AS edition ON edition.edition_id = review.edition_id
               WHERE paper.paper_id NOT IN (SELECT paper_id FROM paper_withdrawals)
               ORDER BY paper.paper_id"""
        ).fetchall()
    ]


def load_stored_topic_scores(connection: sqlite3.Connection) -> list[StoredTopicScore]:
    """The stored signals of every (paper, topic) pair."""
    return [
        StoredTopicScore(
            paper_id=row["paper_id"],
            topic_id=row["topic_id"],
            screening_input_sha256=row["screening_input_sha256"],
            question_similarity=row["question_similarity"],
            seed_similarity=row["seed_similarity"],
            phrase_match_fraction=row["phrase_match_fraction"],
            feedback_similarity=row["feedback_similarity"],
        )
        for row in connection.execute(
            """SELECT paper_id, topic_id, screening_input_sha256, question_similarity, seed_similarity,
                  phrase_match_fraction, feedback_similarity FROM candidate_topic_scores
               ORDER BY paper_id, topic_id"""
        )
    ]


def replace_topic_scores(connection: sqlite3.Connection, scores: list[NewTopicScore]) -> None:
    """Store the scores, replacing any earlier score of the same pair (and with it the pool-dependent values of the
    last ranking, which no longer apply). Call inside a write transaction."""
    connection.executemany(
        """INSERT OR REPLACE INTO candidate_topic_scores (paper_id, topic_id, edition_id, unnormalized_score,
               question_similarity, seed_similarity, phrase_match_fraction, feedback_similarity, closest_seed_ids_json,
               matched_phrases_json, title_only, screening_input_sha256, topic_relevance_sha256, scored_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        [
            (
                score.paper_id,
                score.topic_id,
                score.edition_id,
                score.unnormalized_score,
                score.question_similarity,
                score.seed_similarity,
                score.phrase_match_fraction,
                score.feedback_similarity,
                score.closest_seed_ids_json,
                score.matched_phrases_json,
                int(score.title_only),
                score.screening_input_sha256,
                score.topic_relevance_sha256,
                score.scored_at,
            )
            for score in scores
        ],
    )


def load_promoted_or_queued_paper_ids(connection: sqlite3.Connection) -> set[str]:
    """Papers that have a promotion or any job."""
    return {
        row["paper_id"]
        for row in connection.execute(
            "SELECT paper_id FROM paper_promotions UNION SELECT paper_id FROM jobs WHERE paper_id IS NOT NULL"
        )
    }


def count_promotions_since(
    connection: sqlite3.Connection, since: str, promotion_reasons: tuple[str, ...]
) -> PromotionCountsSince:
    """Promotions with one of the reasons made at or after `since` (a stored UTC timestamp)."""
    placeholders = ", ".join("?" * len(promotion_reasons))
    row = connection.execute(
        f"""SELECT COALESCE(SUM(promotion_reason != 'near_cutoff'), 0) AS regular_count,
                   COALESCE(SUM(promotion_reason = 'near_cutoff'), 0) AS near_cutoff_count
            FROM paper_promotions WHERE promoted_at >= ? AND promotion_reason IN ({placeholders})""",  # noqa: S608  # only ? placeholders are interpolated
        (since, *promotion_reasons),
    ).fetchone()
    return PromotionCountsSince(regular_count=row["regular_count"], near_cutoff_count=row["near_cutoff_count"])


def count_topic_share_promotions_by_topic_since(connection: sqlite3.Connection, since: str) -> dict[str, int]:
    """Promotions made from a topic's share at or after `since` (by topic share or as one of its new releases), per
    selecting topic."""
    return {
        row["topic_id"]: row["share_count"]
        for row in connection.execute(
            """SELECT topic_id, COUNT(*) AS share_count FROM paper_promotions
               WHERE promoted_at >= ? AND promotion_reason IN ('topic_share', 'new_release') GROUP BY topic_id""",
            (since,),
        )
    }


def count_new_release_promotions_by_topic_since(connection: sqlite3.Connection, since: str) -> dict[str, int]:
    """Promotions made as a topic's new release at or after `since`, per selecting topic."""
    return {
        row["topic_id"]: row["new_release_count"]
        for row in connection.execute(
            """SELECT topic_id, COUNT(*) AS new_release_count FROM paper_promotions
               WHERE promoted_at >= ? AND promotion_reason = 'new_release' GROUP BY topic_id""",
            (since,),
        )
    }


def mark_waiting_papers_screened_out(connection: sqlite3.Connection, paper_ids: list[str], updated_at: str) -> int:
    """Set each paper `screened_out` that is `waiting_input`; the number that changed. Call inside a write
    transaction."""
    if not paper_ids:
        return 0
    cursor = connection.executemany(
        "UPDATE papers SET status = 'screened_out', updated_at = ? WHERE paper_id = ? AND status = 'waiting_input'",
        [(updated_at, paper_id) for paper_id in paper_ids],
    )
    return max(0, cursor.rowcount)
