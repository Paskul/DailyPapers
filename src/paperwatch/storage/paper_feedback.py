"""The user's verdicts on papers (`paper_feedback`; read-only on `papers`, `paper_editions`, `topics`).

A verdict is `relevant`, `not_relevant` or `seed`, for one topic or (topic NULL) for every topic. Rows are never
updated: a new verdict is a new row, and for each paper and topic the LATEST verdict given for that topic or for every
topic counts (ties in time: the later row). The verdicts feed the feedback similarity signal and the learned fusion;
`seed` also names the paper as an example paper of its topic, through the topic operations.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from enum import StrEnum

from paperwatch.storage.reading_queue import PREFERRED_EDITION_ORDER_SQL


class FeedbackVerdict(StrEnum):
    RELEVANT = "relevant"
    NOT_RELEVANT = "not_relevant"
    SEED = "seed"


@dataclass(frozen=True)
class StoredFeedback:
    """One verdict as given. Title and note are untrusted text for display only."""

    feedback_id: int
    paper_id: str
    topic_id: str | None
    topic_key: str | None
    verdict: FeedbackVerdict
    note: str | None
    given_by: str
    given_at: str
    paper_title: str


@dataclass(frozen=True)
class EffectiveFeedback:
    """The verdict that counts for one paper and topic, with the paper's preferred text (untrusted)."""

    paper_id: str
    topic_id: str
    verdict: FeedbackVerdict
    title: str
    abstract: str | None


def insert_feedback(
    connection: sqlite3.Connection,
    *,
    paper_id: str,
    topic_id: str | None,
    verdict: FeedbackVerdict,
    note: str | None,
    given_by: str,
    given_at: str,
) -> int:
    """Record one verdict; returns its id. Call inside a write transaction."""
    cursor = connection.execute(
        """INSERT INTO paper_feedback (paper_id, topic_id, verdict, note, given_by, given_at)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (paper_id, topic_id, verdict.value, note, given_by, given_at),
    )
    return int(cursor.lastrowid or 0)


def load_feedback_history(connection: sqlite3.Connection, limit: int = 200) -> list[StoredFeedback]:
    """The newest verdicts first, at most `limit`."""
    return [
        StoredFeedback(
            feedback_id=row["feedback_id"],
            paper_id=row["paper_id"],
            topic_id=row["topic_id"],
            topic_key=row["topic_key"],
            verdict=FeedbackVerdict(row["verdict"]),
            note=row["note"],
            given_by=row["given_by"],
            given_at=row["given_at"],
            paper_title=row["title"],
        )
        for row in connection.execute(
            """SELECT feedback.*, topic.topic_key, paper.title FROM paper_feedback AS feedback
               JOIN papers AS paper ON paper.paper_id = feedback.paper_id
               LEFT JOIN topics AS topic ON topic.topic_id = feedback.topic_id
               ORDER BY feedback.given_at DESC, feedback.feedback_id DESC LIMIT ?""",
            (limit,),
        )
    ]


def load_effective_feedback(connection: sqlite3.Connection, topic_ids: tuple[str, ...]) -> list[EffectiveFeedback]:
    """For each given topic, the verdict that counts per paper (the latest given for that topic or for every topic),
    with the paper's preferred edition text; ordered by topic id, then paper id. Withdrawn works are left out."""
    if not topic_ids:
        return []
    placeholders = ", ".join("?" * len(topic_ids))
    rows = connection.execute(
        f"""WITH wanted_topics(topic_id) AS (SELECT topic_id FROM topics WHERE topic_id IN ({placeholders})),
                applicable AS (
                    SELECT wanted.topic_id AS for_topic_id, feedback.paper_id, feedback.verdict,
                           ROW_NUMBER() OVER (PARTITION BY wanted.topic_id, feedback.paper_id
                                              ORDER BY feedback.given_at DESC, feedback.feedback_id DESC) AS recency
                    FROM paper_feedback AS feedback
                    JOIN wanted_topics AS wanted
                         ON feedback.topic_id = wanted.topic_id OR feedback.topic_id IS NULL),
                preferred_editions AS (
                    SELECT paper_id, title, abstract,
                           ROW_NUMBER() OVER (PARTITION BY paper_id ORDER BY {PREFERRED_EDITION_ORDER_SQL})
                               AS preference_rank
                    FROM paper_editions)
            SELECT applicable.for_topic_id, applicable.paper_id, applicable.verdict, edition.title, edition.abstract
            FROM applicable
            JOIN preferred_editions AS edition
                 ON edition.paper_id = applicable.paper_id AND edition.preference_rank = 1
            WHERE applicable.recency = 1
              AND applicable.paper_id NOT IN (SELECT paper_id FROM paper_withdrawals)
            ORDER BY applicable.for_topic_id, applicable.paper_id""",  # noqa: S608  # only ? placeholders and a module constant are interpolated
        topic_ids,
    ).fetchall()
    return [
        EffectiveFeedback(
            paper_id=row["paper_id"],
            topic_id=row["for_topic_id"],
            verdict=FeedbackVerdict(row["verdict"]),
            title=row["title"],
            abstract=row["abstract"],
        )
        for row in rows
    ]
