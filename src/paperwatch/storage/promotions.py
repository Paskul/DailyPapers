"""Promotion records and the readings they queue (`paper_promotions`).

A promotion records why a paper was chosen for a reading: by screening (paperwatch.pipeline.screening), by the
research role from a reviewed paper's references, or directly by an operator tool. Queueing a promoted paper's
reading marks the paper `queued`. Active seeds and withdrawn works are never promoted.

A promotion names the topic that selected the paper and its best topic. While every topic a paper was promoted for
is paused or archived, its queued readings are held (storage.jobs.READING_HELD_FOR_INACTIVE_TOPICS_SQL) and a new
edition queues no new reading; a promotion without a topic (a direct one) is not affected.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime

from paperwatch.core.clock import format_utc_timestamp, utc_now
from paperwatch.storage.catalog import is_paper_withdrawn, load_paper, set_paper_status
from paperwatch.storage.database import write_transaction
from paperwatch.storage.dispatch_order import (
    JobDispatchOrder,
    dispatch_order_for_important_reference,
    dispatch_order_for_promoted_paper,
)
from paperwatch.storage.reading_queue import (
    ReadingEnqueueOutcome,
    enqueue_reading_if_needed,
    operator_reread_is_queued,
)

PROMOTION_REASON_DIRECT = "direct"  # an operator tool or a test queued the paper without screening
# The research role chose the paper from a reviewed paper's references. Not counted against the daily
# promotion limit (it has its own: references.daily_reference_readings); its readings stay in class 3.
PROMOTION_REASON_REFERENCE = "reference"


@dataclass(frozen=True)
class PromotionScoreRecord:
    """The scores a promotion row keeps: normalized (what decided), raw (for calibration), and the pool size."""

    screening_score: float | None = None
    unnormalized_score: float | None = None
    normalization_pool_size: int | None = None


DIRECT_PROMOTION_SCORES = PromotionScoreRecord()


def queue_new_reading_for_promoted_paper_in_transaction(
    connection: sqlite3.Connection, paper_id: str, *, active_seed_paper_ids: frozenset[str], max_attempts: int
) -> bool:
    """During ingestion: if the paper was promoted before, a topic it was promoted for is still active (or it was
    promoted without a topic), and its preferred text is new, queue the new reading in the paper's current class.
    New papers return False here and wait for screening. So does a paper whose reread is queued: that job reads the new
    text, and a second reading of it would be wasted. Returns True if a job was added."""
    promotion_row = connection.execute(
        "SELECT promotion_reason, screening_score FROM paper_promotions WHERE paper_id = ?", (paper_id,)
    ).fetchone()
    if promotion_row is None or paper_id in active_seed_paper_ids or is_paper_withdrawn(connection, paper_id):
        return False
    if not promotion_has_an_active_topic_or_none(connection, paper_id) or operator_reread_is_queued(
        connection, paper_id
    ):
        return False
    if promotion_row["promotion_reason"] == PROMOTION_REASON_REFERENCE:
        dispatch_order = dispatch_order_of_reference_reading(connection, paper_id, promotion_row["screening_score"])
    else:
        paper_row = load_paper(connection, paper_id)
        dispatch_order = dispatch_order_for_promoted_paper(
            paper_row.first_published_date, promotion_row["screening_score"] or 0.0, utc_now()
        )
    return queue_reading_and_mark_paper(connection, paper_id, dispatch_order, max_attempts)


def promotion_has_an_active_topic_or_none(connection: sqlite3.Connection, paper_id: str) -> bool:
    """True if the paper's promotion names no topic, or names at least one topic that is active."""
    promotion_row = connection.execute(
        """SELECT COALESCE(topic_id, best_topic_id) IS NULL AS names_no_topic,
                  EXISTS (SELECT 1 FROM topics WHERE status = 'active'
                          AND topics.topic_id IN (promotion.topic_id, promotion.best_topic_id)) AS has_active_topic
           FROM paper_promotions AS promotion WHERE paper_id = ?""",
        (paper_id,),
    ).fetchone()
    return promotion_row is None or bool(promotion_row["names_no_topic"] or promotion_row["has_active_topic"])


def dispatch_order_of_reference_reading(
    connection: sqlite3.Connection, paper_id: str, topic_score: float | None
) -> JobDispatchOrder:
    """Class 3, by the highest importance any admitting parent gave the paper, then its topic score."""
    importance_row = connection.execute(
        """SELECT MAX(importance) AS importance FROM reference_selections
           WHERE cited_paper_id = ? AND admission_status = 'admitted'""",
        (paper_id,),
    ).fetchone()
    return dispatch_order_for_important_reference(float(importance_row["importance"] or 1), topic_score or 0.0)


def record_reference_promotion_and_queue_reading(
    connection: sqlite3.Connection,
    paper_id: str,
    *,
    best_topic_id: str | None,
    topic_score: float | None,
    dispatch_order: JobDispatchOrder,
    max_attempts: int,
    hold_until: datetime | None,
    moment: datetime,
) -> bool:
    """Record a 'reference' promotion and queue the reading in class 3, held until `collect` has tried to
    fetch the full text. Call inside a write transaction. Returns True if queued."""
    record_promotion(
        connection,
        paper_id,
        PROMOTION_REASON_REFERENCE,
        best_topic_id,
        best_topic_id,
        PromotionScoreRecord(screening_score=topic_score, unnormalized_score=topic_score),
        dispatch_order,
        moment,
    )
    return queue_reading_and_mark_paper(connection, paper_id, dispatch_order, max_attempts, hold_until=hold_until)


def promote_paper_directly_and_queue_review(
    connection: sqlite3.Connection,
    paper_id: str,
    *,
    max_attempts: int,
    active_seed_paper_ids: frozenset[str] = frozenset(),
) -> bool:
    """Queue a reading of one paper WITHOUT screening (operator tools and tests), in its own transaction. It is
    recorded as a 'direct' promotion, which does not count against the daily limit. Active seeds and withdrawn works
    are still refused. Returns True if a job was added."""
    with write_transaction(connection):
        if paper_id in active_seed_paper_ids or is_paper_withdrawn(connection, paper_id):
            return False
        paper_row = load_paper(connection, paper_id)
        moment = utc_now()
        dispatch_order = dispatch_order_for_promoted_paper(paper_row.first_published_date, 0.0, moment)
        record_promotion(
            connection, paper_id, PROMOTION_REASON_DIRECT, None, None, DIRECT_PROMOTION_SCORES, dispatch_order, moment
        )
        return queue_reading_and_mark_paper(connection, paper_id, dispatch_order, max_attempts)


def record_promotion(
    connection: sqlite3.Connection,
    paper_id: str,
    promotion_reason: str,
    selecting_topic_id: str | None,
    best_topic_id: str | None,
    score_record: PromotionScoreRecord,
    dispatch_order: JobDispatchOrder,
    moment: datetime,
    *,
    fusion: str | None = None,
    explanation_json: str = "{}",
) -> None:
    """`fusion` and `explanation_json` (why this paper, enough to print it without recomputing) are screening's."""
    connection.execute(
        """INSERT OR IGNORE INTO paper_promotions (paper_id, promotion_reason, topic_id, best_topic_id,
               screening_score, unnormalized_score, normalization_pool_size, priority_class, promoted_at, fusion,
               explanation_json)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            paper_id,
            promotion_reason,
            selecting_topic_id,
            best_topic_id,
            score_record.screening_score,
            score_record.unnormalized_score,
            score_record.normalization_pool_size,
            int(dispatch_order.priority_class),
            format_utc_timestamp(moment),
            fusion,
            explanation_json,
        ),
    )


def queue_reading_and_mark_paper(
    connection: sqlite3.Connection,
    paper_id: str,
    dispatch_order: JobDispatchOrder,
    max_attempts: int,
    hold_until: datetime | None = None,
) -> bool:
    enqueue_outcome, _reading_input = enqueue_reading_if_needed(
        connection, paper_id, dispatch_order=dispatch_order, max_attempts=max_attempts, hold_until=hold_until
    )
    if enqueue_outcome == ReadingEnqueueOutcome.QUEUED:
        set_paper_status(connection, paper_id, "queued")
        return True
    return False
