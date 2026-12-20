"""Read models for the dashboard's topics: what each topic has produced (its funnel) and its phrases by status.

The topics themselves, their revisions, phrases, example papers, coverage and fusion fits are read with the stores
that own them (`topic_store`, `discovery_coverage`, `ranking_store`); this module adds only the per-topic counts.
Each count is one grouped scan of an index that starts with `topic_id`, or of a small table.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from paperwatch.storage.dashboard_triage_queries import count_notes_by_topic, count_shortlists_by_topic


@dataclass(frozen=True)
class TopicFunnel:
    """Everything a topic has produced so far."""

    scored_candidates: int = 0
    ranked_candidates: int = 0  # in the topic's current ranked pool
    promoted_papers: int = 0  # promoted with this topic as the selecting topic
    assessed_reviews: int = 0
    reported_papers: int = 0  # report items whose best topic is this one
    relevant_verdicts: int = 0
    not_relevant_verdicts: int = 0
    seed_verdicts: int = 0
    noted_papers: int = 0  # noted, not read (relevant by title, nothing to read), by this topic's selection
    shortlisted: int | None = None  # on the abstract-triage short list now; None: the topic has no short list
    triaged: int | None = None  # of them, rated by the model (current ratings); None as above


@dataclass(frozen=True)
class PhraseStatusCounts:
    proposed: int = 0
    approved: int = 0
    rejected: int = 0
    retired: int = 0


FUNNEL_COUNT_QUERIES: tuple[tuple[str, str], ...] = (
    ("scored_candidates", "SELECT topic_id, COUNT(*) FROM candidate_topic_scores GROUP BY topic_id"),
    (
        "ranked_candidates",
        "SELECT topic_id, COUNT(*) FROM candidate_topic_scores WHERE fused_score IS NOT NULL GROUP BY topic_id",
    ),
    (
        "promoted_papers",
        "SELECT topic_id, COUNT(*) FROM paper_promotions WHERE topic_id IS NOT NULL GROUP BY topic_id",
    ),
    ("assessed_reviews", "SELECT topic_id, COUNT(DISTINCT review_id) FROM review_topic_assessments GROUP BY topic_id"),
    (
        "reported_papers",
        (
            "SELECT best_topic_id, COUNT(DISTINCT paper_id) FROM report_items WHERE best_topic_id IS NOT NULL "
            "GROUP BY best_topic_id"
        ),
    ),
)


def count_topic_funnels(connection: sqlite3.Connection) -> dict[str, TopicFunnel]:
    """{topic id: funnel} for every topic with any result. Feedback counts use the latest verdict per paper."""
    counts: dict[str, dict[str, int]] = {}
    for field_name, count_sql in FUNNEL_COUNT_QUERIES:
        for topic_id, result_count in connection.execute(count_sql):
            counts.setdefault(topic_id, {})[field_name] = int(result_count)
    for topic_id, verdict, verdict_count in connection.execute(
        """SELECT feedback.topic_id, feedback.verdict, COUNT(*) FROM paper_feedback AS feedback
           WHERE feedback.topic_id IS NOT NULL AND feedback.feedback_id = (
               SELECT MAX(latest.feedback_id) FROM paper_feedback AS latest
               WHERE latest.paper_id = feedback.paper_id AND latest.topic_id = feedback.topic_id)
           GROUP BY feedback.topic_id, feedback.verdict"""
    ):
        counts.setdefault(topic_id, {})[f"{verdict}_verdicts"] = int(verdict_count)
    for topic_id, noted_count in count_notes_by_topic(connection).items():
        counts.setdefault(topic_id, {})["noted_papers"] = noted_count
    for topic_id, (listed_count, rated_count) in count_shortlists_by_topic(connection).items():
        counts.setdefault(topic_id, {}).update(shortlisted=listed_count, triaged=rated_count)
    return {topic_id: TopicFunnel(**topic_counts) for topic_id, topic_counts in counts.items()}


def count_phrases_by_status(connection: sqlite3.Connection) -> dict[str, PhraseStatusCounts]:
    """{topic id: phrase counts per status}."""
    counts: dict[str, dict[str, int]] = {}
    for topic_id, status, phrase_count in connection.execute(
        "SELECT topic_id, status, COUNT(*) FROM topic_queries GROUP BY topic_id, status"
    ):
        counts.setdefault(topic_id, {})[status] = int(phrase_count)
    return {topic_id: PhraseStatusCounts(**status_counts) for topic_id, status_counts in counts.items()}


def load_all_topic_questions(connection: sqlite3.Connection) -> list[str]:
    """Every question any revision of any topic ever had (private text the dashboard must keep from viewers)."""
    return [
        str(row[0]) for row in connection.execute("SELECT DISTINCT question FROM topic_revisions WHERE question != ''")
    ]
