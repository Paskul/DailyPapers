"""The topic tables in SQLite: topics, their revisions, their public search phrases, and example papers.

Only paperwatch.topics changes topics; it validates first and calls the write functions here inside one write
transaction. Revisions are inserted, never updated. Everything else reads topics through
paperwatch.topics.active_topics, or reads keys for display with `load_topic_keys_by_id`.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass

from paperwatch.core.topic_records import PhraseStatus, TopicStatus


@dataclass(frozen=True)
class StoredTopic:
    topic_id: str
    topic_key: str
    status: TopicStatus
    priority: float
    expires_on: str | None
    current_revision: int
    replaces_topic_id: str | None
    created_at: str
    updated_at: str
    archived_at: str | None


@dataclass(frozen=True)
class StoredTopicRevision:
    topic_id: str
    revision: int
    question: str
    arxiv_categories: tuple[str, ...]
    zotero_collections: tuple[str, ...]
    csl_json_files: tuple[str, ...]
    relevance_sha256: str
    change_note: str
    created_at: str
    created_by: str


@dataclass(frozen=True)
class StoredTopicQuery:
    query_id: str
    topic_id: str
    phrase: str
    origin: str
    status: PhraseStatus
    suggestion_reason: str | None
    suggested_from_paper_id: str | None
    created_at: str
    decided_at: str | None
    decided_by: str | None


# --------------------------------------------------------------------------------------------------------------------
# Topics
# --------------------------------------------------------------------------------------------------------------------


def insert_topic(connection: sqlite3.Connection, topic: StoredTopic) -> None:
    """Call inside a write transaction, together with the topic's first revision."""
    connection.execute(
        """INSERT INTO topics (topic_id, topic_key, status, priority, expires_on, current_revision,
                               replaces_topic_id, created_at, updated_at, archived_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            topic.topic_id,
            topic.topic_key,
            topic.status.value,
            topic.priority,
            topic.expires_on,
            topic.current_revision,
            topic.replaces_topic_id,
            topic.created_at,
            topic.updated_at,
            topic.archived_at,
        ),
    )


def update_topic_state(connection: sqlite3.Connection, topic: StoredTopic) -> None:
    """Write the mutable state of an existing topic (status, priority, expiry, revision, times). The key, the
    predecessor, and the creation time never change. Call inside a write transaction."""
    updated = connection.execute(
        """UPDATE topics SET status = ?, priority = ?, expires_on = ?, current_revision = ?, updated_at = ?,
                             archived_at = ?
           WHERE topic_id = ?""",
        (
            topic.status.value,
            topic.priority,
            topic.expires_on,
            topic.current_revision,
            topic.updated_at,
            topic.archived_at,
            topic.topic_id,
        ),
    )
    if updated.rowcount != 1:
        raise LookupError(f"topic {topic.topic_id} does not exist")


def _topic_from_row(topic_row: sqlite3.Row) -> StoredTopic:
    return StoredTopic(
        topic_id=topic_row["topic_id"],
        topic_key=topic_row["topic_key"],
        status=TopicStatus(topic_row["status"]),
        priority=float(topic_row["priority"]),
        expires_on=topic_row["expires_on"],
        current_revision=int(topic_row["current_revision"]),
        replaces_topic_id=topic_row["replaces_topic_id"],
        created_at=topic_row["created_at"],
        updated_at=topic_row["updated_at"],
        archived_at=topic_row["archived_at"],
    )


def load_topic(connection: sqlite3.Connection, topic_id: str) -> StoredTopic | None:
    topic_row = connection.execute("SELECT * FROM topics WHERE topic_id = ?", (topic_id,)).fetchone()
    return None if topic_row is None else _topic_from_row(topic_row)


def load_unarchived_topic_by_key(connection: sqlite3.Connection, topic_key: str) -> StoredTopic | None:
    """The one active or paused topic with this key, if any."""
    topic_row = connection.execute(
        "SELECT * FROM topics WHERE topic_key = ? AND status != 'archived'", (topic_key,)
    ).fetchone()
    return None if topic_row is None else _topic_from_row(topic_row)


def load_topics_by_key(connection: sqlite3.Connection, topic_key: str) -> list[StoredTopic]:
    """Every topic that ever had this key, oldest first (archived ones included)."""
    return [
        _topic_from_row(topic_row)
        for topic_row in connection.execute(
            "SELECT * FROM topics WHERE topic_key = ? ORDER BY created_at, rowid", (topic_key,)
        )
    ]


def load_topics(connection: sqlite3.Connection, statuses: Iterable[TopicStatus] | None = None) -> list[StoredTopic]:
    """Topics in creation order, optionally only those with one of `statuses`."""
    topics = [
        _topic_from_row(topic_row)
        for topic_row in connection.execute("SELECT * FROM topics ORDER BY created_at, rowid")
    ]
    if statuses is None:
        return topics
    wanted_statuses = set(statuses)
    return [topic for topic in topics if topic.status in wanted_statuses]


def count_topics(connection: sqlite3.Connection) -> int:
    return int(connection.execute("SELECT COUNT(*) FROM topics").fetchone()[0])


def load_topic_keys_by_id(connection: sqlite3.Connection) -> dict[str, str]:
    """{internal topic id: the user's key} for every topic ever stored, for display."""
    return {
        topic_row["topic_id"]: topic_row["topic_key"]
        for topic_row in connection.execute("SELECT topic_id, topic_key FROM topics")
    }


# --------------------------------------------------------------------------------------------------------------------
# Revisions
# --------------------------------------------------------------------------------------------------------------------


def insert_topic_revision(connection: sqlite3.Connection, revision: StoredTopicRevision) -> None:
    """Call inside a write transaction. A revision is never updated afterwards."""
    connection.execute(
        """INSERT INTO topic_revisions (topic_id, revision, question, arxiv_categories_json, zotero_collections_json,
                                        csl_json_files_json, relevance_sha256, change_note, created_at, created_by)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            revision.topic_id,
            revision.revision,
            revision.question,
            json.dumps(list(revision.arxiv_categories)),
            json.dumps(list(revision.zotero_collections)),
            json.dumps(list(revision.csl_json_files)),
            revision.relevance_sha256,
            revision.change_note,
            revision.created_at,
            revision.created_by,
        ),
    )


def _revision_from_row(revision_row: sqlite3.Row) -> StoredTopicRevision:
    return StoredTopicRevision(
        topic_id=revision_row["topic_id"],
        revision=int(revision_row["revision"]),
        question=revision_row["question"],
        arxiv_categories=tuple(json.loads(revision_row["arxiv_categories_json"])),
        zotero_collections=tuple(json.loads(revision_row["zotero_collections_json"])),
        csl_json_files=tuple(json.loads(revision_row["csl_json_files_json"])),
        relevance_sha256=revision_row["relevance_sha256"],
        change_note=revision_row["change_note"],
        created_at=revision_row["created_at"],
        created_by=revision_row["created_by"],
    )


def load_topic_revision(connection: sqlite3.Connection, topic_id: str, revision: int) -> StoredTopicRevision:
    revision_row = connection.execute(
        "SELECT * FROM topic_revisions WHERE topic_id = ? AND revision = ?", (topic_id, revision)
    ).fetchone()
    if revision_row is None:
        raise LookupError(f"topic {topic_id} has no revision {revision}")
    return _revision_from_row(revision_row)


def load_topic_revisions(connection: sqlite3.Connection, topic_id: str) -> list[StoredTopicRevision]:
    """Every revision of one topic, oldest first."""
    return [
        _revision_from_row(revision_row)
        for revision_row in connection.execute(
            "SELECT * FROM topic_revisions WHERE topic_id = ? ORDER BY revision", (topic_id,)
        )
    ]


# --------------------------------------------------------------------------------------------------------------------
# Public search phrases
# --------------------------------------------------------------------------------------------------------------------


def insert_topic_query(connection: sqlite3.Connection, topic_query: StoredTopicQuery) -> None:
    """Call inside a write transaction."""
    connection.execute(
        """INSERT INTO topic_queries (query_id, topic_id, phrase, origin, status, suggestion_reason,
                                      suggested_from_paper_id, created_at, decided_at, decided_by)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            topic_query.query_id,
            topic_query.topic_id,
            topic_query.phrase,
            topic_query.origin,
            topic_query.status.value,
            topic_query.suggestion_reason,
            topic_query.suggested_from_paper_id,
            topic_query.created_at,
            topic_query.decided_at,
            topic_query.decided_by,
        ),
    )


def update_topic_query_status(
    connection: sqlite3.Connection, query_id: str, status: PhraseStatus, *, decided_at: str, decided_by: str
) -> None:
    """Call inside a write transaction, after the caller checked that the transition is allowed."""
    connection.execute(
        "UPDATE topic_queries SET status = ?, decided_at = ?, decided_by = ? WHERE query_id = ?",
        (status.value, decided_at, decided_by, query_id),
    )


def _topic_query_from_row(query_row: sqlite3.Row) -> StoredTopicQuery:
    return StoredTopicQuery(
        query_id=query_row["query_id"],
        topic_id=query_row["topic_id"],
        phrase=query_row["phrase"],
        origin=query_row["origin"],
        status=PhraseStatus(query_row["status"]),
        suggestion_reason=query_row["suggestion_reason"],
        suggested_from_paper_id=query_row["suggested_from_paper_id"],
        created_at=query_row["created_at"],
        decided_at=query_row["decided_at"],
        decided_by=query_row["decided_by"],
    )


def load_topic_queries(
    connection: sqlite3.Connection, topic_id: str, statuses: Iterable[PhraseStatus] | None = None
) -> list[StoredTopicQuery]:
    """The phrases of one topic in the order they were added, optionally only those with one of `statuses`."""
    topic_queries = [
        _topic_query_from_row(query_row)
        for query_row in connection.execute(
            "SELECT * FROM topic_queries WHERE topic_id = ? ORDER BY created_at, rowid", (topic_id,)
        )
    ]
    if statuses is None:
        return topic_queries
    wanted_statuses = set(statuses)
    return [topic_query for topic_query in topic_queries if topic_query.status in wanted_statuses]


def find_topic_query_by_phrase(connection: sqlite3.Connection, topic_id: str, phrase: str) -> StoredTopicQuery | None:
    """The phrase row of this topic whose text equals `phrase` ignoring case, if any."""
    query_row = connection.execute(
        "SELECT * FROM topic_queries WHERE topic_id = ? AND lower(phrase) = lower(?) ORDER BY rowid LIMIT 1",
        (topic_id, phrase),
    ).fetchone()
    return None if query_row is None else _topic_query_from_row(query_row)


# --------------------------------------------------------------------------------------------------------------------
# Example papers (private: a topic's own seeds, named by identifier)
# --------------------------------------------------------------------------------------------------------------------


def insert_topic_example_paper(
    connection: sqlite3.Connection, topic_id: str, identifier: str, *, added_at: str, added_by: str
) -> bool:
    """Name an example paper of a topic. Returns False if it already was. Call inside a write transaction."""
    inserted = connection.execute(
        """INSERT INTO topic_seed_papers (topic_id, identifier, added_at, added_by) VALUES (?, ?, ?, ?)
           ON CONFLICT (topic_id, identifier) DO NOTHING""",
        (topic_id, identifier, added_at, added_by),
    )
    return inserted.rowcount == 1


def delete_topic_example_paper(connection: sqlite3.Connection, topic_id: str, identifier: str) -> bool:
    """Remove an example paper. Returns False if it was not named. Call inside a write transaction."""
    deleted = connection.execute(
        "DELETE FROM topic_seed_papers WHERE topic_id = ? AND identifier = ?", (topic_id, identifier)
    )
    return deleted.rowcount == 1


def load_topic_example_paper_identifiers(connection: sqlite3.Connection, topic_id: str) -> tuple[str, ...]:
    return tuple(
        example_row["identifier"]
        for example_row in connection.execute(
            "SELECT identifier FROM topic_seed_papers WHERE topic_id = ? ORDER BY identifier", (topic_id,)
        )
    )


# --------------------------------------------------------------------------------------------------------------------
# Counts for people
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TopicResultCounts:
    """What is stored for one topic: screened candidates, assessed readings, and papers promoted for it."""

    scored_candidates: int = 0
    assessed_reviews: int = 0
    promoted_papers: int = 0


def count_topic_results(connection: sqlite3.Connection) -> dict[str, TopicResultCounts]:
    """{topic id: counts} for every topic that has any stored result."""
    counts: dict[str, dict[str, int]] = {}
    for column_name, count_sql in (
        ("scored_candidates", "SELECT topic_id, COUNT(*) FROM candidate_topic_scores GROUP BY topic_id"),
        (
            "assessed_reviews",
            "SELECT topic_id, COUNT(DISTINCT review_id) FROM review_topic_assessments GROUP BY topic_id",
        ),
        (
            "promoted_papers",
            "SELECT topic_id, COUNT(*) FROM paper_promotions WHERE topic_id IS NOT NULL GROUP BY topic_id",
        ),
    ):
        for topic_id, result_count in connection.execute(count_sql):
            counts.setdefault(topic_id, {})[column_name] = int(result_count)
    return {topic_id: TopicResultCounts(**topic_counts) for topic_id, topic_counts in counts.items()}
