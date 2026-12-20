"""The one way the rest of paperwatch reads topics: frozen `ActiveTopic` records from the topic store.

Every command of the daily pipeline calls `load_active_topics` when it starts a run or a job, so topics that were
added, changed, paused, or archived since the last run take effect at once, and a paused or archived topic never
causes a provider request or a model call. Nothing here reads topics.toml.
"""

from __future__ import annotations

import sqlite3

from paperwatch.core.topic_records import ActiveTopic, ApprovedPhrase, PhraseStatus, TopicStatus
from paperwatch.storage.topic_store import (
    StoredTopic,
    load_topic_example_paper_identifiers,
    load_topic_queries,
    load_topic_revision,
    load_topics,
)
from paperwatch.topics.topic_relevance import compute_topic_relevance_sha256


def load_active_topics(connection: sqlite3.Connection) -> tuple[ActiveTopic, ...]:
    """Every active topic at its current revision, in creation order. Read-only."""
    return tuple(build_topic_record(connection, topic) for topic in load_topics(connection, (TopicStatus.ACTIVE,)))


def build_topic_record(connection: sqlite3.Connection, topic: StoredTopic) -> ActiveTopic:
    """The record of one topic at its current revision, with its approved phrases only (any status; `show` and
    `export` use it for paused topics too)."""
    revision = load_topic_revision(connection, topic.topic_id, topic.current_revision)
    approved_phrases = tuple(
        ApprovedPhrase(phrase_id=topic_query.query_id, phrase=topic_query.phrase)
        for topic_query in load_topic_queries(connection, topic.topic_id, (PhraseStatus.APPROVED,))
    )
    example_paper_identifiers = load_topic_example_paper_identifiers(connection, topic.topic_id)
    return ActiveTopic(
        topic_id=topic.topic_id,
        topic_key=topic.topic_key,
        revision=topic.current_revision,
        question=revision.question,
        approved_phrases=approved_phrases,
        arxiv_categories=revision.arxiv_categories,
        zotero_collections=revision.zotero_collections,
        csl_json_files=revision.csl_json_files,
        example_paper_identifiers=example_paper_identifiers,
        priority=topic.priority,
        relevance_sha256=compute_topic_relevance_sha256(
            revision.relevance_sha256,
            has_written_question=bool(revision.question.strip()),
            approved_phrases=tuple(approved_phrase.phrase for approved_phrase in approved_phrases),
            example_paper_identifiers=example_paper_identifiers,
        ),
    )
