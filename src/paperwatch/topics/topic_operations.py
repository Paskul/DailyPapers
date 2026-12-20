"""Every change to a topic: add, edit, pause, resume, archive, replace, priority, expiry, phrases, and example papers.

Each operation validates its input, then reads and writes inside ONE write transaction, so a refused change writes
nothing and two processes never interleave half-changes. Every change of a topic's definition or state adds a
revision (revisions are never updated), so the history says what changed, when, by whom, and why. Phrase decisions
are recorded on the phrase row itself.

A topic is never deleted. Archiving keeps it and everything that refers to it as history; its key becomes free for a
new topic. `replace` archives a topic and creates a successor that points back at it: the successor starts with no
scores, assessments, or feedback, because those were made against a different interest.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import date

from paperwatch.core.clock import utc_now, utc_now_timestamp
from paperwatch.core.errors import TopicChangeRejected
from paperwatch.core.identifiers import new_internal_id
from paperwatch.core.plurals import count_noun
from paperwatch.core.topic_records import (
    TOPIC_ID_PREFIX,
    TOPIC_QUERY_ID_PREFIX,
    PhraseOrigin,
    PhraseStatus,
    TopicStatus,
)
from paperwatch.storage.database import write_transaction
from paperwatch.storage.reading_queue import end_queued_readings_of_archived_topics
from paperwatch.storage.topic_store import (
    StoredTopic,
    StoredTopicQuery,
    StoredTopicRevision,
    delete_topic_example_paper,
    find_topic_query_by_phrase,
    insert_topic,
    insert_topic_example_paper,
    insert_topic_query,
    insert_topic_revision,
    load_topic_revision,
    load_topics,
    load_unarchived_topic_by_key,
    update_topic_query_status,
    update_topic_state,
)
from paperwatch.topics.question_drift import reads_like_a_different_interest
from paperwatch.topics.topic_relevance import compute_revision_relevance_sha256
from paperwatch.topics.topic_validation import (
    normalize_example_paper_identifier,
    normalize_public_phrase,
    validate_arxiv_categories,
    validate_change_note,
    validate_expiry_date,
    validate_priority,
    validate_question,
    validate_seed_file_paths,
    validate_topic_key,
    validate_zotero_collections,
)

CREATED_BY_COMMAND_LINE = "cli"
CREATED_BY_TOPICS_FILE = "file"
CREATED_BY_PIPELINE = "pipeline"  # automatic changes, e.g. the pause after an expiry date

# Which phrase states each decision may start from.
PHRASE_TRANSITIONS: dict[PhraseStatus, frozenset[PhraseStatus]] = {
    PhraseStatus.APPROVED: frozenset({PhraseStatus.PROPOSED, PhraseStatus.REJECTED, PhraseStatus.RETIRED}),
    PhraseStatus.REJECTED: frozenset({PhraseStatus.PROPOSED}),
    PhraseStatus.RETIRED: frozenset({PhraseStatus.APPROVED}),
}


@dataclass(frozen=True)
class TopicContent:
    """What a revision defines: the private question and the topic's search and seed inputs (not its phrases)."""

    question: str = ""
    arxiv_categories: tuple[str, ...] = ()
    zotero_collections: tuple[str, ...] = ()
    csl_json_files: tuple[str, ...] = ()

    def validated(self, topic_key: str) -> TopicContent:
        return TopicContent(
            question=validate_question(topic_key, self.question),
            arxiv_categories=validate_arxiv_categories(topic_key, tuple(self.arxiv_categories)),
            zotero_collections=validate_zotero_collections(topic_key, tuple(self.zotero_collections)),
            csl_json_files=validate_seed_file_paths(topic_key, tuple(self.csl_json_files)),
        )

    @property
    def relevance_sha256(self) -> str:
        return compute_revision_relevance_sha256(self.question, self.zotero_collections, self.csl_json_files)

    @classmethod
    def of_revision(cls, revision: StoredTopicRevision) -> TopicContent:
        return cls(revision.question, revision.arxiv_categories, revision.zotero_collections, revision.csl_json_files)


@dataclass(frozen=True)
class TopicChange:
    """What one operation did, for the operator. `relevance_changed` means the topic's scores and assessments will be
    renewed by the next screening run and re-assessment."""

    topic_key: str
    topic_id: str
    summary: str
    changed: bool = True
    relevance_changed: bool = False
    warnings: tuple[str, ...] = ()


# --------------------------------------------------------------------------------------------------------------------
# Topics
# --------------------------------------------------------------------------------------------------------------------


@contextmanager
def _writing(connection: sqlite3.Connection) -> Iterator[None]:
    """A write transaction, or none when the caller already holds one: `topic apply` runs every change of a file
    in ONE transaction (all or nothing), and each operation alone is one transaction of its own."""
    if connection.in_transaction:
        yield
        return
    with write_transaction(connection):
        yield


def add_topic(
    connection: sqlite3.Connection,
    topic_key: str,
    content: TopicContent,
    *,
    created_by: str,
    public_queries: tuple[str, ...] = (),
    priority: float = 1.0,
    expires_on: str | None = None,
    change_note: str = "",
) -> TopicChange:
    """Create an active topic with its first revision and its phrases (approved, as typed by the operator)."""
    topic_key = validate_topic_key(topic_key)
    content = content.validated(topic_key)
    phrases = _normalized_phrases(topic_key, public_queries)
    priority = validate_priority(topic_key, priority)
    expires_on = None if expires_on is None else validate_expiry_date(topic_key, expires_on)
    change_note = validate_change_note(change_note) or "added"
    with _writing(connection):
        _refuse_taken_key(connection, topic_key)
        topic_id = _create_topic(
            connection,
            topic_key,
            content,
            phrases,
            priority=priority,
            expires_on=expires_on,
            replaces_topic_id=None,
            change_note=change_note,
            created_by=created_by,
        )
    return TopicChange(
        topic_key, topic_id, f"added topic {topic_key} ({_describe_inputs(content, phrases)})", relevance_changed=True
    )


def edit_topic(
    connection: sqlite3.Connection,
    topic_key: str,
    *,
    created_by: str,
    question: str | None = None,
    arxiv_categories: tuple[str, ...] | None = None,
    zotero_collections: tuple[str, ...] | None = None,
    csl_json_files: tuple[str, ...] | None = None,
    change_note: str = "",
) -> TopicChange:
    """Add a revision with the given fields changed (None keeps a field). An edit that changes nothing writes
    nothing. When the new question reads like a different interest, the change carries a warning that names
    `topic replace`; the edit is still made."""
    change_note = validate_change_note(change_note)
    with _writing(connection):
        topic = _require_unarchived_topic(connection, topic_key)
        current_revision = load_topic_revision(connection, topic.topic_id, topic.current_revision)
        current_content = TopicContent.of_revision(current_revision)
        new_content = TopicContent(
            question=current_content.question if question is None else question,
            arxiv_categories=current_content.arxiv_categories if arxiv_categories is None else arxiv_categories,
            zotero_collections=(
                current_content.zotero_collections if zotero_collections is None else zotero_collections
            ),
            csl_json_files=current_content.csl_json_files if csl_json_files is None else csl_json_files,
        ).validated(topic_key)
        changed_fields = _changed_field_names(current_content, new_content)
        if not changed_fields:
            return TopicChange(topic_key, topic.topic_id, f"topic {topic_key} unchanged", changed=False)
        updated_topic = _write_revision(
            connection,
            topic,
            new_content,
            change_note=change_note or f"edited: {', '.join(changed_fields)}",
            created_by=created_by,
        )
        update_topic_state(connection, updated_topic)
    warnings: tuple[str, ...] = ()
    if "question" in changed_fields and reads_like_a_different_interest(current_content.question, new_content.question):
        warnings = (
            (
                f"the new question of {topic_key} shares few words with the old one. If this is a different interest, "
                f"`paperwatch topic replace {topic_key} ...` starts a new topic instead, so the old topic's ratings and "
                "scores are kept apart from it."
            ),
        )
    return TopicChange(
        topic_key,
        topic.topic_id,
        f"edited topic {topic_key}: revision {updated_topic.current_revision} ({', '.join(changed_fields)} changed)",
        relevance_changed=new_content.relevance_sha256 != current_content.relevance_sha256,
        warnings=warnings,
    )


def pause_topic(
    connection: sqlite3.Connection, topic_key: str, *, created_by: str, change_note: str = ""
) -> TopicChange:
    """Stop searching, screening, reading, and reporting for a topic. Its data stays. Queued readings of papers that
    only paused or archived topics promoted are held (not claimed) until a topic of theirs is active again."""
    return _change_status(
        connection, topic_key, TopicStatus.PAUSED, created_by=created_by, change_note=change_note or "paused"
    )


def resume_topic(
    connection: sqlite3.Connection, topic_key: str, *, created_by: str, change_note: str = ""
) -> TopicChange:
    """Make a paused topic active again; its held readings are claimed again in their old order. A topic past its
    expiry date needs a new date (or none) first."""
    return _change_status(
        connection,
        topic_key,
        TopicStatus.ACTIVE,
        created_by=created_by,
        change_note=change_note or "resumed",
        refuse_if_expired_before=utc_now().date(),
    )


def archive_topic(
    connection: sqlite3.Connection, topic_key: str, *, created_by: str, change_note: str = ""
) -> TopicChange:
    """Keep a topic as history only. Its key becomes free; its data stays readable. Queued readings of papers that
    only archived topics promoted are ended (a running one finishes)."""
    return _change_status(
        connection, topic_key, TopicStatus.ARCHIVED, created_by=created_by, change_note=change_note or "archived"
    )


def replace_topic(
    connection: sqlite3.Connection,
    topic_key: str,
    content: TopicContent,
    *,
    created_by: str,
    new_topic_key: str | None = None,
    public_queries: tuple[str, ...] = (),
    priority: float = 1.0,
    expires_on: str | None = None,
    change_note: str = "",
) -> TopicChange:
    """Archive `topic_key` and create its successor (under the same key unless `new_topic_key` is given) in one
    transaction. The successor has its own id, so no score, assessment, rating, or search progress of the old
    topic is ever used for it; queued readings of papers that only archived topics promoted are ended."""
    successor_key = validate_topic_key(new_topic_key or topic_key)
    content = content.validated(successor_key)
    phrases = _normalized_phrases(successor_key, public_queries)
    priority = validate_priority(successor_key, priority)
    expires_on = None if expires_on is None else validate_expiry_date(successor_key, expires_on)
    change_note = validate_change_note(change_note)
    with _writing(connection):
        old_topic = _require_unarchived_topic(connection, topic_key)
        archived_topic = _write_status_change(
            connection,
            old_topic,
            TopicStatus.ARCHIVED,
            change_note=f"replaced by a new topic {successor_key}" + (f": {change_note}" if change_note else ""),
            created_by=created_by,
        )
        update_topic_state(connection, archived_topic)
        end_queued_readings_of_archived_topics(connection)
        if successor_key != topic_key:
            _refuse_taken_key(connection, successor_key)
        successor_id = _create_topic(
            connection,
            successor_key,
            content,
            phrases,
            priority=priority,
            expires_on=expires_on,
            replaces_topic_id=old_topic.topic_id,
            change_note=f"replaces the archived topic {topic_key}" + (f": {change_note}" if change_note else ""),
            created_by=created_by,
        )
    return TopicChange(
        successor_key,
        successor_id,
        f"replaced topic {topic_key}: the old topic is archived with its history; the new topic {successor_key} "
        f"starts fresh ({_describe_inputs(content, phrases)})",
        relevance_changed=True,
    )


def set_topic_priority(
    connection: sqlite3.Connection, topic_key: str, priority: float, *, created_by: str
) -> TopicChange:
    """Set the topic's relative share of reading slots and search budget."""
    priority = validate_priority(topic_key, priority)
    with _writing(connection):
        topic = _require_unarchived_topic(connection, topic_key)
        if topic.priority == priority:
            return TopicChange(topic_key, topic.topic_id, f"topic {topic_key} already has priority {priority:g}", False)
        updated_topic = _write_revision(
            connection,
            replace(topic, priority=priority),
            _current_content(connection, topic),
            change_note=f"priority {topic.priority:g} -> {priority:g}",
            created_by=created_by,
        )
        update_topic_state(connection, updated_topic)
    return TopicChange(topic_key, topic.topic_id, f"topic {topic_key}: priority {topic.priority:g} -> {priority:g}")


def set_topic_expiry(
    connection: sqlite3.Connection, topic_key: str, expires_on: str | None, *, created_by: str
) -> TopicChange:
    """Set (or with None, remove) the date after which the topic pauses itself."""
    expires_on = None if expires_on is None else validate_expiry_date(topic_key, expires_on)
    with _writing(connection):
        topic = _require_unarchived_topic(connection, topic_key)
        if topic.expires_on == expires_on:
            return TopicChange(topic_key, topic.topic_id, f"topic {topic_key}: expiry unchanged", changed=False)
        described_expiry = expires_on or "none"
        updated_topic = _write_revision(
            connection,
            replace(topic, expires_on=expires_on),
            _current_content(connection, topic),
            change_note=f"expiry {topic.expires_on or 'none'} -> {described_expiry}",
            created_by=created_by,
        )
        update_topic_state(connection, updated_topic)
    return TopicChange(topic_key, topic.topic_id, f"topic {topic_key}: expires after {described_expiry}")


def _has_expired(topic: StoredTopic, today: date) -> bool:
    return topic.expires_on is not None and date.fromisoformat(topic.expires_on) < today


def pause_expired_topics(connection: sqlite3.Connection, today: date) -> list[TopicChange]:
    """Pause every active topic whose expiry date is before `today`, with a revision note that says why. Run by the
    commands of the daily pipeline before they read the active topics."""
    changes: list[TopicChange] = []
    if not any(_has_expired(topic, today) for topic in load_topics(connection, (TopicStatus.ACTIVE,))):
        return changes  # the usual case: no write transaction at all
    with _writing(connection):
        for topic in load_topics(connection, (TopicStatus.ACTIVE,)):
            if not _has_expired(topic, today):
                continue
            paused_topic = _write_status_change(
                connection,
                topic,
                TopicStatus.PAUSED,
                change_note=f"paused automatically: its expiry date {topic.expires_on} has passed",
                created_by=CREATED_BY_PIPELINE,
            )
            update_topic_state(connection, paused_topic)
            changes.append(
                TopicChange(
                    topic.topic_key,
                    topic.topic_id,
                    f"topic {topic.topic_key} paused: its expiry date {topic.expires_on} has passed",
                )
            )
    return changes


# --------------------------------------------------------------------------------------------------------------------
# Phrases
# --------------------------------------------------------------------------------------------------------------------


def add_operator_phrase(
    connection: sqlite3.Connection, topic_key: str, raw_phrase: str, *, decided_by: str
) -> TopicChange:
    """A phrase the operator typed is approved at once (an earlier row with the same text is approved again)."""
    phrase = normalize_public_phrase(topic_key, raw_phrase)
    with _writing(connection):
        topic = _require_unarchived_topic(connection, topic_key)
        existing_phrase = find_topic_query_by_phrase(connection, topic.topic_id, phrase)
        if existing_phrase is not None and existing_phrase.status == PhraseStatus.APPROVED:
            return TopicChange(
                topic_key, topic.topic_id, f"topic {topic_key}: phrase {phrase!r} is already approved", False
            )
        if existing_phrase is not None:
            update_topic_query_status(
                connection,
                existing_phrase.query_id,
                PhraseStatus.APPROVED,
                decided_at=utc_now_timestamp(),
                decided_by=decided_by,
            )
        else:
            _insert_operator_phrase(connection, topic.topic_id, phrase, decided_by=decided_by)
        relevance_changed = not _current_content(connection, topic).question
    return TopicChange(
        topic_key, topic.topic_id, f"topic {topic_key}: phrase {phrase!r} approved", relevance_changed=relevance_changed
    )


def propose_phrase(
    connection: sqlite3.Connection,
    topic_key: str,
    raw_phrase: str,
    *,
    suggested_by: str,
    suggestion_reason: str,
    suggested_from_paper_id: str | None = None,
) -> TopicChange:
    """Record a suggested phrase as `proposed`. It is never sent anywhere until the operator approves it. A phrase
    the topic already has, in any state, is not proposed again."""
    phrase = normalize_public_phrase(topic_key, raw_phrase)
    with _writing(connection):
        topic = _require_unarchived_topic(connection, topic_key)
        if find_topic_query_by_phrase(connection, topic.topic_id, phrase) is not None:
            return TopicChange(topic_key, topic.topic_id, f"topic {topic_key}: phrase {phrase!r} already known", False)
        now = utc_now_timestamp()
        insert_topic_query(
            connection,
            StoredTopicQuery(
                query_id=new_internal_id(TOPIC_QUERY_ID_PREFIX),
                topic_id=topic.topic_id,
                phrase=phrase,
                origin=PhraseOrigin.SUGGESTED.value,
                status=PhraseStatus.PROPOSED,
                suggestion_reason=validate_change_note(suggestion_reason),
                suggested_from_paper_id=suggested_from_paper_id,
                created_at=now,
                decided_at=None,
                decided_by=suggested_by,
            ),
        )
    return TopicChange(topic_key, topic.topic_id, f"topic {topic_key}: phrase {phrase!r} proposed")


def approve_phrase(connection: sqlite3.Connection, topic_key: str, raw_phrase: str, *, decided_by: str) -> TopicChange:
    return _decide_phrase(connection, topic_key, raw_phrase, PhraseStatus.APPROVED, decided_by=decided_by)


def reject_phrase(connection: sqlite3.Connection, topic_key: str, raw_phrase: str, *, decided_by: str) -> TopicChange:
    return _decide_phrase(connection, topic_key, raw_phrase, PhraseStatus.REJECTED, decided_by=decided_by)


def retire_phrase(connection: sqlite3.Connection, topic_key: str, raw_phrase: str, *, decided_by: str) -> TopicChange:
    """Stop searching for an approved phrase. Its search progress is kept in case it is approved again."""
    return _decide_phrase(connection, topic_key, raw_phrase, PhraseStatus.RETIRED, decided_by=decided_by)


def _decide_phrase(
    connection: sqlite3.Connection,
    topic_key: str,
    raw_phrase: str,
    new_status: PhraseStatus,
    *,
    decided_by: str,
) -> TopicChange:
    phrase = normalize_public_phrase(topic_key, raw_phrase)
    with _writing(connection):
        topic = _require_unarchived_topic(connection, topic_key)
        existing_phrase = find_topic_query_by_phrase(connection, topic.topic_id, phrase)
        if existing_phrase is None:
            raise TopicChangeRejected(
                f"topic {topic_key} has no phrase {phrase!r}",
                operator_hint=f"see `paperwatch topic show {topic_key}`; add one with `paperwatch topic phrase add`",
            )
        if existing_phrase.status == new_status:
            return TopicChange(
                topic_key, topic.topic_id, f"topic {topic_key}: phrase {phrase!r} already {new_status}", False
            )
        if existing_phrase.status not in PHRASE_TRANSITIONS[new_status]:
            raise TopicChangeRejected(
                f"topic {topic_key}: a {existing_phrase.status} phrase cannot become {new_status}",
                operator_hint="approve a proposed, rejected, or retired phrase; reject a proposed one; retire an "
                "approved one",
            )
        update_topic_query_status(
            connection, existing_phrase.query_id, new_status, decided_at=utc_now_timestamp(), decided_by=decided_by
        )
        relevance_changed = not _current_content(connection, topic).question and PhraseStatus.APPROVED in (
            new_status,
            existing_phrase.status,
        )
    return TopicChange(
        topic_key,
        topic.topic_id,
        f"topic {topic_key}: phrase {existing_phrase.phrase!r} {existing_phrase.status} -> {new_status}",
        relevance_changed=relevance_changed,
    )


# --------------------------------------------------------------------------------------------------------------------
# Example papers
# --------------------------------------------------------------------------------------------------------------------


def add_example_paper(
    connection: sqlite3.Connection, topic_key: str, identifier_text: str, *, added_by: str
) -> TopicChange:
    """Name a paper ('arxiv:2401.01234' or 'doi:10.1/x') as an example of the topic. It becomes a seed of the topic
    (a reference for relevance, never a recommendation) once the catalog holds its text. The identifier is private:
    it goes to a provider only when collector.allow_lookup_by_seed_identifier allows it (the gateway enforces it)."""
    identifier = normalize_example_paper_identifier(topic_key, identifier_text)
    with _writing(connection):
        topic = _require_unarchived_topic(connection, topic_key)
        added = insert_topic_example_paper(
            connection, topic.topic_id, identifier, added_at=utc_now_timestamp(), added_by=added_by
        )
    return TopicChange(
        topic_key,
        topic.topic_id,
        f"topic {topic_key}: example paper {identifier} " + ("added" if added else "already named"),
        added,
        relevance_changed=added,
    )


def remove_example_paper(connection: sqlite3.Connection, topic_key: str, identifier_text: str) -> TopicChange:
    identifier = normalize_example_paper_identifier(topic_key, identifier_text)
    with _writing(connection):
        topic = _require_unarchived_topic(connection, topic_key)
        removed = delete_topic_example_paper(connection, topic.topic_id, identifier)
    return TopicChange(
        topic_key,
        topic.topic_id,
        f"topic {topic_key}: example paper {identifier} " + ("removed" if removed else "was not named"),
        removed,
        relevance_changed=removed,
    )


# --------------------------------------------------------------------------------------------------------------------
# Shared steps (each called inside the operation's write transaction)
# --------------------------------------------------------------------------------------------------------------------


def _require_unarchived_topic(connection: sqlite3.Connection, topic_key: str) -> StoredTopic:
    topic = load_unarchived_topic_by_key(connection, topic_key)
    if topic is None:
        raise TopicChangeRejected(
            f"there is no active or paused topic {topic_key!r}", operator_hint="see `paperwatch topic list`"
        )
    return topic


def _refuse_taken_key(connection: sqlite3.Connection, topic_key: str) -> None:
    if load_unarchived_topic_by_key(connection, topic_key) is not None:
        raise TopicChangeRejected(
            f"a topic {topic_key!r} already exists",
            operator_hint="edit it, or replace it with `paperwatch topic replace`",
        )


def _create_topic(
    connection: sqlite3.Connection,
    topic_key: str,
    content: TopicContent,
    phrases: tuple[str, ...],
    *,
    priority: float,
    expires_on: str | None,
    replaces_topic_id: str | None,
    change_note: str,
    created_by: str,
) -> str:
    now = utc_now_timestamp()
    topic_id = new_internal_id(TOPIC_ID_PREFIX)
    insert_topic(
        connection,
        StoredTopic(
            topic_id=topic_id,
            topic_key=topic_key,
            status=TopicStatus.ACTIVE,
            priority=priority,
            expires_on=expires_on,
            current_revision=1,
            replaces_topic_id=replaces_topic_id,
            created_at=now,
            updated_at=now,
            archived_at=None,
        ),
    )
    _insert_revision(connection, topic_id, 1, content, change_note=change_note, created_by=created_by, now=now)
    for phrase in phrases:
        _insert_operator_phrase(connection, topic_id, phrase, decided_by=created_by)
    return topic_id


def _insert_operator_phrase(connection: sqlite3.Connection, topic_id: str, phrase: str, *, decided_by: str) -> None:
    now = utc_now_timestamp()
    insert_topic_query(
        connection,
        StoredTopicQuery(
            query_id=new_internal_id(TOPIC_QUERY_ID_PREFIX),
            topic_id=topic_id,
            phrase=phrase,
            origin=PhraseOrigin.OPERATOR.value,
            status=PhraseStatus.APPROVED,
            suggestion_reason=None,
            suggested_from_paper_id=None,
            created_at=now,
            decided_at=now,
            decided_by=decided_by,
        ),
    )


def _insert_revision(
    connection: sqlite3.Connection,
    topic_id: str,
    revision_number: int,
    content: TopicContent,
    *,
    change_note: str,
    created_by: str,
    now: str,
) -> None:
    insert_topic_revision(
        connection,
        StoredTopicRevision(
            topic_id=topic_id,
            revision=revision_number,
            question=content.question,
            arxiv_categories=content.arxiv_categories,
            zotero_collections=content.zotero_collections,
            csl_json_files=content.csl_json_files,
            relevance_sha256=content.relevance_sha256,
            change_note=change_note,
            created_at=now,
            created_by=created_by,
        ),
    )


def _write_revision(
    connection: sqlite3.Connection, topic: StoredTopic, content: TopicContent, *, change_note: str, created_by: str
) -> StoredTopic:
    """Insert the next revision and return the topic's new state (the caller writes it)."""
    now = utc_now_timestamp()
    next_revision = topic.current_revision + 1
    _insert_revision(
        connection, topic.topic_id, next_revision, content, change_note=change_note, created_by=created_by, now=now
    )
    return replace(topic, current_revision=next_revision, updated_at=now)


def _write_status_change(
    connection: sqlite3.Connection,
    topic: StoredTopic,
    new_status: TopicStatus,
    *,
    change_note: str,
    created_by: str,
) -> StoredTopic:
    updated_topic = _write_revision(
        connection,
        replace(topic, status=new_status),
        _current_content(connection, topic),
        change_note=change_note,
        created_by=created_by,
    )
    if new_status == TopicStatus.ARCHIVED:
        updated_topic = replace(updated_topic, archived_at=updated_topic.updated_at)
    return updated_topic


def _change_status(
    connection: sqlite3.Connection,
    topic_key: str,
    new_status: TopicStatus,
    *,
    created_by: str,
    change_note: str,
    refuse_if_expired_before: date | None = None,
) -> TopicChange:
    change_note = validate_change_note(change_note)
    with _writing(connection):
        topic = _require_unarchived_topic(connection, topic_key)
        if (
            refuse_if_expired_before is not None
            and topic.expires_on is not None
            and date.fromisoformat(topic.expires_on) < refuse_if_expired_before
        ):
            raise TopicChangeRejected(
                f"topic {topic_key} expired on {topic.expires_on}; it would pause again at the next run",
                operator_hint=f"set a later date first: `paperwatch topic expire {topic_key} YYYY-MM-DD` (or `none`)",
            )
        if topic.status == new_status:
            return TopicChange(topic_key, topic.topic_id, f"topic {topic_key} is already {new_status}", changed=False)
        updated_topic = _write_status_change(
            connection, topic, new_status, change_note=change_note, created_by=created_by
        )
        update_topic_state(connection, updated_topic)
        if new_status == TopicStatus.ARCHIVED:
            end_queued_readings_of_archived_topics(connection)
    return TopicChange(topic_key, topic.topic_id, f"topic {topic_key}: {topic.status} -> {new_status}")


def _current_content(connection: sqlite3.Connection, topic: StoredTopic) -> TopicContent:
    return TopicContent.of_revision(load_topic_revision(connection, topic.topic_id, topic.current_revision))


def _normalized_phrases(topic_key: str, raw_phrases: tuple[str, ...]) -> tuple[str, ...]:
    """Validated phrases without duplicates (ignoring case), in the order given."""
    phrases_by_folded_text: dict[str, str] = {}
    for raw_phrase in raw_phrases:
        phrase = normalize_public_phrase(topic_key, raw_phrase)
        phrases_by_folded_text.setdefault(phrase.lower(), phrase)
    return tuple(phrases_by_folded_text.values())


def _changed_field_names(old_content: TopicContent, new_content: TopicContent) -> list[str]:
    return [
        field_name
        for field_name in ("question", "arxiv_categories", "zotero_collections", "csl_json_files")
        if getattr(old_content, field_name) != getattr(new_content, field_name)
    ]


def _describe_inputs(content: TopicContent, phrases: tuple[str, ...]) -> str:
    return (
        f"{'a' if content.question else 'no'} question, {count_noun(len(phrases), 'phrase')}, "
        f"{count_noun(len(content.arxiv_categories), 'arXiv category', 'arXiv categories')}, "
        f"{count_noun(len(content.zotero_collections) + len(content.csl_json_files), 'seed source')}"
    )
