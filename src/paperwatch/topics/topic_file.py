"""topics.toml: read it, reconcile the topic store with it, and write the store back in the same format.

The database is the source of truth. The file is a convenient way to write many topics at once: `paperwatch init`
imports it into an empty database, `./setup.sh` and `paperwatch topic apply FILE` reconcile the store with it, and
`paperwatch topic export` writes the current topics in the same format. The daily pipeline never reads it.

    [[topics]]
    id = "team-safety"                       # the topic key
    question = "..."                         # PRIVATE; never sent to a paper provider
    public_queries = ["..."]                 # approved search phrases
    arxiv_categories = ["cs.RO"]
    zotero_collections = []                  # seed sources
    csl_json_files = []
    example_papers = ["arxiv:2401.01234"]    # optional, PRIVATE: papers that show what the topic is about (seeds)
    priority = 1.0                           # optional: relative share of reading slots and search budget
    expires_on = "2027-03-31"                # optional: the topic pauses itself after this date

Applying a file adds topics whose key is missing, edits topics whose question or inputs differ (a new revision),
approves listed phrases and retires approved phrases the entry no longer lists, does the same for example papers,
and sets a listed priority or expiry. The whole file is applied in one transaction: all of it, or nothing.
It never changes a topic's status, except that `prune` archives active topics the file no longer lists.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from paperwatch.config.loading import build_settings_section, read_toml_file
from paperwatch.core.errors import TopicChangeRejected
from paperwatch.core.plurals import count_noun
from paperwatch.core.topic_records import PhraseStatus, TopicStatus
from paperwatch.storage.database import write_transaction
from paperwatch.storage.topic_store import (
    load_topic_example_paper_identifiers,
    load_topic_queries,
    load_topics,
    load_unarchived_topic_by_key,
)
from paperwatch.topics.active_topics import build_topic_record
from paperwatch.topics.topic_operations import (
    CREATED_BY_TOPICS_FILE,
    TopicChange,
    TopicContent,
    add_example_paper,
    add_operator_phrase,
    add_topic,
    archive_topic,
    edit_topic,
    remove_example_paper,
    retire_phrase,
    set_topic_expiry,
    set_topic_priority,
)
from paperwatch.topics.topic_validation import (
    normalize_public_phrase,
    validate_example_papers,
    validate_expiry_date,
    validate_priority,
    validate_topic_key,
)


@dataclass(frozen=True)
class TopicFileEntry:
    """One [[topics]] entry as written in the file (the key is called `id` there)."""

    topic_key: str
    question: str = ""
    public_queries: tuple[str, ...] = ()
    arxiv_categories: tuple[str, ...] = ()
    zotero_collections: tuple[str, ...] = ()
    csl_json_files: tuple[str, ...] = ()
    example_papers: tuple[str, ...] = ()  # normalized identifiers ('arxiv:...', 'doi:...')
    priority: float | None = None  # None: the file does not set it
    expires_on: str | None = None

    @property
    def content(self) -> TopicContent:
        return TopicContent(self.question, self.arxiv_categories, self.zotero_collections, self.csl_json_files)


@dataclass(frozen=True)
class _EntryFields:
    """The fields of an entry that the generic settings loader type-checks."""

    topic_key: str
    question: str = ""
    public_queries: tuple[str, ...] = ()
    arxiv_categories: tuple[str, ...] = ()
    zotero_collections: tuple[str, ...] = ()
    csl_json_files: tuple[str, ...] = ()
    example_papers: tuple[str, ...] = ()
    priority: float = 1.0
    expires_on: str = ""


def read_topics_file(topics_file_path: Path) -> tuple[TopicFileEntry, ...]:
    """Parse and validate a topics file. Raises ConfigurationError (TopicChangeRejected) naming the bad entry."""
    raw_topics_file = read_toml_file(
        topics_file_path,
        missing_file_hint="check the path; `paperwatch topic export FILE` writes the current topics to a file, and "
        "`paperwatch init` writes a template, topics.toml, into the home",
    )
    return parse_topics_document(raw_topics_file, str(topics_file_path))


def parse_topics_document(raw_topics_file: dict[str, Any], file_label: str) -> tuple[TopicFileEntry, ...]:
    unknown_top_level_keys = set(raw_topics_file) - {"topics"}
    if unknown_top_level_keys:
        raise TopicChangeRejected(
            f"{count_noun(len(unknown_top_level_keys), 'unknown key')} {sorted(unknown_top_level_keys)} in {file_label}; topics are declared as [[topics]] entries"
        )
    raw_entries = raw_topics_file.get("topics", [])
    if not isinstance(raw_entries, list):
        raise TopicChangeRejected(f"`topics` in {file_label} must be an array of tables ([[topics]])")
    entries: list[TopicFileEntry] = []
    seen_keys: set[str] = set()
    for entry_index, raw_entry in enumerate(raw_entries):
        if not isinstance(raw_entry, dict):
            raise TopicChangeRejected(f"topic #{entry_index + 1} in {file_label} must be a table")
        renamed_entry = {("topic_key" if key == "id" else key): value for key, value in raw_entry.items()}
        if "topic_key" in raw_entry:
            raise TopicChangeRejected(f"topic #{entry_index + 1} in {file_label}: the key is written `id`")
        fields = build_settings_section(_EntryFields, renamed_entry, f"topics #{entry_index + 1}")
        topic_key = validate_topic_key(fields.topic_key)
        if topic_key in seen_keys:
            raise TopicChangeRejected(f"duplicate topic id '{topic_key}' in {file_label}")
        seen_keys.add(topic_key)
        validated_content = TopicContent(
            fields.question, fields.arxiv_categories, fields.zotero_collections, fields.csl_json_files
        ).validated(topic_key)
        entries.append(
            TopicFileEntry(
                topic_key=topic_key,
                question=validated_content.question,
                public_queries=tuple(normalize_public_phrase(topic_key, phrase) for phrase in fields.public_queries),
                arxiv_categories=validated_content.arxiv_categories,
                zotero_collections=validated_content.zotero_collections,
                csl_json_files=validated_content.csl_json_files,
                example_papers=validate_example_papers(topic_key, fields.example_papers),
                priority=validate_priority(topic_key, fields.priority) if "priority" in renamed_entry else None,
                expires_on=validate_expiry_date(topic_key, fields.expires_on) if fields.expires_on else None,
            )
        )
    return tuple(entries)


def apply_topic_entries(
    connection: sqlite3.Connection,
    entries: tuple[TopicFileEntry, ...],
    *,
    prune: bool = False,
    created_by: str = CREATED_BY_TOPICS_FILE,
) -> list[TopicChange]:
    """Reconcile the store with `entries` (already validated) and return only what changed. Without `prune`
    nothing is archived; with it, active topics the entries do not list are archived. All in ONE write
    transaction: if any change is refused, nothing of the file is written."""
    with write_transaction(connection):
        return _apply_entries(connection, entries, prune=prune, created_by=created_by)


def _apply_entries(
    connection: sqlite3.Connection, entries: tuple[TopicFileEntry, ...], *, prune: bool, created_by: str
) -> list[TopicChange]:
    changes: list[TopicChange] = []
    for entry in entries:
        if load_unarchived_topic_by_key(connection, entry.topic_key) is None:
            changes.append(
                add_topic(
                    connection,
                    entry.topic_key,
                    entry.content,
                    created_by=created_by,
                    public_queries=entry.public_queries,
                    priority=entry.priority if entry.priority is not None else 1.0,
                    expires_on=entry.expires_on,
                    change_note="added from a topics file",
                )
            )
            changes.extend(_reconcile_example_papers(connection, entry, created_by))
            continue
        changes.append(
            edit_topic(
                connection,
                entry.topic_key,
                created_by=created_by,
                question=entry.question,
                arxiv_categories=entry.arxiv_categories,
                zotero_collections=entry.zotero_collections,
                csl_json_files=entry.csl_json_files,
            )
        )
        changes.extend(_reconcile_phrases(connection, entry, created_by))
        changes.extend(_reconcile_example_papers(connection, entry, created_by))
        if entry.priority is not None:
            changes.append(set_topic_priority(connection, entry.topic_key, entry.priority, created_by=created_by))
        if entry.expires_on is not None:
            changes.append(set_topic_expiry(connection, entry.topic_key, entry.expires_on, created_by=created_by))
    if prune:
        listed_keys = {entry.topic_key for entry in entries}
        for topic in load_topics(connection, (TopicStatus.ACTIVE,)):
            if topic.topic_key not in listed_keys:
                changes.append(
                    archive_topic(
                        connection, topic.topic_key, created_by=created_by, change_note="no longer in the topics file"
                    )
                )
    return [change for change in changes if change.changed]


def _reconcile_phrases(connection: sqlite3.Connection, entry: TopicFileEntry, created_by: str) -> list[TopicChange]:
    topic = load_unarchived_topic_by_key(connection, entry.topic_key)
    if topic is None:
        return []
    listed_phrases = {phrase.lower() for phrase in entry.public_queries}
    changes = [
        add_operator_phrase(connection, entry.topic_key, phrase, decided_by=created_by)
        for phrase in entry.public_queries
    ]
    for approved_query in load_topic_queries(connection, topic.topic_id, (PhraseStatus.APPROVED,)):
        if approved_query.phrase.lower() not in listed_phrases:
            changes.append(retire_phrase(connection, entry.topic_key, approved_query.phrase, decided_by=created_by))
    return changes


def _reconcile_example_papers(
    connection: sqlite3.Connection, entry: TopicFileEntry, created_by: str
) -> list[TopicChange]:
    topic = load_unarchived_topic_by_key(connection, entry.topic_key)
    if topic is None:
        return []
    changes = [
        add_example_paper(connection, entry.topic_key, identifier, added_by=created_by)
        for identifier in entry.example_papers
    ]
    for identifier in load_topic_example_paper_identifiers(connection, topic.topic_id):
        if identifier not in entry.example_papers:
            changes.append(remove_example_paper(connection, entry.topic_key, identifier))
    return changes


def export_topics_document(connection: sqlite3.Connection) -> str:
    """The active and paused topics as a topics file that `apply` reads back without changes. A paused topic is
    marked by a comment: the file format carries no status."""
    blocks = [
        (
            "# Research topics exported by `paperwatch topic export`. The database is the source of truth; apply an\n"
            "# edited copy with `paperwatch topic apply FILE` (add --prune to archive topics you removed).\n"
        )
    ]
    for topic in load_topics(connection, (TopicStatus.ACTIVE, TopicStatus.PAUSED)):
        topic_record = build_topic_record(connection, topic)
        lines = []
        if topic.status == TopicStatus.PAUSED:
            lines.append("# paused (apply does not change a topic's status)")
        lines += [
            "[[topics]]",
            f"id = {_toml_string(topic.topic_key)}",
            f"question = {_toml_string(topic_record.question)}",
            f"public_queries = {_toml_string_array(topic_record.public_queries)}",
            f"arxiv_categories = {_toml_string_array(topic_record.arxiv_categories)}",
            f"zotero_collections = {_toml_string_array(topic_record.zotero_collections)}",
            f"csl_json_files = {_toml_string_array(topic_record.csl_json_files)}",
        ]
        if topic_record.example_paper_identifiers:
            lines.append(f"example_papers = {_toml_string_array(topic_record.example_paper_identifiers)}")
        if topic.priority != 1.0:
            lines.append(f"priority = {topic.priority!r}")
        if topic.expires_on is not None:
            lines.append(f"expires_on = {_toml_string(topic.expires_on)}")
        blocks.append("\n".join(lines) + "\n")
    return "\n".join(blocks)


def _toml_string(text: str) -> str:
    """A TOML basic string. JSON string escapes are valid TOML escapes; DEL must be escaped too in TOML."""
    return json.dumps(text, ensure_ascii=False).replace("\x7f", "\\u007f")


def _toml_string_array(values: tuple[str, ...]) -> str:
    return "[" + ", ".join(_toml_string(value) for value in values) + "]"
