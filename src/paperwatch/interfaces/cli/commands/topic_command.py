"""`paperwatch topic ...`: list, show, add, edit, pause, resume, archive, replace, prioritize and expire topics, decide
on their search phrases, and apply or export a topics file.

Runs under the no-network egress policy: topics are local data. The output states what changed, one line per change,
and a warning when an edit reads like a different interest. A topic's question is private: it is printed only by
`show` and `export`, to the operator's own terminal or file (an exported file is readable by its owner only).
"""

from __future__ import annotations

import argparse
import sqlite3
import sys

from paperwatch.app.context import AppContext
from paperwatch.core.errors import TopicChangeRejected
from paperwatch.core.file_output import write_bytes_atomically
from paperwatch.core.plurals import count_noun
from paperwatch.core.topic_records import PhraseStatus, TopicStatus
from paperwatch.storage.database import write_transaction
from paperwatch.storage.example_papers import resolve_example_papers
from paperwatch.storage.topic_store import (
    StoredTopic,
    count_topic_results,
    load_topic,
    load_topic_queries,
    load_topic_revision,
    load_topic_revisions,
    load_topics,
    load_topics_by_key,
)
from paperwatch.topics.active_topics import build_topic_record
from paperwatch.topics.seeds.example_lookup import describe_example_papers
from paperwatch.topics.topic_file import apply_topic_entries, export_topics_document, read_topics_file
from paperwatch.topics.topic_operations import (
    CREATED_BY_COMMAND_LINE,
    TopicChange,
    TopicContent,
    add_example_paper,
    add_operator_phrase,
    add_topic,
    approve_phrase,
    archive_topic,
    edit_topic,
    pause_topic,
    reject_phrase,
    remove_example_paper,
    replace_topic,
    resume_topic,
    retire_phrase,
    set_topic_expiry,
    set_topic_priority,
)

EXPORT_FILE_MODE = 0o600  # holds the private questions


def run_topic_command(app: AppContext, arguments: argparse.Namespace) -> int:
    action = arguments.topic_action
    if action == "list":
        _print_topic_list(app, include_archived=arguments.include_archived)
        return 0
    if action == "show":
        _print_topic(app, arguments.topic_key)
        return 0
    if action == "export":
        exported_text = export_topics_document(app.connection)
        if arguments.output_file is None:
            sys.stdout.write(exported_text)
        else:
            write_bytes_atomically(arguments.output_file, exported_text.encode("utf-8"), file_mode=EXPORT_FILE_MODE)
            print(
                f"exported {count_noun(len(load_topics(app.connection, (TopicStatus.ACTIVE, TopicStatus.PAUSED))), 'topic')} "
                f"to {arguments.output_file}"
            )
        return 0
    _print_changes(_run_change(app, arguments))
    return 0


def _run_change(app: AppContext, arguments: argparse.Namespace) -> list[TopicChange]:
    connection = app.connection
    action = arguments.topic_action
    topic_key = getattr(arguments, "topic_key", "")
    by = CREATED_BY_COMMAND_LINE
    if action == "add":
        with write_transaction(connection):  # the topic and its example papers, or nothing
            added = add_topic(
                connection,
                topic_key,
                _content_from_arguments(arguments),
                created_by=by,
                public_queries=tuple(arguments.phrases),
                priority=arguments.priority,
                expires_on=arguments.expires_on,
                change_note=arguments.note,
            )
            return [added, *_add_examples(connection, topic_key, arguments.examples)]
    if action == "edit":
        cleared = set(arguments.cleared_fields)
        return [
            edit_topic(
                connection,
                topic_key,
                created_by=by,
                question=arguments.question,
                arxiv_categories=_edited_list(arguments.arxiv_categories, "categories" in cleared),
                zotero_collections=_edited_list(arguments.zotero_collections, "zotero-collections" in cleared),
                csl_json_files=_edited_list(arguments.csl_json_files, "csl-json-files" in cleared),
                change_note=arguments.note,
            )
        ]
    if action == "pause":
        return [pause_topic(connection, topic_key, created_by=by, change_note=arguments.note)]
    if action == "resume":
        return [resume_topic(connection, topic_key, created_by=by, change_note=arguments.note)]
    if action == "archive":
        return [archive_topic(connection, topic_key, created_by=by, change_note=arguments.note)]
    if action == "replace":
        with write_transaction(connection):
            replaced = replace_topic(
                connection,
                topic_key,
                _content_from_arguments(arguments),
                created_by=by,
                new_topic_key=arguments.new_key,
                public_queries=tuple(arguments.phrases),
                priority=arguments.priority,
                expires_on=arguments.expires_on,
                change_note=arguments.note,
            )
            return [replaced, *_add_examples(connection, arguments.new_key or topic_key, arguments.examples)]
    if action == "priority":
        return [set_topic_priority(connection, topic_key, arguments.priority, created_by=by)]
    if action == "expire":
        expires_on = None if arguments.expires_on.lower() == "none" else arguments.expires_on
        return [set_topic_expiry(connection, topic_key, expires_on, created_by=by)]
    if action == "example":
        if arguments.example_action == "add":
            return [add_example_paper(connection, topic_key, arguments.identifier, added_by=by)]
        return [remove_example_paper(connection, topic_key, arguments.identifier)]
    if action == "phrase":
        phrase_operation = {
            "add": add_operator_phrase,
            "approve": approve_phrase,
            "reject": reject_phrase,
            "retire": retire_phrase,
        }[arguments.phrase_action]
        return [phrase_operation(connection, topic_key, arguments.phrase, decided_by=by)]
    if action == "apply":
        return apply_topic_entries(connection, read_topics_file(arguments.topics_file), prune=arguments.prune)
    raise TopicChangeRejected(f"unknown topic action {action!r}")


def _add_examples(connection: sqlite3.Connection, topic_key: str, identifiers: list[str]) -> list[TopicChange]:
    return [
        add_example_paper(connection, topic_key, identifier, added_by=CREATED_BY_COMMAND_LINE)
        for identifier in identifiers
    ]


def _content_from_arguments(arguments: argparse.Namespace) -> TopicContent:
    return TopicContent(
        question=arguments.question or "",
        arxiv_categories=tuple(arguments.arxiv_categories or ()),
        zotero_collections=tuple(arguments.zotero_collections or ()),
        csl_json_files=tuple(arguments.csl_json_files or ()),
    )


def _edited_list(given_values: list[str] | None, cleared: bool) -> tuple[str, ...] | None:
    """None keeps the topic's list; given values replace it; `--clear` empties it."""
    if cleared:
        if given_values:
            raise TopicChangeRejected("a list cannot be cleared and given new values in the same edit")
        return ()
    return None if given_values is None else tuple(given_values)


def _print_changes(changes: list[TopicChange]) -> None:
    if not changes or not any(change.changed for change in changes):
        print("nothing changed")
    for change in changes:
        print(change.summary)
        if change.changed and change.relevance_changed:
            print(f"  the next collect rescores candidates for {change.topic_key} and re-assesses its best readings")
        for warning in change.warnings:
            print(f"  warning: {warning}")


def _print_topic_list(app: AppContext, *, include_archived: bool) -> None:
    topics = load_topics(app.connection)
    shown_topics = [topic for topic in topics if include_archived or topic.status != TopicStatus.ARCHIVED]
    if not shown_topics:
        print("no topics" + ("" if include_archived else " (see `paperwatch topic list --all` for archived ones)"))
        return
    result_counts = count_topic_results(app.connection)
    for topic in shown_topics:
        approved_phrase_count = len(load_topic_queries(app.connection, topic.topic_id, (PhraseStatus.APPROVED,)))
        proposed_phrase_count = len(load_topic_queries(app.connection, topic.topic_id, (PhraseStatus.PROPOSED,)))
        counts = result_counts.get(topic.topic_id)
        print(
            f"{topic.topic_key}  {topic.status}  revision {topic.current_revision}  priority {topic.priority:g}"
            + (f"  expires after {topic.expires_on}" if topic.expires_on else "")
            + f"  {count_noun(approved_phrase_count, 'approved phrase')}"
            + (f", {proposed_phrase_count} proposed" if proposed_phrase_count else "")
            + (f"  {count_noun(counts.assessed_reviews, 'assessed reading')}" if counts else "")
            + (f"  (archived {topic.archived_at})" if topic.archived_at else "")
        )


def _print_topic(app: AppContext, topic_key: str) -> None:
    topics_with_key = load_topics_by_key(app.connection, topic_key)
    if not topics_with_key:
        raise TopicChangeRejected(f"there is no topic {topic_key!r}", operator_hint="see `paperwatch topic list --all`")
    for topic in topics_with_key:  # the current one last, after the archived topics that held the key before
        _print_one_topic(app, topic)


def _print_one_topic(app: AppContext, topic: StoredTopic) -> None:
    revision = load_topic_revision(app.connection, topic.topic_id, topic.current_revision)
    print(f"{topic.topic_key} ({topic.status}, revision {topic.current_revision}, priority {topic.priority:g})")
    print(
        f"  id: {topic.topic_id}; created {topic.created_at}"
        + (f"; expires after {topic.expires_on}" if topic.expires_on else "")
    )
    if topic.replaces_topic_id:
        predecessor = load_topic(app.connection, topic.replaces_topic_id)
        print(f"  replaces: {predecessor.topic_key if predecessor else '?'} ({topic.replaces_topic_id})")
    print(f"  question (private): {revision.question or '(none)'}")
    print(f"  arXiv categories: {', '.join(revision.arxiv_categories) or '(none)'}")
    print(f"  Zotero collections: {', '.join(revision.zotero_collections) or '(none)'}")
    print(f"  CSL JSON files: {', '.join(revision.csl_json_files) or '(none)'}")
    topic_record = build_topic_record(app.connection, topic)
    example_lines = describe_example_papers(
        resolve_example_papers(app.connection, topic_record)[1],
        lookups_allowed=app.config.collector.allow_lookup_by_seed_identifier,
        with_identifiers=True,
    )
    print(f"  {example_lines[0]} (private)" if example_lines else "  example papers: (none)")
    for example_line in example_lines[1:]:
        print(f"  {example_line}")
    topic_queries = load_topic_queries(app.connection, topic.topic_id)
    print(f"  phrases: {'(none)' if not topic_queries else ''}")
    for topic_query in topic_queries:
        origin_text = "" if topic_query.origin == "operator" else f", {topic_query.origin}"
        print(f"    [{topic_query.status}{origin_text}] {topic_query.phrase}")
    print("  revisions:")
    for past_revision in load_topic_revisions(app.connection, topic.topic_id):
        print(
            f"    {past_revision.revision}  {past_revision.created_at}  by {past_revision.created_by}: "
            f"{past_revision.change_note}"
        )
