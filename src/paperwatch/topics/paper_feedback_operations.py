"""Record the user's verdict on a paper: relevant, not relevant, or a seed of a topic.

`relevant` and `not_relevant` feed the feedback similarity signal and the learned fusion; they never change a topic's
relevance hash. `seed` additionally names the paper as an example paper of its topic through the topic operations
(topic_operations.add_example_paper, the same path as `paperwatch topic example add`), which is what changes the
topic's relevance hash: seeds define relevance. The verdict and the example paper are written in one transaction.

A paper is named by its internal id (`p_...`) or by an identifier the catalog knows (`arxiv:<id>`, `doi:<doi>`).
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from paperwatch.core.clock import utc_now_timestamp
from paperwatch.core.errors import SourceInputError, TopicChangeRejected
from paperwatch.core.scholarly_identifiers import normalize_identifier
from paperwatch.core.topic_records import TopicStatus
from paperwatch.storage.catalog import find_paper_id_by_identifier, load_paper_aliases, paper_exists
from paperwatch.storage.database import write_transaction_unless_open
from paperwatch.storage.paper_feedback import FeedbackVerdict, insert_feedback
from paperwatch.storage.topic_store import load_topics, load_unarchived_topic_by_key
from paperwatch.topics.topic_operations import add_example_paper

MAXIMUM_FEEDBACK_NOTE_CHARACTERS = 2000
# Identifier schemes an example paper can be named by, in the order they are preferred.
EXAMPLE_PAPER_IDENTIFIER_SCHEMES = ("arxiv", "doi")


@dataclass(frozen=True)
class FeedbackRecorded:
    """What one verdict did, for the operator."""

    paper_id: str
    topic_key: str | None
    verdict: FeedbackVerdict
    summary: str


def resolve_paper_reference(connection: sqlite3.Connection, paper_reference: str) -> str:
    """The internal paper id for an internal id or a known 'scheme:value' identifier; raises when unknown."""
    reference = paper_reference.strip()
    if paper_exists(connection, reference):
        return reference
    scheme, separator, value = reference.partition(":")
    paper_id = None
    if separator:
        try:
            paper_id = find_paper_id_by_identifier(connection, normalize_identifier(scheme, value).without_version())
        except SourceInputError:
            paper_id = None
    if paper_id is None:
        raise TopicChangeRejected(
            f"no paper {reference[:80]!r} in the catalog",
            operator_hint="name it by its internal id (see `paperwatch status` or the report) or as arxiv:<id> / "
            "doi:<doi> of a catalogued paper",
        )
    return paper_id


def record_paper_feedback(
    connection: sqlite3.Connection,
    paper_reference: str,
    verdict: FeedbackVerdict,
    *,
    topic_key: str | None,
    note: str | None,
    given_by: str,
) -> FeedbackRecorded:
    """Record one verdict (module docstring). Without `topic_key` a `relevant` or `not_relevant` verdict holds for
    every topic; a `seed` needs a topic, which may be left out only while exactly one topic is active. Inside a
    caller's transaction the verdict becomes part of it."""
    if note is not None and len(note) > MAXIMUM_FEEDBACK_NOTE_CHARACTERS:
        raise TopicChangeRejected(f"the note is longer than {MAXIMUM_FEEDBACK_NOTE_CHARACTERS} characters")
    with write_transaction_unless_open(connection):
        paper_id = resolve_paper_reference(connection, paper_reference)
        resolved_topic_key = topic_key
        if verdict == FeedbackVerdict.SEED and resolved_topic_key is None:
            active_topics = load_topics(connection, (TopicStatus.ACTIVE,))
            if len(active_topics) != 1:
                raise TopicChangeRejected(
                    "a seed belongs to one topic",
                    operator_hint="name it with --topic KEY (see `paperwatch topic list`)",
                )
            resolved_topic_key = active_topics[0].topic_key
        topic = None if resolved_topic_key is None else load_unarchived_topic_by_key(connection, resolved_topic_key)
        if resolved_topic_key is not None and topic is None:
            raise TopicChangeRejected(
                f"there is no active or paused topic {resolved_topic_key!r}",
                operator_hint="see `paperwatch topic list`",
            )
        summary_suffix = ""
        if verdict == FeedbackVerdict.SEED and topic is not None:
            example_change = add_example_paper(
                connection, topic.topic_key, _example_identifier(connection, paper_id), added_by=given_by
            )
            summary_suffix = f"; {example_change.summary}"
        insert_feedback(
            connection,
            paper_id=paper_id,
            topic_id=None if topic is None else topic.topic_id,
            verdict=verdict,
            note=note,
            given_by=given_by,
            given_at=utc_now_timestamp(),
        )
    scope = f"topic {resolved_topic_key}" if resolved_topic_key else "every topic"
    return FeedbackRecorded(
        paper_id, resolved_topic_key, verdict, f"paper {paper_id}: {verdict.value} for {scope}{summary_suffix}"
    )


def _example_identifier(connection: sqlite3.Connection, paper_id: str) -> str:
    """The paper's arXiv id or DOI as an example-paper identifier (example papers are named by those only)."""
    aliases = dict(load_paper_aliases(connection, paper_id))
    for scheme in EXAMPLE_PAPER_IDENTIFIER_SCHEMES:
        if scheme in aliases:
            return f"{scheme}:{aliases[scheme]}"
    raise TopicChangeRejected(
        f"paper {paper_id} has no arXiv id or DOI, so it cannot be named as an example paper",
        operator_hint="mark it `relevant` instead, or add a seed through your seed library",
    )
