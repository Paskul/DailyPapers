"""Suggested phrases: the phrase suggester role proposes new public search phrases from a topic's best-rated readings.

`collect` queues at most discovery.phrase_suggestions_per_run `suggest_phrases` jobs per run, one per topic and per
discovery.phrase_suggestion_interval_hours (the job key carries the interval), for active topics with at least one
reading rated discovery.citing_works_minimum_topic_score or more. The worker runs the role over the readings' TITLES
(and the topic's question, which stays with the model and is never sent to a provider) and stores each checked
suggestion as a `proposed` phrase with its reason and source paper (topics/topic_operations.propose_phrase).

A proposed phrase is never sent to any provider. The operator approves it with `paperwatch topic phrase approve`;
with discovery.auto_approve_suggested_phrases = true it is approved at once, so the model's words go to the public
search services without review (status and the job log say so).
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from paperwatch.config.sections.discovery import DiscoverySettings
from paperwatch.core.errors import TopicChangeRejected
from paperwatch.core.plurals import count_noun
from paperwatch.core.topic_records import ActiveTopic
from paperwatch.roles.phrase_suggester import PHRASE_SUGGESTER_ROLE_NAME
from paperwatch.storage.catalog import load_paper
from paperwatch.storage.dispatch_order import JobDispatchOrder, JobPriorityClass
from paperwatch.storage.expansion_sources import list_well_rated_reviewed_papers
from paperwatch.storage.jobs import enqueue_job_if_absent
from paperwatch.storage.topic_store import load_topic_queries
from paperwatch.topics.topic_operations import approve_phrase, propose_phrase

SUGGEST_PHRASES_JOB_KIND = "suggest_phrases"
MAXIMUM_TITLES_PER_SUGGESTION = 10
# After every reading and comparison: suggestions are the least urgent model work.
SUGGESTION_ORDER_OFFSET = -2_000_000.0
AUTO_APPROVED_BY = f"{PHRASE_SUGGESTER_ROLE_NAME} (discovery.auto_approve_suggested_phrases)"


@dataclass(frozen=True)
class PhraseSuggestionJobInput:
    topic_id: str
    topic_relevance_sha256: str

    def to_payload(self) -> dict[str, Any]:
        return {"topic_id": self.topic_id, "topic_relevance_sha256": self.topic_relevance_sha256}

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> PhraseSuggestionJobInput:
        return cls(payload["topic_id"], payload["topic_relevance_sha256"])


def queue_phrase_suggestions(
    connection: sqlite3.Connection,
    topics: tuple[ActiveTopic, ...],
    discovery_settings: DiscoverySettings,
    moment: datetime,
    *,
    max_attempts_per_job: int,
) -> int:
    """Queue the due suggestion jobs, highest priority topic first. Call inside a write transaction."""
    if not discovery_settings.suggest_phrases_enabled:
        return 0
    interval_seconds = discovery_settings.phrase_suggestion_interval_hours * 3600
    interval_number = int(moment.timestamp() // interval_seconds)
    queued_count = 0
    for topic in sorted(topics, key=lambda topic: (-topic.priority, topic.topic_key)):
        if queued_count >= discovery_settings.phrase_suggestions_per_run:
            break
        if not list_well_rated_reviewed_papers(
            connection, topic.topic_id, minimum_topic_score=discovery_settings.citing_works_minimum_topic_score, limit=1
        ):
            continue
        job_input = PhraseSuggestionJobInput(topic.topic_id, topic.relevance_sha256)
        queued_count += enqueue_job_if_absent(
            connection,
            job_key=f"{SUGGEST_PHRASES_JOB_KIND}:{topic.topic_id}:{interval_number}",
            kind=SUGGEST_PHRASES_JOB_KIND,
            paper_id=None,
            input_version=topic.relevance_sha256,
            input_payload=job_input.to_payload(),
            dispatch_order=JobDispatchOrder(
                JobPriorityClass.COMPARISON, within_class_order_primary=SUGGESTION_ORDER_OFFSET
            ),
            max_attempts=max_attempts_per_job,
        )
    return queued_count


@dataclass(frozen=True)
class PreparedPhraseSuggestion:
    job_input: PhraseSuggestionJobInput
    topic_key: str
    role_input: dict[str, Any] | None
    reason_without_model_call: str = ""


def prepare_phrase_suggestion(
    connection: sqlite3.Connection,
    topics: tuple[ActiveTopic, ...],
    job_input: PhraseSuggestionJobInput,
    discovery_settings: DiscoverySettings,
) -> PreparedPhraseSuggestion:
    """The role input, or the reason no model call is needed (topic paused, archived or changed; no good reading)."""
    topic = next((topic for topic in topics if topic.topic_id == job_input.topic_id), None)
    if topic is None:
        return PreparedPhraseSuggestion(job_input, job_input.topic_id, None, "the topic is no longer active")
    if not discovery_settings.suggest_phrases_enabled:
        return PreparedPhraseSuggestion(job_input, topic.topic_key, None, "discovery.suggest_phrases_enabled is false")
    papers = []
    for paper_id in list_well_rated_reviewed_papers(
        connection,
        topic.topic_id,
        minimum_topic_score=discovery_settings.citing_works_minimum_topic_score,
        limit=MAXIMUM_TITLES_PER_SUGGESTION,
    ):
        paper = load_paper(connection, paper_id)
        if paper.title:
            papers.append({"paper_id": paper_id, "title": paper.title})
    if not papers:
        return PreparedPhraseSuggestion(job_input, topic.topic_key, None, "no well-rated reading with a title")
    role_input = {
        "topic": {
            "topic_id": topic.topic_id,
            "question": topic.question,
            "phrases": [stored.phrase for stored in load_topic_queries(connection, topic.topic_id)],
        },
        "papers": papers,
    }
    return PreparedPhraseSuggestion(job_input, topic.topic_key, role_input)


@dataclass(frozen=True)
class StoredSuggestions:
    proposed: tuple[str, ...]
    auto_approved: bool

    def describe(self, topic_key: str) -> str:
        if not self.proposed:
            return f"topic {topic_key}: no new phrase suggested"
        phrases = ", ".join(repr(phrase) for phrase in self.proposed)
        if self.auto_approved:
            return (
                f"topic {topic_key}: {count_noun(len(self.proposed), 'suggested phrase')} APPROVED WITHOUT REVIEW and searched from "
                f"the next collect on ({phrases}); set discovery.auto_approve_suggested_phrases = false to review them"
            )
        return (
            f"topic {topic_key}: {count_noun(len(self.proposed), 'phrase')} proposed ({phrases}); approve with "
            f"`paperwatch topic phrase approve {topic_key} <phrase>`; nothing is sent before"
        )


def store_phrase_suggestions(
    connection: sqlite3.Connection,
    prepared: PreparedPhraseSuggestion,
    validated_output: dict[str, Any],
    discovery_settings: DiscoverySettings,
) -> StoredSuggestions:
    """Store each suggestion as a proposed phrase (approved at once with auto-approval). Call inside the job's write
    transaction. A suggestion the topic operations reject (e.g. the topic was archived meanwhile) is skipped."""
    proposed: list[str] = []
    for suggestion in validated_output["suggestions"]:
        try:
            change = propose_phrase(
                connection,
                prepared.topic_key,
                suggestion["phrase"],
                suggested_by=PHRASE_SUGGESTER_ROLE_NAME,
                suggestion_reason=suggestion["reason"],
                suggested_from_paper_id=suggestion["paper_id"],
            )
        except TopicChangeRejected:
            continue
        if not change.changed:
            continue
        proposed.append(suggestion["phrase"])
        if discovery_settings.auto_approve_suggested_phrases:
            approve_phrase(connection, prepared.topic_key, suggestion["phrase"], decided_by=AUTO_APPROVED_BY)
    return StoredSuggestions(tuple(proposed), discovery_settings.auto_approve_suggested_phrases)
