"""Abstract triage and title-only notes in the dashboard API (docs/DASHBOARD_API.md): the overview's summary over
all topics, and one topic's short list with what waits for a rating.

Both read the triage state as of the last promotion run (storage.abstract_triage_store.load_triage_state_by_topic,
the same read `paperwatch status` prints). Ratings are numbers; the model's reasons are not part of these answers.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from dataclasses import asdict
from typing import Any

from paperwatch.core.topic_records import TopicStatus
from paperwatch.storage.abstract_triage_store import TopicTriageState, load_triage_state_by_topic
from paperwatch.storage.dashboard_triage_queries import load_topic_shortlist
from paperwatch.storage.topic_store import load_topics
from paperwatch.topics.active_topics import build_topic_record


def _state_json(state: TopicTriageState) -> dict[str, Any]:
    rated = sum(state.rated_count_by_rating.values())
    return {
        "marked_at": state.marked_at,
        "pool_size": state.pool_size,
        "listed": state.listed_count,
        "top": state.shortlist_size,
        "new_releases": state.new_release_count,
        "exploration": state.exploration_count,
        "rated": rated,
        "rated_by_rating": {str(rating): count for rating, count in sorted(state.rated_count_by_rating.items())},
        "waiting": state.waiting_count,
        "waiting_since": state.waiting_since,
        "given_up": state.given_up_count,
        "empty_slots": state.empty_slots,
        "slots_awaiting_ratings": state.slots_awaiting_ratings,
        "fell_back": state.fell_back,
        "last_fallback_at": state.last_fallback_at,
        "job_open": state.triage_job_open,
    }


def describe_triage_overview(states: Mapping[str, TopicTriageState]) -> dict[str, Any] | None:
    """The sum over active topics, and each topic's line; None when no topic has a short list (triage off, or no
    collect since it was switched on)."""
    if not states:
        return None
    topics = [{"topic_key": state.topic_key, **_state_json(state)} for state in states.values()]
    return {
        "marked_at": max(state.marked_at for state in states.values()),
        "listed": sum(topic["listed"] for topic in topics),
        "rated": sum(topic["rated"] for topic in topics),
        "waiting": sum(topic["waiting"] for topic in topics),
        "given_up": sum(topic["given_up"] for topic in topics),
        "empty_slots": sum(topic["empty_slots"] for topic in topics),
        "slots_awaiting_ratings": sum(topic["slots_awaiting_ratings"] for topic in topics),
        "topics_fell_back": sum(1 for topic in topics if topic["fell_back"]),
        "jobs_open": sum(1 for topic in topics if topic["job_open"]),
        "topics": sorted(topics, key=lambda topic: topic["topic_key"]),
    }


def describe_topic_triage(connection: sqlite3.Connection, topic_id: str) -> dict[str, Any] | None:
    """One active topic's triage and its short list (titles are untrusted text); None without a short list."""
    state = load_triage_state_by_topic(connection).get(topic_id)
    if state is None:
        return None
    return {**_state_json(state), "short_list": [asdict(paper) for paper in load_topic_shortlist(connection, topic_id)]}


def load_triage_overview(connection: sqlite3.Connection) -> dict[str, Any] | None:
    return describe_triage_overview(load_triage_state_by_topic(connection))


def current_relevance_json(connection: sqlite3.Connection) -> str:
    """{topic id: the topic's present effective relevance hash} as JSON, for active and paused topics: an abstract
    rating made under another hash is stale (paperwatch.storage.dashboard_triage_queries)."""
    topics = load_topics(connection, (TopicStatus.ACTIVE, TopicStatus.PAUSED))
    return json.dumps({topic.topic_id: build_topic_record(connection, topic).relevance_sha256 for topic in topics})
