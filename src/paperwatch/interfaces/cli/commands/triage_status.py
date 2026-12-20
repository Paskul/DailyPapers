"""Abstract triage in `paperwatch status` and `paperwatch explain`. Ratings and reasons are model output produced
from untrusted abstracts: they are printed escaped (printable_text) and never interpreted."""

from __future__ import annotations

import sqlite3

from paperwatch.core.abstract_triage import ABSTRACT_TRIAGE_PROMPT_VERSION, MAXIMUM_UNANSWERED_OFFERS
from paperwatch.core.plurals import count_noun
from paperwatch.interfaces.cli.commands.feedback_command import printable_text
from paperwatch.storage.abstract_triage_store import (
    load_rating_relevance_sha256,
    load_shortlist_place,
    load_stored_rating,
    load_triage_state_by_topic,
)
from paperwatch.topics.active_topics import load_active_topics


def print_triage_status(connection: sqlite3.Connection) -> None:
    """One line per topic with a short list: its size, the ratings so far, what waits, and empty slots or fallback."""
    states = load_triage_state_by_topic(connection)
    if not states:
        return  # triage off, or no collect since it was switched on: no line
    print("Abstract triage (ratings 0-4 of the short-listed abstracts):")
    for state in sorted(states.values(), key=lambda state: state.topic_key):
        ratings = " ".join(f"{rating}:{count}" for rating, count in sorted(state.rated_count_by_rating.items()))
        waiting = f"{state.waiting_count} waiting" + (f" since {state.waiting_since}" if state.waiting_since else "")
        extras = []
        if state.given_up_count:
            extras.append(f"{state.given_up_count} without a usable answer after {MAXIMUM_UNANSWERED_OFFERS} offers")
        if state.triage_job_open:
            extras.append("a triage job is open")
        if state.empty_slots:
            extras.append(f"{count_noun(state.empty_slots, 'slot')} left empty at the last collect")
        if state.slots_awaiting_ratings:
            extras.append(
                f"{count_noun(state.slots_awaiting_ratings, 'slot')} kept open until the new abstracts are rated"
            )
        if state.fell_back:
            extras.append("the last collect fell back to the fused order (ratings waited too long)")
        print(
            f"  {printable_text(state.topic_key, 40)}: {state.listed_count} listed ({state.shortlist_size} top, "
            f"{state.new_release_count} new releases, {state.exploration_count} exploration) of a pool of "
            f"{state.pool_size}; rated {ratings}; {waiting}" + "".join(f"; {extra}" for extra in extras)
        )


def print_pair_triage(connection: sqlite3.Connection, paper_id: str, topic_id: str) -> None:
    """The paper's abstract rating for the topic, whether it is current, and its place on the short list."""
    stored = load_stored_rating(connection, paper_id, topic_id)
    place = load_shortlist_place(connection, paper_id, topic_id)
    if stored is None and place is None:
        return
    if stored is not None:
        current_relevance = next(
            (topic.relevance_sha256 for topic in load_active_topics(connection) if topic.topic_id == topic_id), None
        )
        current = (
            stored.prompt_version == ABSTRACT_TRIAGE_PROMPT_VERSION
            and current_relevance is not None
            and load_rating_relevance_sha256(connection, paper_id, topic_id) == current_relevance
        )
        print(
            f"  abstract rating {stored.rating}/4 ({'current' if current else 'stale: topic or prompt changed'}, "
            f"{stored.rated_at}): {printable_text(stored.reason, 300)}"
        )
    if place is not None:
        print(
            f"  short list: {place.inclusion.value} at fused rank {place.fused_rank}, listed since "
            f"{place.first_shortlisted_at}; {count_noun(place.unanswered_offers, 'unanswered offer')}"
        )
