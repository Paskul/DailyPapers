"""Each topic's short list for abstract triage: a pure function of the topic's ranking, its slots, the settings and
what the model already answered (`TopicTriageProgress`).

The ranking holds the papers that could still be promoted for the topic (its pool, minus what this run promoted,
minus what fails the minimum screening score or the raw-score floor), ordered by fused score (ties by paper id). A
paper rated below the minimum, given up on, or rated and a near-duplicate of a paper already taken is CLOSED for the
topic: it keeps its rank, but it gets no place, so the next best papers move up and the list works its way down the
pool. The list:
  * top          the best `shortlist_multiple` x the topic's daily slots (at least one slot) that are not closed;
  * new_release  new releases below those, down to rank `new_release_window` x the short list's size, at most
                 `new_release_cap_per_run`, best first;
  * exploration  `exploration_per_topic` papers from the ranks just below the top (EXPLORATION_BAND_MULTIPLE - 1 times
                 its size), chosen by a hash of the topic, the paper and the day: the same papers all day, other
                 papers the next day. The sample is drawn before the closed papers are left out, so a paper rated low
                 today is not replaced by another one today.
The ratings of the exploration sample are the labels from below the cutoff that the learned fusion otherwise lacks,
and they find what the ranker misses: an exploration paper rated well is promoted like any other.

The bound on model time: a topic sends the model at most SHORT_LISTS_OFFERED_PER_DAY x the short list's size papers a
day. Once that many were sent, no other unrated paper gets a place until the next day. New releases are neither
counted nor held back: there are only so many of them, and they are the news. So a pool with few good papers is
searched over several days instead of being rated whole at once.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from paperwatch.config import TriageSettings
from paperwatch.core.abstract_triage import ShortlistInclusion
from paperwatch.storage.abstract_triage_store import ShortlistEntry

EXPLORATION_BAND_MULTIPLE = 4
SHORT_LISTS_OFFERED_PER_DAY = 2  # one before the day's promotion, and one refill for what was promoted or rated low


@dataclass(frozen=True)
class TopicTriageProgress:
    """What the model already answered for one topic, under the topic's present definition."""

    closed_paper_ids: frozenset[str] = frozenset()  # no place on the list (module docstring)
    settled_paper_ids: frozenset[str] = frozenset()  # not offered (again): rated, whatever the rating, or given up on
    offered_today_paper_ids: frozenset[str] = frozenset()  # sent to the model today, rated or not


@dataclass(frozen=True)
class TopicShortlist:
    entries: tuple[ShortlistEntry, ...]
    shortlist_size: int  # the size of the "top" part as set by the slots (fewer papers may exist)
    left_for_tomorrow: int = 0  # unrated papers that got no place because the day's offers are used up

    def count(self, inclusion: ShortlistInclusion) -> int:
        return sum(entry.inclusion == inclusion for entry in self.entries)


def shortlist_size_for(daily_slots: int, triage_settings: TriageSettings) -> int:
    return triage_settings.shortlist_multiple * max(1, daily_slots)


def mark_topic_shortlist(
    topic_id: str,
    ranked_paper_ids: Sequence[str],
    new_release_paper_ids: frozenset[str],
    daily_slots: int,
    triage_settings: TriageSettings,
    day: date,
    progress: TopicTriageProgress = TopicTriageProgress(),
) -> TopicShortlist:
    """The short list of one topic. `ranked_paper_ids` are the promotable papers, closed ones included, best fused
    score first."""
    size = shortlist_size_for(daily_slots, triage_settings)
    ranked = list(enumerate(ranked_paper_ids, start=1))
    open_papers = [(rank, paper_id) for rank, paper_id in ranked if paper_id not in progress.closed_paper_ids]
    top = open_papers[:size]
    last_top_rank = top[-1][0] if top else 0
    window_end = int(triage_settings.new_release_window * size)
    new_releases = [
        (rank, paper_id)
        for rank, paper_id in open_papers[size:]
        if rank <= window_end and paper_id in new_release_paper_ids
    ][: triage_settings.new_release_cap_per_run]
    taken = {paper_id for _rank, paper_id in new_releases}
    band = [
        (rank, paper_id)
        for rank, paper_id in ranked[last_top_rank : last_top_rank + (EXPLORATION_BAND_MULTIPLE - 1) * size]
        if paper_id not in taken
    ]
    sample = sorted(band, key=lambda item: hashlib.sha256(f"{topic_id}|{day}|{item[1]}".encode()).hexdigest())[
        : triage_settings.exploration_per_topic
    ]
    exploration = [(rank, paper_id) for rank, paper_id in sorted(sample) if paper_id not in progress.closed_paper_ids]

    needs_no_new_offer = progress.settled_paper_ids | progress.offered_today_paper_ids | new_release_paper_ids
    counted_offers = len(progress.offered_today_paper_ids - new_release_paper_ids)
    offers_left = max(0, SHORT_LISTS_OFFERED_PER_DAY * size - counted_offers)
    left_for_tomorrow = 0
    entries: list[ShortlistEntry] = []
    for inclusion, papers in (
        (ShortlistInclusion.TOP, top),
        (ShortlistInclusion.NEW_RELEASE, new_releases),
        (ShortlistInclusion.EXPLORATION, exploration),
    ):
        for rank, paper_id in papers:
            if paper_id not in needs_no_new_offer:
                if offers_left == 0:
                    left_for_tomorrow += 1
                    continue
                offers_left -= 1
            entries.append(ShortlistEntry(paper_id, inclusion, rank))
    return TopicShortlist(tuple(entries), size, left_for_tomorrow)
