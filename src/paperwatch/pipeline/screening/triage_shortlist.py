"""Each topic's short list for abstract triage: a pure function of the topic's ranking, its slots and the settings.

Of the papers that could still be promoted for the topic (its pool, minus what this run promoted, minus what fails
the minimum screening score or the raw-score floor), ordered by fused score (ties by paper id):
  * top          the best `shortlist_multiple` x the topic's daily slots (at least one slot);
  * new_release  new releases below those, down to rank `new_release_window` x the short list's size, at most
                 `new_release_cap_per_run`, best first;
  * exploration  `exploration_per_topic` papers from the ranks just below the short list (down to
                 EXPLORATION_BAND_MULTIPLE x its size), chosen by a hash of the topic, the paper and the UTC day:
                 the same papers all day (a second run that day costs no new ratings), other papers the next day.
The ratings of the exploration sample are the labels from below the cutoff that the learned fusion otherwise lacks,
and they find what the ranker misses: an exploration paper rated well is promoted like any other.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

from paperwatch.config import TriageSettings
from paperwatch.core.abstract_triage import ShortlistInclusion
from paperwatch.storage.abstract_triage_store import ShortlistEntry

EXPLORATION_BAND_MULTIPLE = 4


@dataclass(frozen=True)
class TopicShortlist:
    entries: tuple[ShortlistEntry, ...]
    shortlist_size: int  # the size of the "top" part as set by the slots (fewer papers may exist)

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
    utc_day: str,
) -> TopicShortlist:
    """The short list of one topic. `ranked_paper_ids` are the promotable papers, best fused score first."""
    size = shortlist_size_for(daily_slots, triage_settings)
    entries = [
        ShortlistEntry(paper_id, ShortlistInclusion.TOP, rank)
        for rank, paper_id in enumerate(ranked_paper_ids[:size], start=1)
    ]
    window_end = int(triage_settings.new_release_window * size)
    new_releases = [
        ShortlistEntry(paper_id, ShortlistInclusion.NEW_RELEASE, rank)
        for rank, paper_id in enumerate(ranked_paper_ids[size:window_end], start=size + 1)
        if paper_id in new_release_paper_ids
    ][: triage_settings.new_release_cap_per_run]
    taken = {entry.paper_id for entry in new_releases}
    band = [
        (rank, paper_id)
        for rank, paper_id in enumerate(ranked_paper_ids[size : EXPLORATION_BAND_MULTIPLE * size], start=size + 1)
        if paper_id not in taken
    ]
    sample = sorted(band, key=lambda item: hashlib.sha256(f"{topic_id}|{utc_day}|{item[1]}".encode()).hexdigest())[
        : triage_settings.exploration_per_topic
    ]
    exploration = [ShortlistEntry(paper_id, ShortlistInclusion.EXPLORATION, rank) for rank, paper_id in sorted(sample)]
    return TopicShortlist(tuple(entries + new_releases + exploration), size)
