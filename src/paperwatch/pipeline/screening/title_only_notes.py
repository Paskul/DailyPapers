"""Candidates without an abstract and without a text to read: noted when the selection reaches them, never read.

A model reading needs text. A candidate whose only text is its title, and for which no full text can be read
(`ReadableTextFinder`: the fulltext stage's rule, given to promotion by the app), must not take a reading slot. The
selection (promotion_selection.py, rated_promotion_selection.py) runs with these candidates in place, in its usual
order; when it reaches one, the candidate is NOTED instead of promoted and the selection goes on to the next
candidate, so every reading slot still goes to a paper that can be read. Notes are capped per topic and UTC day
(`[screening] title_only_notes_per_topic`; 0 = off, and such a candidate is then skipped and stays in the pool).
A note does not use `daily_promotion_limit`. The notebook is the selection's record of this, like the redundancy
tracker it is mutable for the length of one selection.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from paperwatch.pipeline.screening.signal_normalization import MINIMUM_TEXT_CLASS_SIZE
from paperwatch.storage.title_only_notes import NoteReason, load_text_facts

# (connection, paper ids without an abstract) -> those of them that have a text to read
ReadableTextFinder = Callable[[sqlite3.Connection, Iterable[str]], frozenset[str]]


def find_papers_with_extracted_text(connection: sqlite3.Connection, paper_ids: Iterable[str]) -> frozenset[str]:
    """The default finder when nothing is known about the installation: only a text already extracted counts."""
    return frozenset(
        paper_id
        for paper_id, facts in load_text_facts(connection, paper_ids).items()
        if facts.has_usable_extracted_text
    )


@dataclass(frozen=True)
class SelectedNote:
    """A candidate the selection reached for `topic_id` and noted instead of promoting."""

    paper_id: str
    topic_id: str


@dataclass
class TitleOnlyNotebook:
    """The candidates that have nothing to read, the notes each topic may still make today, and the notes made."""

    unreadable_paper_ids: frozenset[str]
    notes_left_by_topic_id: dict[str, int]
    notes: list[SelectedNote] = field(default_factory=list)
    skipped_paper_ids: set[str] = field(default_factory=set)  # reached with no note left: they stay in the pool

    def has_nothing_to_read(self, paper_id: str) -> bool:
        return paper_id in self.unreadable_paper_ids

    def note_or_skip(self, paper_id: str, topic_id: str) -> None:
        """The selection reached a candidate with nothing to read for `topic_id`: note it while the topic has notes
        left today, else skip it. Either way the selection goes on to the next candidate."""
        if self.notes_left_by_topic_id.get(topic_id, 0) > 0:
            self.notes_left_by_topic_id[topic_id] -= 1
            self.notes.append(SelectedNote(paper_id, topic_id))
        else:
            self.skipped_paper_ids.add(paper_id)

    @property
    def noted_paper_ids(self) -> frozenset[str]:
        return frozenset(note.paper_id for note in self.notes)


def notes_left_today(
    topic_ids: Iterable[str], notes_per_topic: int, notes_today_by_topic_id: dict[str, int]
) -> dict[str, int]:
    """Per topic, how many notes it may still make today."""
    return {topic_id: max(0, notes_per_topic - notes_today_by_topic_id.get(topic_id, 0)) for topic_id in topic_ids}


def describe_title_only_comparison(title_only_candidates_in_pool: int) -> str:
    """How a paper without an abstract was scored, in words (`paperwatch explain`, the dashboard's paper detail)."""
    if title_only_candidates_in_pool >= MINIMUM_TEXT_CLASS_SIZE:
        return (
            "scored on its title only (no abstract) and compared with the other title-only candidates of the pool "
            f"({title_only_candidates_in_pool} in the last ranking)"
        )
    return (
        f"scored on its title only (no abstract); the pool had too few title-only candidates "
        f"({title_only_candidates_in_pool}, fewer than {MINIMUM_TEXT_CLASS_SIZE}) for a reference of their own, so "
        "it was compared with the whole pool"
    )


def describe_note_reason(note_reason: str) -> str:
    """Why a paper was noted instead of read, in words."""
    if note_reason == NoteReason.TEXT_DID_NOT_ARRIVE:
        return "promoted for its full text, which did not arrive; it has no abstract, and a title alone is not read"
    return "relevant by its title, but it has no abstract and no open full text to read"
