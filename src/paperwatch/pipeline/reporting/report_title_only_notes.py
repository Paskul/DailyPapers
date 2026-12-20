"""The report's list "Relevant by title, not read": papers noted since the previous report instead of read.

A candidate without an abstract and without an open full text is never read (paperwatch.storage.title_only_notes).
When the selection reaches it, it is noted; the next report lists it per topic, after the read papers, with its
title, year, work type, a link built from its DOI (or arXiv id), its paper id (for `paperwatch feedback` and
`paperwatch explain`), and why it ranked: the example paper it is
closest to or the phrases it matches, and the abstract triage rating of its title when there is one. No model call
is made for this list. The facts are frozen with the report's snapshot, so a rerun renders the same bytes.
Titles are untrusted text and are escaped (markdown_safety); links are built only from canonical identifiers.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from typing import Any

from paperwatch.core.scholarly_identifiers import ARXIV_SCHEME, DOI_SCHEME
from paperwatch.rendering.notes import render_code_span, render_source_links
from paperwatch.security.markdown_safety import escape_untrusted_inline_text
from paperwatch.storage.catalog import load_paper
from paperwatch.storage.title_only_notes import load_notes_between

MAXIMUM_NOTES_PER_TOPIC_IN_A_REPORT = 20  # a backlog of days without a report must not bury the read papers
MAXIMUM_MATCHED_PHRASES_SHOWN = 3
NOTES_SECTION_HEADING = "## Relevant by title, not read (no abstract or open text)"
NOTES_SECTION_INTRODUCTION = (
    "These papers rank high for a topic by their title, but no abstract and no open full text exists for them, so "
    "they were not read. Their scores compare them with other papers known by title only."
)


@dataclass(frozen=True)
class ReportNote:
    """One noted paper as the report shows it (untrusted: `title`, `topic_key`, `closest_example_title`, phrases)."""

    paper_id: str
    topic_key: str
    title: str
    year: str | None
    work_type: str | None
    doi: str | None
    arxiv_id: str | None
    rank_in_topic: int | None
    pool_size: int | None
    closest_example_title: str | None
    matched_phrases: tuple[str, ...]
    triage_rating: int | None

    def to_record(self) -> dict[str, Any]:
        return {**asdict(self), "matched_phrases": list(self.matched_phrases)}

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> ReportNote:
        return cls(**{**record, "matched_phrases": tuple(record.get("matched_phrases", ()))})


def collect_report_notes(
    connection: sqlite3.Connection, window: tuple[str, str], reportable_topic_ids: frozenset[str]
) -> tuple[ReportNote, ...]:
    """The notes made in the window (previous cutoff, this cutoff] of the reportable topics, of papers that were not
    read meanwhile: by topic key, then the rank they had in their topic."""
    notes = []
    shown_by_topic: dict[str, int] = {}
    for note in load_notes_between(connection, window[0], window[1]):
        if note.topic_id is None or note.topic_id not in reportable_topic_ids or note.topic_key is None:
            continue
        if note.was_read:
            continue
        if shown_by_topic.get(note.topic_id, 0) >= MAXIMUM_NOTES_PER_TOPIC_IN_A_REPORT:
            continue
        shown_by_topic[note.topic_id] = shown_by_topic.get(note.topic_id, 0) + 1
        explanation = json.loads(note.explanation_json or "{}")
        closest_seed_ids = [value for value in explanation.get("closest_seed_ids", []) if isinstance(value, str)]
        notes.append(
            ReportNote(
                paper_id=note.paper_id,
                topic_key=note.topic_key,
                title=note.title,
                year=note.first_published_date[:4] if note.first_published_date else None,
                work_type=note.work_type,
                doi=note.doi,
                arxiv_id=note.arxiv_id,
                rank_in_topic=note.rank_in_topic,
                pool_size=note.pool_size,
                closest_example_title=_title_of(connection, closest_seed_ids[0]) if closest_seed_ids else None,
                matched_phrases=tuple(
                    phrase for phrase in explanation.get("matched_phrases", []) if isinstance(phrase, str)
                )[:MAXIMUM_MATCHED_PHRASES_SHOWN],
                triage_rating=note.triage_rating,
            )
        )
    return tuple(notes)


def _title_of(connection: sqlite3.Connection, paper_id: str) -> str | None:
    try:
        return load_paper(connection, paper_id).title
    except LookupError:
        return None


def render_title_only_notes(notes: tuple[ReportNote, ...]) -> list[str]:
    """The section's Markdown lines; none when nothing was noted."""
    if not notes:
        return []
    lines = [
        "",
        NOTES_SECTION_HEADING,
        "",
        NOTES_SECTION_INTRODUCTION,
    ]
    current_topic_key: str | None = None
    for note in notes:
        if note.topic_key != current_topic_key:
            current_topic_key = note.topic_key
            lines += ["", f"### {escape_untrusted_inline_text(note.topic_key)}", ""]
        lines.append(_render_note_line(note))
    return lines


def _render_note_line(note: ReportNote) -> str:
    facts = [
        escape_untrusted_inline_text(note.year) or "year unknown",
        escape_untrusted_inline_text((note.work_type or "").replace("-", " ")) or "type unknown",
    ]
    identifiers = [(DOI_SCHEME, note.doi)] if note.doi else ([(ARXIV_SCHEME, note.arxiv_id)] if note.arxiv_id else [])
    if identifiers:
        facts.append(render_source_links([(scheme, value) for scheme, value in identifiers if value]))
    reasons = []
    if note.rank_in_topic is not None and note.pool_size is not None:
        reasons.append(f"rank {note.rank_in_topic} of {note.pool_size}")
    if note.closest_example_title:
        reasons.append(f"closest example paper: {escape_untrusted_inline_text(note.closest_example_title)}")
    if note.matched_phrases:
        reasons.append(
            "matches " + ", ".join(f"“{escape_untrusted_inline_text(phrase)}”" for phrase in note.matched_phrases)
        )
    if note.triage_rating is not None:
        reasons.append(f"rated {note.triage_rating}/4 from its title")
    reason_text = f" — {'; '.join(reasons)}" if reasons else ""
    return (
        f"- **{escape_untrusted_inline_text(note.title)}** ({'; '.join(facts)}){reason_text}"
        f" · {render_code_span(note.paper_id)}"
    )
