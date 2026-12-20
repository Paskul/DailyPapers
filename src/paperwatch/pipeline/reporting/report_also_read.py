"""The report's list "Also read": the papers read in the report's window that it does not rank.

Which reviews: the latest review of each paper completed in the window (after the previous report's cutoff, at or
before this one's: the reviews the opening counts) that the selection did not choose. Most are below
report.minimum_reading_priority; where another rule of the selection kept a review out (held for a later report by
report.max_papers_per_report, one of the user's seeds, already recommended earlier, withdrawn or retracted), its line
says so, taken from the selection's own verdict (report_selection.UnrankedReason).
Each line: the reading priority, the title linking the reading note, the year, the topic key, the paper id (what
`paperwatch feedback` takes) and that reason. Highest priority first, then the paper id; at most
MAXIMUM_ALSO_READ_LINES, and a last line counts the rest. No model sees this list. It is frozen with the report's
snapshot, so a rerun renders the same bytes, and a snapshot saved without it renders without the section.
Titles are untrusted text and are escaped (markdown_safety); note links are built only from internal ids
(rendering/note_locations.py).
"""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from paperwatch.pipeline.reporting.report_selection import UnrankedReason, reportable_best_assessment
from paperwatch.rendering.note_locations import paper_note_link_from_sibling_dir
from paperwatch.rendering.notes import render_code_span
from paperwatch.security.markdown_safety import escape_untrusted_inline_text
from paperwatch.storage.report_snapshots import load_latest_reviews_completed_in_window

MAXIMUM_ALSO_READ_LINES = 30  # the rest is counted, and `paperwatch status papers` and the dashboard list it
ALSO_READ_SECTION_HEADING = "## Also read"
UNRANKED_REASON_TEXT: dict[str, str] = {  # below the threshold needs no words
    UnrankedReason.HELD_FOR_LATER: "held for a later report (daily limit)",
    UnrankedReason.SEED: "one of your seed papers",
    UnrankedReason.ALREADY_RECOMMENDED: "recommended in an earlier report",
    UnrankedReason.WITHDRAWN: "withdrawn",
    UnrankedReason.RETRACTED: "retracted",
}


@dataclass(frozen=True)
class AlsoReadEntry:
    """One unranked reading as the report shows it (untrusted: `title`, `topic_key`, `year`)."""

    paper_id: str
    review_id: str
    title: str
    year: str | None
    topic_key: str | None  # the topic of its best score; None when not rated
    reading_priority: int | None
    unranked_reason: str  # an UnrankedReason value

    def to_record(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> AlsoReadEntry:
        return cls(**record)


@dataclass(frozen=True)
class AlsoReadList:
    """The lines a report shows and how many more there were."""

    entries: tuple[AlsoReadEntry, ...] = ()
    not_shown_count: int = 0


def collect_also_read(
    connection: sqlite3.Connection,
    window: tuple[str, str],
    *,
    ranked_review_ids: frozenset[str],
    unranked_reason_by_review_id: Mapping[str, UnrankedReason],
    reportable_topic_ids: frozenset[str],
) -> AlsoReadList:
    """The window's latest reviews that the report does not rank, with the selection's reason for each."""
    entries = []
    for review_row in load_latest_reviews_completed_in_window(connection, window):
        if review_row.review_id in ranked_review_ids:
            continue
        if review_row.withdrawal_notice_kind is not None:
            reason = UnrankedReason(review_row.withdrawal_notice_kind)
        else:
            reason = unranked_reason_by_review_id.get(review_row.review_id, UnrankedReason.BELOW_THRESHOLD)
        best_assessment = reportable_best_assessment(connection, review_row.review_id, window[1], reportable_topic_ids)
        entries.append(
            AlsoReadEntry(
                paper_id=review_row.paper_id,
                review_id=review_row.review_id,
                title=review_row.title,
                year=review_row.first_published_date[:4] if review_row.first_published_date else None,
                topic_key=None if best_assessment is None else best_assessment.topic_key,
                reading_priority=None if best_assessment is None else round(best_assessment.priority_score_out_of_100),
                unranked_reason=reason.value,
            )
        )
    entries.sort(
        key=lambda entry: (-(entry.reading_priority if entry.reading_priority is not None else -1), entry.paper_id)
    )
    return AlsoReadList(
        entries=tuple(entries[:MAXIMUM_ALSO_READ_LINES]),
        not_shown_count=max(0, len(entries) - MAXIMUM_ALSO_READ_LINES),
    )


def render_also_read(also_read: AlsoReadList, minimum_reading_priority: int) -> list[str]:
    """The section's Markdown lines; none when the list is empty."""
    if not also_read.entries:
        return []
    lines = [
        "",
        ALSO_READ_SECTION_HEADING,
        "",
        (
            "Papers read since the previous report that are not ranked above. A paper is ranked when its reading "
            f"priority reaches {minimum_reading_priority}; where another rule kept one out, its line says so. If one "
            "deserved better, `paperwatch feedback <paper id> relevant` tells the ranker."
        ),
        "",
    ]
    lines += [_render_also_read_line(entry) for entry in also_read.entries]
    if also_read.not_shown_count:
        lines.append(f"- … and {also_read.not_shown_count} more: see `paperwatch status papers` or the dashboard.")
    return [*lines, ""]  # the next section's heading needs a blank line after the list


def _render_also_read_line(entry: AlsoReadEntry) -> str:
    score_text = f"{entry.reading_priority}/100" if entry.reading_priority is not None else "not rated"
    facts = [
        (
            f"[{escape_untrusted_inline_text(entry.title) or 'untitled'}]"
            f"(<{paper_note_link_from_sibling_dir(entry.paper_id, entry.review_id)}>)"
        ),
        escape_untrusted_inline_text(entry.year) or "year unknown",
    ]
    if entry.topic_key:
        facts.append(f"topic {render_code_span(entry.topic_key)}")
    facts.append(render_code_span(entry.paper_id))
    reason_text = UNRANKED_REASON_TEXT.get(entry.unranked_reason)
    return f"- {score_text} · {' · '.join(facts)}" + (f" — {reason_text}" if reason_text else "")
