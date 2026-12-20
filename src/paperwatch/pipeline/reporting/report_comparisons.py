"""The saved comparisons a report shows ("Include completed comparisons that help interpret the selected
work"). Loaded by id from the frozen snapshot; the writer sees them as data, the renderer links their notes."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from paperwatch.rendering.note_locations import comparison_note_link_from_sibling_dir
from paperwatch.storage.report_snapshots import load_comparison_report_record


@dataclass(frozen=True)
class ComparisonSummary:
    comparison_id: str
    topic_id: str
    topic_key: str  # the user's name of the topic, for display
    review_ids: tuple[str, str]
    paper_titles: tuple[str, str]  # untrusted text; escaped when rendered
    conditions_comparability: str  # comparable | partially_comparable | incompatible
    reader_conclusion: str  # untrusted model text; escaped when rendered
    insufficient_evidence: bool

    @property
    def note_relative_path_from_daily_dir(self) -> str:
        return comparison_note_link_from_sibling_dir(self.comparison_id)

    def to_writer_input(self) -> dict[str, Any]:
        return {
            "comparison_id": self.comparison_id,
            "topic_id": self.topic_id,
            "review_ids": list(self.review_ids),
            "conditions_comparability": self.conditions_comparability,
            "reader_conclusion": self.reader_conclusion,
            "insufficient_evidence": self.insufficient_evidence,
        }


def load_comparison_summaries(
    connection: sqlite3.Connection, comparison_ids: tuple[str, ...]
) -> list[ComparisonSummary]:
    summaries = []
    for comparison_id in comparison_ids:
        comparison_row = load_comparison_report_record(connection, comparison_id)
        if comparison_row is None:
            continue
        content = json.loads(comparison_row.comparison_json)
        summaries.append(
            ComparisonSummary(
                comparison_id=comparison_id,
                topic_id=comparison_row.topic_id,
                topic_key=comparison_row.topic_key,
                review_ids=(comparison_row.lower_review_id, comparison_row.higher_review_id),
                paper_titles=(comparison_row.lower_title, comparison_row.higher_title),
                conditions_comparability=content.get("conditions_comparability", "unknown"),
                reader_conclusion=content.get("reader_conclusion", {}).get("statement", ""),
                insufficient_evidence=bool(content.get("insufficient_evidence")),
            )
        )
    return summaries
