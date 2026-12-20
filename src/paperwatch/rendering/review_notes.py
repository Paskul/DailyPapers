"""Load a saved review with everything its note needs, and write the note file (one place for worker and report).

The worker writes the note right after the review commits; the report writes any note that is missing (a crash
between commit and file write, or a deleted file), always from the saved review, so the bytes are the same.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from paperwatch.core.file_output import make_output_file_group_readable, write_output_file_atomically
from paperwatch.core.seed_records import build_seed_id
from paperwatch.rendering.note_locations import paper_note_path
from paperwatch.rendering.notes import SelectedReview, render_paper_note
from paperwatch.storage.catalog import load_paper, load_paper_aliases
from paperwatch.storage.example_papers import EXAMPLE_SEED_SOURCE, load_example_paper_title
from paperwatch.storage.reviews import load_latest_topic_assessments, load_review, load_review_evidence_passages
from paperwatch.storage.seed_store import load_seed_title


def load_selected_review(
    connection: sqlite3.Connection, review_id: str, *, rank: int = 0, assessed_no_later_than: str | None = None
) -> SelectedReview:
    """`assessed_no_later_than` (a report's cutoff) ignores topic re-assessments made after it."""
    review_row = load_review(connection, review_id)
    topic_assessments = load_latest_topic_assessments(
        connection, review_id, assessed_no_later_than=assessed_no_later_than
    )
    matched_seed_ids = {
        seed_id
        for assessment in topic_assessments
        for seed_id in assessment.assessment_record.get("matched_seed_ids", [])
    }
    return SelectedReview(
        rank=rank,
        paper=load_paper(connection, review_row.paper_id),
        review=review_row,
        review_content=json.loads(review_row.review_json),
        paper_aliases=load_paper_aliases(connection, review_row.paper_id),
        topic_assessments=topic_assessments,
        evidence_passages=load_review_evidence_passages(connection, review_id),
        seed_titles_by_id=load_seed_titles(connection, matched_seed_ids),
    )


def load_seed_titles(connection: sqlite3.Connection, seed_ids: set[str]) -> dict[str, str]:
    seed_titles: dict[str, str] = {}
    for seed_id in seed_ids:
        seed_source, _separator, seed_item_key = seed_id.partition(":")
        seed_title = (
            load_example_paper_title(connection, seed_item_key)
            if seed_source == EXAMPLE_SEED_SOURCE
            else load_seed_title(connection, seed_source, seed_item_key)
        )
        if seed_title is not None and build_seed_id(seed_source, seed_item_key) == seed_id:
            seed_titles[seed_id] = seed_title
    return seed_titles


def write_paper_note_if_missing(paper_notes_dir: Path, selected_review: SelectedReview, *, banner: str = "") -> bool:
    """Notes are immutable per review revision: write or restore, never rewrite. Returns True if written. Raises
    UnsafeOutputPath, writing nothing, when the paper or review id is not an internal id (note_locations)."""
    note_path = paper_note_path(paper_notes_dir, str(selected_review.paper.paper_id), selected_review.review.review_id)
    if note_path.exists():
        make_output_file_group_readable(note_path)
        return False
    write_output_file_atomically(
        note_path, render_paper_note(selected_review, banner=banner).encode("utf-8"), containing_dir=paper_notes_dir
    )
    return True
