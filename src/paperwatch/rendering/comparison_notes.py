"""The permanent note of one comparison: output/comparisons/<comparison id>.md, which the daily
report links to.

Rendered only from the saved comparison and trusted metadata. It links both paper notes relatively
(../papers/<paper id>/<review id>.md, Obsidian-safe) and their sources (built from identifiers). Every model or paper
text is escaped. Like reading notes, a comparison note is written once and never rewritten; `report` restores a
missing one from the database, producing the same bytes.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any

from paperwatch.core.errors import UnsafeOutputPath
from paperwatch.core.file_output import make_output_file_group_readable, write_output_file_atomically
from paperwatch.rendering.note_locations import comparison_note_path, paper_note_link_from_sibling_dir
from paperwatch.rendering.notes import ATTRIBUTION_NOTE, render_banner_lines, render_code_span, render_source_links
from paperwatch.rendering.sentence_ends import sentence_terminator
from paperwatch.security.markdown_safety import escape_untrusted_inline_text
from paperwatch.storage.catalog import load_paper_aliases
from paperwatch.storage.research_graph import load_comparison, load_comparison_ids
from paperwatch.storage.reviews import load_compared_review_summary, load_review_evidence_passages

logger = logging.getLogger(__name__)

COMPARABILITY_LABELS = {
    "comparable": "comparable",
    "partially_comparable": "partially comparable",
    "incompatible": "incompatible",
}


def write_comparison_note_if_missing(
    connection: sqlite3.Connection, comparison_notes_dir: Path, comparison_id: str, *, banner: str = ""
) -> bool:
    """Write the note unless it exists. Raises UnsafeOutputPath, writing nothing, when the comparison id (or an id the
    note links) is not an internal id."""
    note_path = comparison_note_path(comparison_notes_dir, comparison_id)
    if note_path.exists():
        make_output_file_group_readable(note_path)
        return False
    write_output_file_atomically(
        note_path,
        render_comparison_note(connection, comparison_id, banner=banner).encode("utf-8"),
        containing_dir=comparison_notes_dir,
    )
    return True


def restore_missing_comparison_notes(
    connection: sqlite3.Connection, comparison_notes_dir: Path, *, banner: str = ""
) -> int:
    """Write every missing comparison note. A comparison whose id is not an internal id is skipped and logged by
    name; the others are still written."""
    restored_count = 0
    for comparison_id in load_comparison_ids(connection):
        try:
            restored_count += write_comparison_note_if_missing(
                connection, comparison_notes_dir, comparison_id, banner=banner
            )
        except UnsafeOutputPath as unsafe_path:
            logger.warning("comparison note not written: %s", unsafe_path)
    return restored_count


def render_comparison_note(connection: sqlite3.Connection, comparison_id: str, *, banner: str = "") -> str:
    comparison = load_comparison(connection, comparison_id)
    content = comparison.comparison_content
    side_by_review_id = {
        review_id: _load_side(connection, review_id, label)
        for review_id, label in ((comparison.lower_review_id, "A"), (comparison.higher_review_id, "B"))
    }
    note_lines = [
        f"# Comparison {render_code_span(comparison_id)}",
        "",
        *render_banner_lines(banner),
        f"- Question: topic {render_code_span(comparison.topic_key)}",
        f"- Conditions: **{COMPARABILITY_LABELS.get(content['conditions_comparability'], 'unknown')}**"
        + (
            f" · shared evidence dimensions: {', '.join(content.get('shared_dimensions', []))}"
            if content.get("shared_dimensions")
            else ""
        ),
        (
            f"- Compared {comparison.completed_at} · model "
            f"{escape_untrusted_inline_text(comparison.model_identity)} · prompt "
            f"{comparison.prompt_version}"
        ),
        "",
        "## Papers",
        "",
    ]
    for side in side_by_review_id.values():
        note_lines.append(
            f"- **{side['label']}** {escape_untrusted_inline_text(side['title'])}"
            f" ({escape_untrusted_inline_text(side['year']) or 'year unknown'}, {side['coverage']}) · "
            f"[reading note](<{paper_note_link_from_sibling_dir(side['paper_id'], side['review_id'])}>) · "
            f"source: {side['sources']}"
        )
    if content["insufficient_evidence"]:
        note_lines += ["", "> The comparison found the two reviews insufficient to support a conclusion."]
    note_lines += [
        "",
        "## What the evidence permits the reader to conclude",
        "",
        _render_supported(content["reader_conclusion"], side_by_review_id),
    ]
    note_lines += ["", "## Differences in conditions", ""]
    note_lines += [
        f"- ({escape_untrusted_inline_text(difference['dimension'])}) "
        + _render_supported(difference, side_by_review_id)
        for difference in content["condition_differences"]
    ] or ["- None stated."]
    for heading, field_name in (("Agreements", "agreements"), ("Differences", "differences")):
        note_lines += ["", f"## {heading}", ""]
        note_lines += [f"- {_render_supported(item, side_by_review_id)}" for item in content[field_name]] or [
            "- None stated."
        ]
    if content["result_ranking"]:
        ranking = content["result_ranking"][0]
        preferred_side = side_by_review_id.get(ranking["preferred_review_id"])
        note_lines += [
            "",
            "## Ranking of the results",
            "",
            f"- Preferred: **{preferred_side['label'] if preferred_side else '?'}** for "
            f"{escape_untrusted_inline_text(ranking['criterion'])}{sentence_terminator(str(ranking['criterion']))} "
            f"{escape_untrusted_inline_text(ranking['justification'])}"
            + _render_evidence(ranking["evidence"], side_by_review_id),
        ]
        if ranking["conditions_caveat"].strip():
            note_lines.append(
                "- Caveat about the conditions: " + escape_untrusted_inline_text(ranking["conditions_caveat"])
            )
    note_lines += ["", "## Evidence passages", "", f"> {ATTRIBUTION_NOTE}", ""]
    for side in side_by_review_id.values():
        for passage in side["passages"].values():
            note_lines.append(
                f"- {side['label']} `{passage.passage_id}` "
                f"({escape_untrusted_inline_text(passage.location_label)}): "
                f"{escape_untrusted_inline_text(passage.passage_text[:700])}"
            )
    return "\n".join(note_lines).rstrip() + "\n"


def _load_side(connection: sqlite3.Connection, review_id: str, label: str) -> dict[str, Any]:
    compared_review = load_compared_review_summary(connection, review_id)
    return {
        "label": label,
        "review_id": review_id,
        "paper_id": compared_review.paper_id,
        "title": compared_review.title,
        "year": (compared_review.first_published_date or "")[:4],
        "coverage": compared_review.coverage,
        "sources": render_source_links(load_paper_aliases(connection, compared_review.paper_id)),
        "passages": load_review_evidence_passages(connection, review_id),
    }


def _render_supported(item: dict[str, Any], side_by_review_id: dict[str, dict[str, Any]]) -> str:
    return (escape_untrusted_inline_text(item["statement"]) or "Not stated.") + _render_evidence(
        item["evidence"], side_by_review_id
    )


def _render_evidence(evidence: list[dict[str, Any]], side_by_review_id: dict[str, dict[str, Any]]) -> str:
    rendered = []
    for item in evidence:
        side = side_by_review_id.get(item["review_id"])
        if side is None:
            continue
        passage = side["passages"].get(item["passage_id"])
        location = f" ({escape_untrusted_inline_text(passage.location_label)})" if passage else ""
        rendered.append(
            f"{side['label']} `{item['passage_id']}`{location}: “{escape_untrusted_inline_text(item['excerpt'])}”"
        )
    return (" — " + "; ".join(rendered)) if rendered else ""
