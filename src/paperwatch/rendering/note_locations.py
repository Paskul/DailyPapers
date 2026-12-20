"""Where notes and reports live under the output directory, built only from internal ids and report dates.

Every id here is read from the database, which another account may be able to write (the shared state group of the
hardened deployment, a restored backup), so each one is checked against the form of an internal id before it becomes
a path part or a link target. A value that fails raises UnsafeOutputPath from the path functions; the link functions
return a link that leads nowhere instead, so one altered row cannot stop a report from being rendered.
"""

from __future__ import annotations

import re
from pathlib import Path

from paperwatch.core.errors import UnsafeOutputPath
from paperwatch.core.identifiers import (
    COMPARISON_ID_PREFIX,
    PAPER_ID_PREFIX,
    REVIEW_ID_PREFIX,
    is_internal_id,
    require_internal_id,
)

REPORT_DATE_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}")
LINK_TO_NOTHING = "#"  # the target of a link whose id is not an internal id


def paper_note_path(paper_notes_dir: Path, paper_id: str, review_id: str) -> Path:
    """output/papers/<paper id>/<review id>.md. Raises UnsafeOutputPath if either id is not an internal id."""
    return (
        paper_notes_dir
        / require_internal_id(paper_id, PAPER_ID_PREFIX, "paper id")
        / f"{require_internal_id(review_id, REVIEW_ID_PREFIX, 'review id')}.md"
    )


def comparison_note_path(comparison_notes_dir: Path, comparison_id: str) -> Path:
    """output/comparisons/<comparison id>.md. Raises UnsafeOutputPath if the id is not an internal id."""
    return comparison_notes_dir / f"{require_internal_id(comparison_id, COMPARISON_ID_PREFIX, 'comparison id')}.md"


def daily_report_path(daily_reports_dir: Path, report_date: str) -> Path:
    """output/daily/<YYYY-MM-DD>.md. Raises UnsafeOutputPath if the date is not in that form."""
    if not isinstance(report_date, str) or REPORT_DATE_PATTERN.fullmatch(report_date) is None:
        raise UnsafeOutputPath(f"report date {str(report_date)[:40]!r} is not a date (YYYY-MM-DD)")
    return daily_reports_dir / f"{report_date}.md"


def paper_note_link_from_sibling_dir(paper_id: str | None, review_id: str | None) -> str:
    """The link to a paper note from a report or another note ("../papers/<paper id>/<review id>.md")."""
    if not (is_internal_id(paper_id, PAPER_ID_PREFIX) and is_internal_id(review_id, REVIEW_ID_PREFIX)):
        return LINK_TO_NOTHING
    return f"../papers/{paper_id}/{review_id}.md"


def comparison_note_link_from_sibling_dir(comparison_id: str) -> str:
    """The link to a comparison note from a report ("../comparisons/<comparison id>.md")."""
    if not is_internal_id(comparison_id, COMPARISON_ID_PREFIX):
        return LINK_TO_NOTHING
    return f"../comparisons/{comparison_id}.md"
