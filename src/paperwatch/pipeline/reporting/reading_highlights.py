"""The one main result and the one limitation a reading leads with, for the daily report and the dashboard's report
page. Both are the reviewer's own first entries ("the most important first", roles/reviewer.py); no model is asked.
Every text is untrusted model output: the caller escapes it for where it shows it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MainResult:
    claim: str
    conditions: str  # "" when the reading names none
    passage_ids: tuple[str, ...]  # the quoted passage, then those that state its numbers


@dataclass(frozen=True)
class Limitation:
    statement: str
    inferred_by_reviewer: bool  # True when the authors did not state it
    passage_ids: tuple[str, ...]


def _first_entry(review_content: dict[str, Any], field_name: str, text_key: str) -> dict[str, Any] | None:
    for entry in review_content.get(field_name) or []:
        if isinstance(entry, dict) and str(entry.get(text_key) or "").strip():
            return entry
    return None


def _passage_ids(*passage_ids: object) -> tuple[str, ...]:
    return tuple(dict.fromkeys(passage_id for passage_id in passage_ids if isinstance(passage_id, str) and passage_id))


def main_result(review_content: dict[str, Any]) -> MainResult | None:
    result = _first_entry(review_content, "results", "claim")
    if result is None:
        return None
    return MainResult(
        str(result["claim"]),
        str(result.get("conditions") or "").strip(),
        _passage_ids(result.get("passage_id"), *(result.get("number_passage_ids") or [])),
    )


def limitation(review_content: dict[str, Any]) -> Limitation | None:
    entry = _first_entry(review_content, "limitations", "statement")
    if entry is None:
        return None
    return Limitation(
        str(entry["statement"]),
        entry.get("stated_by") != "authors",
        _passage_ids(*(entry.get("supporting_passage_ids") or [])),
    )
