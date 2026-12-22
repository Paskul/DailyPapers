"""Two readings of the same papers, laid out for a person to judge: the whole text in one call, or section by section.

Pure: paperwatch.app.reading_evaluation makes the readings. This module says what is kept of a reading, adds up its
calls, and writes the Markdown file. The two readings of a paper are called A and B in an order drawn from the paper's
id, and everything that gives the order away (calls, minutes, which was which) stands at the end of the file. Paper and
model text is escaped (security/markdown_safety.py).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from paperwatch.core.plurals import count_noun
from paperwatch.rendering.notes import render_source_links
from paperwatch.roles.reviewer import READING_MODE_PASSAGES, READING_MODE_SECTION_NOTES
from paperwatch.security.markdown_safety import escape_untrusted_inline_text
from paperwatch.storage.evaluation_queries import ReadingCall

DROPPED_ITEMS_PATTERN = re.compile(r"dropped (\d+) of \d+ items?\b")  # AnswerSalvage.describe, roles/answer_salvage.py
KEPT_ITEM_FIELDS = ("results", "limitations", "assumptions", "reviewer_inferences")


class ReadingWay(StrEnum):
    """How a paper's full text is read. The values are the reading modes that a stored review records."""

    ONE_CALL = READING_MODE_PASSAGES
    BY_SECTION = READING_MODE_SECTION_NOTES

    @property
    def label(self) -> str:
        return "one call" if self is ReadingWay.ONE_CALL else "section by section"


@dataclass(frozen=True)
class MeasuredReading:
    """One reading as the comparison keeps it: what a person judges, by heading, and what it cost."""

    parts: dict[str, list[str]]
    model_identity: str
    is_stored: bool  # made earlier by this home's worker, not for the comparison
    minutes: float
    prompt_tokens: int
    answer_tokens: int
    calls: int
    items_kept: int
    items_dropped: int


@dataclass(frozen=True)
class ComparedPaper:
    paper_id: str
    title: str
    sources: list[tuple[str, str]]  # (provider, identifier), for the links to the paper
    text_characters: int
    readings: dict[ReadingWay, MeasuredReading]  # one of each way, or none when a reading failed
    failure: str | None = None  # which way failed, and why


def measure_reading(
    review_content: dict[str, Any],
    calls: Sequence[ReadingCall],
    page_by_passage_id: Mapping[str, int | None],
    model_identity: str,
    *,
    is_stored: bool,
) -> MeasuredReading:
    method = review_content["method"]
    return MeasuredReading(
        parts={
            "Summary": [review_content["one_sentence_summary"]],
            "Method": [
                method["statement"] + ("" if method["evidence_status"] == "supported" else " (not well supported)")
            ],
            "Results": [_describe_result(result, page_by_passage_id) for result in review_content["results"]],
            "Limitations": [
                f"{limitation['statement']} ({'authors' if limitation['stated_by'] == 'authors' else 'inferred'})"
                for limitation in review_content["limitations"]
            ],
        },
        model_identity=model_identity,
        is_stored=is_stored,
        minutes=sum(call.model_seconds for call in calls) / 60.0,
        prompt_tokens=sum(call.prompt_tokens for call in calls),
        answer_tokens=sum(call.answer_tokens for call in calls),
        calls=len(calls),
        items_kept=sum(len(review_content[field_name]) for field_name in KEPT_ITEM_FIELDS),
        items_dropped=sum(
            int(dropped.group(1))
            for call in calls
            if call.outcome == "ok" and (dropped := DROPPED_ITEMS_PATTERN.search(call.note or ""))
        ),
    )


def _describe_result(result: dict[str, Any], page_by_passage_id: Mapping[str, int | None]) -> str:
    page_number = page_by_passage_id.get(result["passage_id"])
    return (
        str(result["claim"])
        + (f" Conditions: {result['conditions']}" if result["conditions"] else "")
        + (f" (p. {page_number})" if page_number is not None else "")
    )


def compared_papers_from_json(records: list[dict[str, Any]]) -> list[ComparedPaper]:
    """What `dataclasses.asdict` made of the papers, read back. Anything else raises KeyError, TypeError, ValueError or
    AttributeError."""
    return [
        ComparedPaper(
            **{
                **record,
                "sources": [(provider, identifier) for provider, identifier in record["sources"]],
                "readings": {
                    ReadingWay(way): MeasuredReading(**reading) for way, reading in record["readings"].items()
                },
            }
        )
        for record in records
    ]


def reading_order(paper_id: str) -> tuple[ReadingWay, ReadingWay]:
    """Which way is A and which is B: always the same for a paper, and nothing in the file lets a reader guess it."""
    one_call_first = hashlib.sha256(f"reading A of {paper_id}".encode()).digest()[0] % 2 == 0
    ways = (ReadingWay.ONE_CALL, ReadingWay.BY_SECTION)
    return ways if one_call_first else (ways[1], ways[0])


def render_reading_comparison(papers: Sequence[ComparedPaper], planned_count: int, setting_to_change: str) -> str:
    """The whole Markdown file. `setting_to_change` is its last line once there is a pair to judge."""
    pairs = [paper for paper in papers if paper.failure is None]
    lines = [
        "# One call or section by section?",
        "",
        (
            f"{count_noun(len(pairs), 'paper')}, each read twice from the same text: the whole text in one call, and "
            "section by section. A and B change places from paper to paper. Decide for each paper which reading you would "
            "rather have: is it right, does it name the result that matters, does it say what limits it? What each way "
            "cost and which one was A stands at the end."
        ),
        "",
    ]
    if len(papers) < planned_count:
        lines += [
            (
                f"> {len(papers)} of {planned_count} papers so far. This file is written again after each paper, so keep "
                "your notes elsewhere until all are done. Once it was edited, it is left alone."
            ),
            "",
        ]
    for number, paper in enumerate(pairs, start=1):
        lines += [
            f"## {number}. {escape_untrusted_inline_text(paper.title)}",
            "",
            render_source_links(paper.sources),
            "",
        ]
        reading_a, reading_b = (paper.readings[way] for way in reading_order(paper.paper_id))
        for heading in reading_a.parts:
            lines += [f"### {heading}", ""]
            for letter, reading in (("A", reading_a), ("B", reading_b)):
                items = [f"- {escape_untrusted_inline_text(item)}" for item in reading.parts[heading]]
                lines += [f"**{letter}**", "", *(items or ["- None."]), ""]
    if papers:
        lines += _render_costs_and_key(papers, pairs)
    if pairs:
        lines += [setting_to_change, ""]
    return "\n".join(lines)


def _render_costs_and_key(papers: Sequence[ComparedPaper], pairs: Sequence[ComparedPaper]) -> list[str]:
    lines = ["---", "", "## What each way cost", "", "Judge the papers before you read on.", ""]
    lines += [
        "| Paper | Way | Minutes | Prompt tokens | Answer tokens | Calls | Items kept | Items dropped |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    groups = [(str(number), [paper]) for number, paper in enumerate(pairs, start=1)] + [("all", list(pairs))]
    for name, group in groups:
        for way in ReadingWay:
            readings = [paper.readings[way] for paper in group]
            stored_mark = " (stored)" if len(readings) == 1 and readings[0].is_stored else ""
            lines.append(
                f"| {name} | {way.label}{stored_mark} | {sum(reading.minutes for reading in readings):.1f} "
                f"| {sum(reading.prompt_tokens for reading in readings):,} "
                f"| {sum(reading.answer_tokens for reading in readings):,} "
                f"| {sum(reading.calls for reading in readings)} | {sum(reading.items_kept for reading in readings)} "
                f"| {sum(reading.items_dropped for reading in readings)} |"
            )
    models = sorted({reading.model_identity for paper in pairs for reading in paper.readings.values()})
    lines += [
        "",
        "Minutes are the model's time, without waiting for a turn where the server reports its own timings. Calls include "
        "rejected answers and their repairs. Items kept are the results, limitations, assumptions and inferences of the "
        "finished reading; items dropped failed the evidence check in an accepted answer, section notes included. "
        "(stored): the reading this home had already made, with what it cost then. The reviewer's model: "
        + (", ".join(escape_untrusted_inline_text(model) for model in models) or "none")
        + ".",
        "",
    ]
    failed_papers = [paper for paper in papers if paper.failure is not None]
    if failed_papers:
        lines += ["Not compared, because a reading failed:", ""]
        lines += [
            f"- {escape_untrusted_inline_text(paper.title)}: {escape_untrusted_inline_text(paper.failure)}"
            for paper in failed_papers
        ]
        lines.append("")
    lines += ["## Which was which", "", "| Paper | A | B |", "| --- | --- | --- |"]
    for number, paper in enumerate(pairs, start=1):
        way_a, way_b = reading_order(paper.paper_id)
        lines.append(f"| {number} | {way_a.label} | {way_b.label} |")
    return [*lines, ""]
