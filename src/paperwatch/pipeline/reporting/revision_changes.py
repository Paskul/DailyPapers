"""Does a newer review of an already reported paper change a result, an assumption, or a conclusion?

"Include a previously reported paper again only for a revision that changes a result, assumption, or conclusion."
The selection is frozen before the writer runs, so this is decided by a deterministic rule, without a model call. A
newer review read from the SAME text as the reported one (a plain re-read) never qualifies. Otherwise the rule
depends on what the newer review read:

  * a newer version of the paper (another edition): the paper itself may have changed, so the newer review is an
    UPDATE when at least one of these changed:
        numeric_results     a result states a number that the other version's text does not state
        assumptions         a supported assumption appears or disappears (word overlap, see ASSUMPTION_MATCH_OVERLAP),
                            and the other version's text does not hold the passages it rests on
        evidence_verdict    the reviewer's overall "insufficient evidence" verdict flipped
        reading_priority    the best topic score moved by at least READING_PRIORITY_CHANGE_FOR_UPDATE points
    Two readings of one text pick other results and word their assumptions differently, so the first two compare each
    reading with the TEXT of the other version, never the two readings with each other. Without both texts (a cached
    text is gone, or one reading saw only the abstract) nothing is said about them. One version may have been read
    from its PDF, whose text prints 10^6 as 106, and the other from arXiv's HTML version, which keeps the mark: that
    is no change.
  * the same version read from other text (usually the full text after the abstract): the paper did not change, and
    two independent readings almost never state the same set of numbers or word their assumptions alike, so those
    differences would announce changes the paper never made. Only a flipped evidence verdict or a reading priority
    that moved by at least the threshold counts, and the report says the paper is "now read in full" (or in part)
    with what changed, never that numbers changed.

The descriptions are written here, by the host, from validated fields (numbers were checked against the cited
passages when each review was saved). The rule cannot see a change that is purely verbal; the report links both
notes so the reader can check.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from itertools import pairwise
from typing import Any

from paperwatch.core.text_normalization import content_words
from paperwatch.roles.evidence_checks import (
    find_numbers_backed_by_passage,
    find_numbers_needing_evidence,
    number_is_backed,
    number_value_text,
)
from paperwatch.roles.quotation_matching import QuotableText

READING_PRIORITY_CHANGE_FOR_UPDATE = 10  # points on the 0-100 scale
ASSUMPTION_MATCH_OVERLAP = 0.5  # shared words / words of the smaller statement, for "the same assumption"
ASSUMPTION_MATCH_MINIMUM_SHARED_WORDS = 2
MAXIMUM_LISTED_NUMBERS = 6
# A sentence of the other version is the same statement, reworded, when it holds this share of a quotation's words and
# at least this many of them.
REWORDED_SENTENCE_WORD_SHARE = 0.6
REWORDED_SENTENCE_MINIMUM_SHARED_WORDS = 3
# A passage stands in the other version when at least this share of its sentences does.
UNCHANGED_PASSAGE_SENTENCE_SHARE = 0.5
SENTENCE_BREAK_PATTERN = re.compile(r"(?<=[.!?])\s+|\n\s*\n|\f")
SCRIPT_MARK_PATTERN = re.compile(r"[\^_](?:\{([^{}]*)\}|(?=[\w+−-]))")  # "10^{-4}", "10^6", "x_i"
GENERATION_SUFFIX_MARKER = ":generation:"


COVERAGE_FULL_TEXT = "full_text"
COVERAGE_ABSTRACT_ONLY = "abstract_only"
READ_IN_FULL_CHANGE_KIND = "read_in_full"  # the first change of a same-version update: says what was read


@dataclass(frozen=True)
class RevisionChange:
    change_kind: str  # read_in_full | numeric_results | assumptions | evidence_verdict | reading_priority
    description: str  # host-written; numbers in it come from validated review fields

    def to_record(self) -> dict[str, str]:
        return {"change_kind": self.change_kind, "description": self.description}

    @classmethod
    def from_record(cls, record: dict[str, str]) -> RevisionChange:
        return cls(record["change_kind"], record["description"])


@dataclass(frozen=True)
class ReviewedVersion:
    """What the rule compares about one review."""

    review_content: dict[str, Any]
    text_fingerprint: str  # the normalized source-text hash the review read
    best_reading_priority: int | None
    edition_id: str  # the version of the paper the review read
    coverage: str  # full_text | partial_text | abstract_only
    text: str | None = None  # the text the review read; None: not available any more
    cited_passages: Mapping[str, str] = field(default_factory=dict)  # passage id -> text, of the passages it cites


def text_fingerprint_of_review(source_text_sha256: str | None, review_input_key: str) -> str:
    """The source-text hash; older rows without it fall back to the input key minus its reading generation."""
    return source_text_sha256 or review_input_key.split(GENERATION_SUFFIX_MARKER)[0]


def describe_material_revision_changes(reported: ReviewedVersion, newer: ReviewedVersion) -> list[RevisionChange]:
    """The changes that make `newer` an update of the `reported` review; an empty list means "not an update"."""
    if reported.text_fingerprint == newer.text_fingerprint:
        return []
    if reported.edition_id == newer.edition_id:
        return _changes_of_the_same_version_read_again(reported, newer)
    changes = _text_changes_between_versions(reported, newer)
    return changes + _verdict_and_priority_changes(reported, newer)


def _text_changes_between_versions(reported: ReviewedVersion, newer: ReviewedVersion) -> list[RevisionChange]:
    """What the results and assumptions say that the other version's text does not (see the module doc)."""
    if reported.text is None or newer.text is None:
        return []
    if (reported.coverage == COVERAGE_ABSTRACT_ONLY) != (newer.coverage == COVERAGE_ABSTRACT_ONLY):
        return []  # an abstract states few of a paper's numbers, so its silence means nothing
    changes: list[RevisionChange] = []
    reported_text, newer_text = _VersionText(reported.text), _VersionText(newer.text)
    added = _result_numbers_missing_in(reported_text, newer.review_content)
    removed = _result_numbers_missing_in(newer_text, reported.review_content)
    if added or removed:
        changes.append(
            RevisionChange(
                "numeric_results",
                "numbers in the reported results changed"
                + (f"; now also {', '.join(added[:MAXIMUM_LISTED_NUMBERS])}" if added else "")
                + (f"; no longer {', '.join(removed[:MAXIMUM_LISTED_NUMBERS])}" if removed else ""),
            )
        )
    appeared = _count_assumptions_missing_in(reported_text, newer, reported)
    disappeared = _count_assumptions_missing_in(newer_text, reported, newer)
    if appeared or disappeared:
        changes.append(
            RevisionChange(
                "assumptions", f"supported assumptions changed: {appeared} new, {disappeared} no longer stated"
            )
        )
    return changes


def _changes_of_the_same_version_read_again(reported: ReviewedVersion, newer: ReviewedVersion) -> list[RevisionChange]:
    """The same edition read from other text: only the verdict and the priority count (see the module doc)."""
    changes = _verdict_and_priority_changes(reported, newer)
    if not changes:
        return []
    if newer.coverage == COVERAGE_FULL_TEXT:
        what_was_read = "now read in full"
    elif newer.coverage != COVERAGE_ABSTRACT_ONLY and reported.coverage == COVERAGE_ABSTRACT_ONLY:
        what_was_read = "now read from its full text, in part"
    else:
        what_was_read = "the same version read again from other text"
    return [RevisionChange(READ_IN_FULL_CHANGE_KIND, what_was_read), *changes]


def _verdict_and_priority_changes(reported: ReviewedVersion, newer: ReviewedVersion) -> list[RevisionChange]:
    changes: list[RevisionChange] = []
    reported_insufficient = bool(reported.review_content.get("insufficient_evidence"))
    newer_insufficient = bool(newer.review_content.get("insufficient_evidence"))
    if reported_insufficient != newer_insufficient:
        changes.append(
            RevisionChange(
                "evidence_verdict",
                "the reviewer now finds the evidence "
                + ("insufficient" if newer_insufficient else "sufficient for a review"),
            )
        )
    if (
        reported.best_reading_priority is not None
        and newer.best_reading_priority is not None
        and abs(newer.best_reading_priority - reported.best_reading_priority) >= READING_PRIORITY_CHANGE_FOR_UPDATE
    ):
        changes.append(
            RevisionChange(
                "reading_priority",
                f"reading priority moved from {reported.best_reading_priority} to {newer.best_reading_priority}/100",
            )
        )
    return changes


class _VersionText:
    """One version's text, prepared for the question "does this version say that too?"."""

    def __init__(self, text: str) -> None:
        self._text = text

    @cached_property
    def _quotable_texts(self) -> list[QuotableText]:
        return [QuotableText(form) for form in {self._text, _as_a_pdf_prints_it(self._text)}]

    @cached_property
    def _letters_and_digits(self) -> str:
        return _letters_and_digits(self._text)

    @cached_property
    def _stated_numbers(self) -> set[str]:
        return _numbers_stated_in(self._text)

    @cached_property
    def _windows(self) -> list[tuple[str, set[str]]]:
        """Each sentence, and each pair of neighbours (a quotation may run over a sentence end), with its words."""
        sentences = split_into_sentences(self._text)
        windows = sentences + [f"{first} {second}" for first, second in pairwise(sentences)]
        return [(window, content_words(window)) for window in windows]

    def quotes(self, excerpt: str) -> bool:
        return any(quotable_text.holds(excerpt) for quotable_text in self._quotable_texts)

    def states_number(self, number: str) -> bool:
        return number_is_backed(number, self._stated_numbers)

    def numbers_missing_from_the_reworded_quotation(self, excerpt: str) -> list[str]:
        """The quotation's numbers that no sentence saying the same here states. When no sentence says the same,
        those this text states nowhere."""
        numbers = find_numbers_needing_evidence(excerpt)
        if not numbers:
            return []
        excerpt_words = content_words(excerpt)
        shared_words_needed = max(
            REWORDED_SENTENCE_MINIMUM_SHARED_WORDS, REWORDED_SENTENCE_WORD_SHARE * len(excerpt_words)
        )
        same_statements = [
            window for window, words in self._windows if len(excerpt_words & words) >= shared_words_needed
        ]
        if not same_statements:
            return [number for number in numbers if not self.states_number(number)]
        numbers_there = set().union(*map(_numbers_stated_in, same_statements))
        return [number for number in numbers if not number_is_backed(number, numbers_there)]

    def holds_passage(self, passage_text: str) -> bool:
        sentences = [form for form in map(_letters_and_digits, split_into_sentences(passage_text)) if form]
        found = sum(1 for sentence in sentences if sentence in self._letters_and_digits)
        return bool(sentences) and found >= UNCHANGED_PASSAGE_SENTENCE_SHARE * len(sentences)


def split_into_sentences(text: str) -> list[str]:
    """Sentences as far as punctuation and paragraph or page breaks tell them; good enough to compare two versions."""
    return [" ".join(sentence.split()) for sentence in SENTENCE_BREAK_PATTERN.split(text) if sentence.strip()]


def _as_a_pdf_prints_it(text: str) -> str:
    """`text` with raised and lowered digits and letters on the line, as the text of a PDF has them."""
    return SCRIPT_MARK_PATTERN.sub(lambda script: script[1] or "", text)


def _numbers_stated_in(text: str) -> set[str]:
    """The numbers `text` states, in both forms: "10^6" also counts as the 106 of a PDF's text."""
    return set().union(*map(find_numbers_backed_by_passage, {text, _as_a_pdf_prints_it(text)}))


def _letters_and_digits(text: str) -> str:
    """`text` without spacing, signs and accents, which two extractions of one sentence may print differently."""
    return "".join(filter(str.isalnum, unicodedata.normalize("NFKD", text).casefold()))


def _result_numbers_missing_in(other_text: _VersionText, review_content: dict[str, Any]) -> list[str]:
    """Numbers of the results that the other version does not state: in a quotation, compared with the same sentence
    there; in a claim or its conditions, with the whole text (they may come from a table)."""
    missing: set[str] = set()
    for finding in review_content.get("results", []):
        if not isinstance(finding, dict):
            continue
        excerpt = str(finding.get("excerpt", ""))
        if excerpt and not other_text.quotes(excerpt):
            missing.update(other_text.numbers_missing_from_the_reworded_quotation(excerpt))
        for field_name in ("claim", "conditions"):
            missing.update(
                number
                for number in find_numbers_needing_evidence(str(finding.get(field_name, "")))
                if not other_text.states_number(number)
            )
    return sorted({number_value_text(number) for number in missing})  # "92.4%" and "92.4" are one reported number


def _count_assumptions_missing_in(
    other_text: _VersionText, version: ReviewedVersion, other_version: ReviewedVersion
) -> int:
    """How many supported assumptions of `version` the other review does not list and the other text does not hold."""
    listed_there = [content_words(str(item["statement"])) for item in _supported_assumptions(other_version)]
    return sum(
        1
        for assumption in _supported_assumptions(version)
        if not _has_matching_statement(content_words(str(assumption["statement"])), listed_there)
        and not any(
            other_text.holds_passage(version.cited_passages[passage_id])
            for passage_id in assumption.get("supporting_passage_ids", [])
            if passage_id in version.cited_passages
        )
    )


def _supported_assumptions(version: ReviewedVersion) -> list[dict[str, Any]]:
    return [
        statement
        for statement in version.review_content.get("assumptions", [])
        if isinstance(statement, dict) and statement.get("evidence_status") == "supported" and "statement" in statement
    ]


def _has_matching_statement(words: set[str], candidates: list[set[str]]) -> bool:
    for candidate_words in candidates:
        if words == candidate_words:
            return True
        common_words = words & candidate_words
        smaller_size = min(len(words), len(candidate_words))
        if (
            smaller_size
            and len(common_words) >= min(ASSUMPTION_MATCH_MINIMUM_SHARED_WORDS, smaller_size)
            and len(common_words) / smaller_size >= ASSUMPTION_MATCH_OVERLAP
        ):
            return True
    return False
