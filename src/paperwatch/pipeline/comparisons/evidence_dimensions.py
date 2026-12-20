"""Which evidence dimensions two reviews share, decided by plain word overlap (no model call, no embedding).

Queue a comparison when two reviews "have comparable assumptions, guarantees, or evaluation settings".
For each dimension the content words of both reviews are compared:
    assumptions          the supported assumption statements
    guarantees           the authors' result claims (what is shown or guaranteed)
    evaluation_setting   the supported evaluation-setting statement plus the conditions of each result
A dimension is shared when the two word sets overlap in at least MINIMUM_SHARED_WORDS words and in at least
MINIMUM_OVERLAP_COEFFICIENT of the smaller set. Statements marked insufficient evidence do not count, so an abstract
that says nothing about the setting cannot look comparable. The count orders comparison jobs (class 4) and the
comparison role is told which dimensions matched; the role itself judges whether the conditions are truly comparable.
"""

from __future__ import annotations

from typing import Any

from paperwatch.core.text_normalization import content_words

DIMENSION_ASSUMPTIONS = "assumptions"
DIMENSION_GUARANTEES = "guarantees"
DIMENSION_EVALUATION_SETTING = "evaluation_setting"
EVIDENCE_DIMENSIONS = (DIMENSION_ASSUMPTIONS, DIMENSION_GUARANTEES, DIMENSION_EVALUATION_SETTING)
MINIMUM_SHARED_WORDS = 2
MINIMUM_OVERLAP_COEFFICIENT = 0.3
SUPPORTED_EVIDENCE_STATUS = "supported"


def _supported_statement(statement: Any) -> str:
    if isinstance(statement, dict) and statement.get("evidence_status") == SUPPORTED_EVIDENCE_STATUS:
        return str(statement.get("statement", ""))
    return ""


def evidence_dimension_words(review_content: dict[str, Any]) -> dict[str, set[str]]:
    """Content words per dimension of one validated evidence review."""
    results = [finding for finding in review_content.get("results", []) if isinstance(finding, dict)]
    return {
        DIMENSION_ASSUMPTIONS: content_words(
            " ".join(_supported_statement(statement) for statement in review_content.get("assumptions", []))
        ),
        DIMENSION_GUARANTEES: content_words(" ".join(str(finding.get("claim", "")) for finding in results)),
        DIMENSION_EVALUATION_SETTING: content_words(
            _supported_statement(review_content.get("evaluation_setting"))
            + " "
            + " ".join(str(finding.get("conditions", "")) for finding in results)
        ),
    }


def shared_evidence_dimensions(review_content_a: dict[str, Any], review_content_b: dict[str, Any]) -> list[str]:
    words_a, words_b = evidence_dimension_words(review_content_a), evidence_dimension_words(review_content_b)
    shared = []
    for dimension in EVIDENCE_DIMENSIONS:
        common_words = words_a[dimension] & words_b[dimension]
        smaller_size = min(len(words_a[dimension]), len(words_b[dimension]))
        if (
            smaller_size
            and len(common_words) >= MINIMUM_SHARED_WORDS
            and len(common_words) / smaller_size >= MINIMUM_OVERLAP_COEFFICIENT
        ):
            shared.append(dimension)
    return shared
