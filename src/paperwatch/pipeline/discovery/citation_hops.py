"""Which reviewed papers get their references followed, and how far each paper is from a screened paper.

Hop depth ("start with two citation hops"):
    0   a paper promoted by screening (or directly by the operator)
    n   a paper read because the research role chose it from the references of a hop n-1 paper
A paper's depth is the smallest depth under which it was admitted. References of a paper at depth max_citation_hops
are never followed, so following references always ends. A paper reached twice is read once (the reading job is
unique per input), and a paper that is already reviewed or queued is never admitted again, which also ends cycles
such as two papers that cite each other.

A reviewed paper is followed only if its latest review rated question_fit >= references.minimum_parent_question_fit
for at least one topic (the same "addresses part of the question" bar as comparison anchors), it is not withdrawn, and its references were not fetched before.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from paperwatch.config import ReferenceSettings
from paperwatch.storage.discovery_references import (
    load_latest_reviews_of_unwithdrawn_papers,
    load_paper_ids_with_finished_reference_fetch,
    load_promotion_reason_of_paper,
    load_reference_fetch_attempts,
    load_smallest_admitted_hop_depth,
)
from paperwatch.storage.reviews import best_question_fit_and_priority, load_latest_topic_assessments

PROMOTION_REASON_REFERENCE = "reference"
MAXIMUM_REFERENCE_FETCH_ATTEMPTS = 3
FETCH_STATUSES_THAT_ARE_FINAL = ("fetched", "no_provider_record")


@dataclass(frozen=True)
class ReviewedPaperToFollow:
    paper_id: str
    review_id: str
    citation_hop_depth: int
    best_question_fit: int
    best_reading_priority: float  # 0-100


def citation_hop_depth_of_paper(connection: sqlite3.Connection, paper_id: str) -> int:
    promotion_reason = load_promotion_reason_of_paper(connection, paper_id)
    if promotion_reason is not None and promotion_reason != PROMOTION_REASON_REFERENCE:
        return 0
    return load_smallest_admitted_hop_depth(connection, paper_id) or 0


def describe_followable_review(
    connection: sqlite3.Connection, reference_settings: ReferenceSettings, paper_id: str, review_id: str
) -> ReviewedPaperToFollow | None:
    """The review as a parent whose references may be followed, or None if it does not qualify."""
    best_question_fit, best_priority = best_question_fit_and_priority(
        load_latest_topic_assessments(connection, review_id)
    )
    if best_question_fit < reference_settings.minimum_parent_question_fit:
        return None
    hop_depth = citation_hop_depth_of_paper(connection, paper_id)
    if hop_depth >= reference_settings.max_citation_hops:
        return None
    return ReviewedPaperToFollow(paper_id, review_id, hop_depth, best_question_fit, best_priority)


def find_reviewed_papers_to_follow(
    connection: sqlite3.Connection, reference_settings: ReferenceSettings, limit: int
) -> list[ReviewedPaperToFollow]:
    """Reviewed papers whose references have not been fetched yet (a blocked fetch is retried a few times), the
    highest reading priority first; among equal priorities the papers with fewer failed attempts go first, so a paper
    whose fetch keeps failing does not stay ahead of the others until it is given up."""
    finished_or_given_up = load_paper_ids_with_finished_reference_fetch(
        connection, FETCH_STATUSES_THAT_ARE_FINAL, MAXIMUM_REFERENCE_FETCH_ATTEMPTS
    )
    followable = []
    for latest_review in load_latest_reviews_of_unwithdrawn_papers(connection):
        if latest_review.paper_id in finished_or_given_up:
            continue
        parent = describe_followable_review(
            connection, reference_settings, latest_review.paper_id, latest_review.review_id
        )
        if parent is not None:
            followable.append(parent)
    attempts_by_paper = load_reference_fetch_attempts(connection)
    followable.sort(
        key=lambda parent: (-parent.best_reading_priority, attempts_by_paper.get(parent.paper_id, 0), parent.paper_id)
    )
    return followable[:limit]
