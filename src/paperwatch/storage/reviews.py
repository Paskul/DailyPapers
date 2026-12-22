"""Persist completed readings and their topic assessments; load them for notes and reports.

A review row is the immutable reading (what was read, by which model and prompt, with which coverage, and the
reading record: sections read and not read, why coverage is partial, parser recovery). The passages it cites are
copied into review_evidence_passages, so the evidence survives when the source cache is pruned.
Topic assessments live in their own table, keyed by review, topic, and the topic-profile hash, so a changed question
or seed set can get a new assessment while the reading itself is reused.
Call the write helpers inside the job's lease-checked finish transaction
(paperwatch.pipeline.reading.review_records turns a completed reading into these rows).
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field, fields
from typing import Any

from paperwatch.core.identifiers import REVIEW_ID_PREFIX, new_internal_id
from paperwatch.core.reading_priority import question_fit_from_stored_assessment


@dataclass(frozen=True)
class TopicAssessment:
    topic_id: str
    topic_key: str  # the user's name of the topic, for display
    topic_score: int
    score_scale: str
    rationale: str
    topic_profile_sha256: str
    assessment_record: dict[str, Any] = field(default_factory=dict)  # ratings, explanations, anchors, scoring
    reassessment: bool = False  # made later for this saved reading, against a new or changed topic

    @property
    def priority_score_out_of_100(self) -> float:
        """The 0-100 reading priority, as a float for ordering."""
        return float(self.topic_score)

    @property
    def question_fit(self) -> int:
        """The applied 0-4 question_fit rating."""
        return question_fit_from_stored_assessment(self.assessment_record)


@dataclass(frozen=True)
class EvidencePassage:
    passage_id: str
    page_number: int | None
    section_title: str
    passage_text: str

    @property
    def location_label(self) -> str:
        return (f"p. {self.page_number}, " if self.page_number is not None else "") + self.section_title


@dataclass(frozen=True)
class NewReview:
    """One completed reading as the reviews table stores it."""

    paper_id: str
    job_id: str
    review_input_key: str
    coverage: str
    review_content: dict[str, Any]
    role_name: str
    prompt_version: str
    model_identity: str
    backend_build: str
    edition_id: str
    source_text_sha256: str
    reading_generation: str
    reading_record: dict[str, Any]


def insert_review(
    connection: sqlite3.Connection, new_review: NewReview, cited_passages: list[EvidencePassage], completed_at: str
) -> tuple[str, bool]:
    """Insert the reading once, with the passages it cites. Returns (the review id that now holds this input, whether
    this call inserted it). UNIQUE(paper_id, review_input_key) keeps the first accepted review if the same input was
    somehow read twice."""
    new_review_id = new_internal_id(REVIEW_ID_PREFIX)
    insert_cursor = connection.execute(
        """INSERT INTO reviews (review_id, paper_id, job_id, review_input_key, coverage, review_json,
               role_name, prompt_version, model_identity, backend_build, completed_at, edition_id,
               source_text_sha256, reading_generation, reading_record_json)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING""",
        (
            new_review_id,
            new_review.paper_id,
            new_review.job_id,
            new_review.review_input_key,
            new_review.coverage,
            json.dumps(new_review.review_content, ensure_ascii=False),
            new_review.role_name,
            new_review.prompt_version,
            new_review.model_identity,
            new_review.backend_build,
            completed_at,
            new_review.edition_id,
            new_review.source_text_sha256,
            new_review.reading_generation,
            json.dumps(new_review.reading_record, ensure_ascii=False),
        ),
    )
    if insert_cursor.rowcount != 1:
        existing_review_id = connection.execute(
            "SELECT review_id FROM reviews WHERE paper_id = ? AND review_input_key = ?",
            (new_review.paper_id, new_review.review_input_key),
        ).fetchone()["review_id"]
        return str(existing_review_id), False
    connection.executemany(
        """INSERT OR IGNORE INTO review_evidence_passages (review_id, passage_id, page_number, section_title,
               passage_text) VALUES (?, ?, ?, ?, ?)""",
        [
            (new_review_id, passage.passage_id, passage.page_number, passage.section_title, passage.passage_text)
            for passage in cited_passages
        ],
    )
    return new_review_id, True


def insert_topic_assessment(
    connection: sqlite3.Connection,
    *,
    review_id: str,
    topic_id: str,
    topic_score: int,
    score_scale: str,
    assessment: dict[str, Any],
    role_name: str,
    prompt_version: str,
    assessed_at: str,
    topic_profile_sha256: str,
    topic_relevance_sha256: str,
    reassessment: bool = False,
) -> bool:
    """One assessment per (review, topic, topic profile). Returns False if that exact assessment already exists.
    `reassessment` marks one made later for a saved reading (a new or changed topic), not during the reading."""
    insert_cursor = connection.execute(
        """INSERT INTO review_topic_assessments (review_id, topic_id, topic_profile_sha256, topic_relevance_sha256,
               reassessment, topic_score, score_scale, assessment_json, role_name, prompt_version, assessed_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING""",
        (
            review_id,
            topic_id,
            topic_profile_sha256,
            topic_relevance_sha256,
            int(reassessment),
            topic_score,
            score_scale,
            json.dumps(assessment, ensure_ascii=False),
            role_name,
            prompt_version,
            assessed_at,
        ),
    )
    return insert_cursor.rowcount == 1


def load_latest_topic_assessments(
    connection: sqlite3.Connection, review_id: str, *, assessed_no_later_than: str | None = None
) -> list[TopicAssessment]:
    """The newest assessment per topic for one review, ordered by topic id (deterministic rendering).

    `assessed_no_later_than` (a stored UTC timestamp) ignores assessments made after a report's cutoff,
    so a frozen report selection never depends on later re-assessments."""
    latest_allowed_time = assessed_no_later_than or "9999"
    assessment_rows = connection.execute(
        """SELECT assessment.*, topic.topic_key FROM review_topic_assessments AS assessment
           JOIN topics AS topic ON topic.topic_id = assessment.topic_id
           WHERE assessment.review_id = ? AND assessment.assessed_at <= ?
             AND assessment.assessed_at = (SELECT MAX(newer.assessed_at) FROM review_topic_assessments AS newer
                                           WHERE newer.review_id = assessment.review_id
                                             AND newer.topic_id = assessment.topic_id
                                             AND newer.assessed_at <= ?)
           ORDER BY topic.topic_key, assessment.topic_id, assessment.topic_profile_sha256""",
        (review_id, latest_allowed_time, latest_allowed_time),
    ).fetchall()
    latest_by_topic: dict[str, TopicAssessment] = {}
    for assessment_row in assessment_rows:
        assessment_record = json.loads(assessment_row["assessment_json"])
        latest_by_topic.setdefault(
            assessment_row["topic_id"],
            TopicAssessment(
                topic_id=assessment_row["topic_id"],
                topic_key=assessment_row["topic_key"],
                topic_score=assessment_row["topic_score"],
                score_scale=assessment_row["score_scale"],
                rationale=assessment_record.get("rationale", ""),
                topic_profile_sha256=assessment_row["topic_profile_sha256"],
                assessment_record=assessment_record,
                reassessment=bool(assessment_row["reassessment"]),
            ),
        )
    return list(latest_by_topic.values())


@dataclass(frozen=True)
class ComparedReviewSummary:
    """What a comparison note shows about one of the two compared reviews."""

    review_id: str
    paper_id: str
    coverage: str
    title: str
    first_published_date: str | None


@dataclass(frozen=True)
class StoredReview:
    """One row of `reviews`: a validated review, immutable once written."""

    review_id: str
    paper_id: str
    edition_id: str
    job_id: str | None
    review_input_key: str
    source_text_sha256: str
    reading_generation: str
    coverage: str
    review_json: str
    reading_record_json: str
    role_name: str
    prompt_version: str
    model_identity: str
    backend_build: str
    completed_at: str


STORED_REVIEW_COLUMNS = ", ".join(column.name for column in fields(StoredReview))


def load_review(connection: sqlite3.Connection, review_id: str) -> StoredReview:
    review_row = connection.execute(
        f"SELECT {STORED_REVIEW_COLUMNS} FROM reviews WHERE review_id = ?",  # noqa: S608  # column names from code
        (review_id,),
    ).fetchone()
    if review_row is None:
        raise LookupError(f"review {review_id} not found")
    return StoredReview(*review_row)


@dataclass(frozen=True)
class ReviewedTextSource:
    """Which text a review read, and where it may still be found."""

    edition_id: str
    coverage: str
    source_text_sha256: str  # the fingerprint of the text the review read
    title: str
    abstract: str | None
    extracted_text_file_name: str | None  # the edition's extracted text now: check it against the fingerprint


def load_reviewed_text_source(connection: sqlite3.Connection, review_id: str) -> ReviewedTextSource:
    source_row = connection.execute(
        """SELECT review.edition_id, review.coverage, review.source_text_sha256, edition.title, edition.abstract,
                  source_text.extracted_text_file_name
           FROM reviews AS review
           JOIN paper_editions AS edition ON edition.edition_id = review.edition_id
           LEFT JOIN edition_source_texts AS source_text ON source_text.edition_id = review.edition_id
           WHERE review.review_id = ?""",
        (review_id,),
    ).fetchone()
    if source_row is None:
        raise LookupError(f"review {review_id} not found")
    return ReviewedTextSource(*source_row)


def load_compared_review_summary(connection: sqlite3.Connection, review_id: str) -> ComparedReviewSummary:
    review_row = connection.execute(
        """SELECT review.review_id, review.paper_id, review.coverage, paper.title, paper.first_published_date
           FROM reviews AS review JOIN papers AS paper ON paper.paper_id = review.paper_id
           WHERE review.review_id = ?""",
        (review_id,),
    ).fetchone()
    if review_row is None:
        raise LookupError(f"review {review_id} not found")
    return ComparedReviewSummary(
        review_id=review_row["review_id"],
        paper_id=review_row["paper_id"],
        coverage=review_row["coverage"],
        title=review_row["title"],
        first_published_date=review_row["first_published_date"],
    )


def load_review_evidence_passages(connection: sqlite3.Connection, review_id: str) -> dict[str, EvidencePassage]:
    return {
        row["passage_id"]: EvidencePassage(
            row["passage_id"], row["page_number"], row["section_title"], row["passage_text"]
        )
        for row in connection.execute(
            "SELECT * FROM review_evidence_passages WHERE review_id = ? ORDER BY passage_id", (review_id,)
        )
    }


def load_latest_review_id_of_paper(connection: sqlite3.Connection, paper_id: str) -> str | None:
    """The paper's newest completed review (the one later parts build on)."""
    review_row = connection.execute(
        """SELECT review_id FROM reviews WHERE paper_id = ? ORDER BY completed_at DESC, review_id DESC LIMIT 1""",
        (paper_id,),
    ).fetchone()
    return review_row["review_id"] if review_row else None


def best_question_fit_and_priority(topic_assessments: list[TopicAssessment]) -> tuple[int, float]:
    """(highest question_fit over the topics, highest reading priority 0-100); (0, 0.0) without assessments."""
    if not topic_assessments:
        return 0, 0.0
    return (
        max(assessment.question_fit for assessment in topic_assessments),
        max(assessment.priority_score_out_of_100 for assessment in topic_assessments),
    )
