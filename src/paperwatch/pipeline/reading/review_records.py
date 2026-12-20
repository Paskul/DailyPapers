"""Store a completed reading: the review row, the passages it cites, and its topic assessments.

Call inside the job's lease-checked finish transaction.
"""

from __future__ import annotations

import sqlite3

from paperwatch.core.clock import utc_now_timestamp
from paperwatch.core.reading_priority import SCORE_SCALE_PRIORITY_0_TO_100
from paperwatch.pipeline.reading.reading_pipeline import CompletedReading
from paperwatch.roles.reviewer import REVIEWER_ROLE_NAME
from paperwatch.roles.topic_assessor import TOPIC_ASSESSOR_ROLE_NAME
from paperwatch.storage.reviews import EvidencePassage, NewReview, insert_review, insert_topic_assessment


def store_completed_reading(
    connection: sqlite3.Connection, *, paper_id: str, job_id: str, completed_reading: CompletedReading
) -> str:
    """Insert the reading once, its cited passages, and its topic assessments. Returns the review id that now holds
    this input. If the same input was somehow read twice, the first accepted review stays and the second reading's
    assessments are not stored either."""
    packet = completed_reading.packet
    completed_at = utc_now_timestamp()
    passage_by_id = packet.passage_by_id
    cited_passages = [
        EvidencePassage(
            passage_id,
            passage_by_id[passage_id].page_number,
            passage_by_id[passage_id].section_title,
            passage_by_id[passage_id].text,
        )
        for passage_id in completed_reading.cited_passage_ids
        if passage_id in passage_by_id
    ]
    review_id, inserted = insert_review(
        connection,
        NewReview(
            paper_id=paper_id,
            job_id=job_id,
            review_input_key=packet.review_input_key,
            coverage=packet.coverage,
            review_content=completed_reading.review_content,
            role_name=REVIEWER_ROLE_NAME,
            prompt_version=completed_reading.reviewer_prompt_version,
            model_identity=completed_reading.model_identity,
            backend_build=completed_reading.backend_build,
            edition_id=packet.edition_id,
            source_text_sha256=packet.reading_input.source_text_sha256,
            reading_generation=packet.reading_input.reading_generation,
            reading_record=completed_reading.reading_record,
        ),
        cited_passages,
        completed_at,
    )
    if not inserted:
        return review_id
    for completed_assessment in completed_reading.topic_assessments:
        insert_topic_assessment(
            connection,
            review_id=review_id,
            topic_id=completed_assessment.topic_id,
            topic_score=completed_assessment.scored.reading_priority_score,
            score_scale=SCORE_SCALE_PRIORITY_0_TO_100,
            assessment=completed_assessment.to_record(),
            role_name=TOPIC_ASSESSOR_ROLE_NAME,
            prompt_version=completed_reading.topic_assessor_prompt_version,
            assessed_at=completed_at,
            topic_profile_sha256=completed_assessment.topic_profile_sha256,
            topic_relevance_sha256=completed_assessment.topic_relevance_sha256,
        )
    return review_id
