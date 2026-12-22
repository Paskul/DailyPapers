"""Decide when a paper needs a (new) reading, and queue it as one logical job.

A reading is identified by (canonical paper, normalized source-text hash, reading generation); see review_inputs.py.
The job key embeds that identity, so the queue's UNIQUE(job_key) is the final guard against a duplicate reading even
when two collectors race. Consequences:
  * a changed title, another discovery route, a topic or scoring change, a restart, or an empty queue never creates
    another reading, because none of them changes the text hash or the generation;
  * a model or prompt upgrade alone never re-enqueues the archive, because neither is part of the key;
  * a new edition with identical text is not read again; a verified text change or newly available full text gets a
    new reading, if the paper was promoted by screening (paperwatch.pipeline.screening.review_promotion);
  * an explicit operator reread gets a fresh generation id: a new logical job and, later, a separate review.
A job that failed permanently is NOT re-queued automatically for the same input; the operator can request a reread.
A job that ended without a reading (it was superseded by better text, or its input was superseded while it ran) is
queued again when its input becomes the best one again, e.g. when the full text that superseded an abstract reading
turns out to be missing at dispatch: the paper then falls back to that abstract reading.

Which input a reading uses: the extracted full text of an edition when the sandboxed extractor produced
usable text, else the abstract of the preferred edition. A paper with neither has nothing to read: a title alone is
never queued (`ReadingEnqueueOutcome.NO_TEXT_TO_READ`), whoever asks; such a paper is noted instead
(paperwatch.storage.title_only_notes), or read once a text arrives. When better text arrives while a reading is still queued
(the PDF was extracted after promotion), the new input is queued and the older queued job is retired, so the paper
is read once, on the better text.

Holding new readings for their source text: `collect` promotes papers and only then acquires their PDFs. A worker
running at the same moment would otherwise read the abstract seconds before the full text lands. So readings queued
by `collect` are held (due later) until its source-text stage releases them, at most
`collection.source_text_hold_minutes` if that stage never finishes. A paper whose text a provider could not deliver
in that run (paused, out of request budget, or the day's download budget used up) keeps its reading held for a later
run instead (`settle_readings_held_for_source_text`: a pause of a few minutes would otherwise send whole batches of
papers to be read from their abstracts), but never longer than `collection.source_text_maximum_hold_hours` after it
was queued: then the abstract is read. A promoted paper without an abstract has no reading to hold: it waits for
its full text without a job, and is noted when the text does not come (paperwatch.pipeline.fulltext.awaited_texts).
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Any

from paperwatch.core.clock import format_utc_timestamp, utc_now, utc_now_timestamp
from paperwatch.core.identifiers import READING_GENERATION_ID_PREFIX, new_internal_id
from paperwatch.core.review_inputs import (
    INITIAL_READING_GENERATION,
    TEXT_KIND_ABSTRACT,
    TEXT_KIND_EXTRACTED_TEXT,
    ReadingInputIdentity,
    build_abstract_reading_identity,
)
from paperwatch.storage.catalog import STORED_EDITION_COLUMNS, StoredEdition, stored_edition_from_row
from paperwatch.storage.dispatch_order import JobDispatchOrder, JobPriorityClass
from paperwatch.storage.jobs import (
    READING_HELD_FOR_INACTIVE_TOPICS_SQL,
    REVIEW_PAPER_JOB_KIND,
    build_review_job_key,
    enqueue_job_if_absent,
    upgrade_queued_job_dispatch_order_if_higher,
)

# Extracted text shorter than this (e.g. a scanned PDF without a text layer) is not worth a full-text reading.
MINIMUM_USABLE_EXTRACTED_TEXT_CHARACTERS = 1500


class ReadingEnqueueOutcome(StrEnum):
    QUEUED = "queued"
    ALREADY_REVIEWED = "already_reviewed"  # a review of exactly this input exists
    ALREADY_HAS_JOB = "already_has_job"  # a job for this input exists (queued, running, done or failed)
    NO_EDITION = "no_edition"  # nothing to read yet
    NO_TEXT_TO_READ = "no_text_to_read"  # neither an abstract nor a usable full text: a title alone is never read


@dataclass(frozen=True)
class ReadingJobInput:
    """What a review_paper job stores in jobs.input_json: exactly which edition, text, and generation to read."""

    edition_id: str
    reading_generation: str
    text_kind: str  # TEXT_KIND_ABSTRACT or TEXT_KIND_EXTRACTED_TEXT
    operator_reason: str | None = None

    def to_payload(self) -> dict[str, Any]:
        payload = {
            "edition_id": self.edition_id,
            "reading_generation": self.reading_generation,
            "text_kind": self.text_kind,
        }
        if self.operator_reason:
            payload["operator_reason"] = self.operator_reason
        return payload

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> ReadingJobInput:
        """The input `to_payload` stored; every key but `operator_reason` is always present."""
        return cls(
            edition_id=payload["edition_id"],
            reading_generation=payload["reading_generation"],
            text_kind=payload["text_kind"],
            operator_reason=payload.get("operator_reason"),
        )


# The edition an abstract reading should use: one that is not withdrawn, then one with an abstract if any, then the
# most recently first-seen, then the highest version number. A stale re-sighting of an old version never becomes "latest" (first_seen_at is kept).
# Shared with screening (paperwatch.pipeline.screening.candidate_screening), so a paper is scored on the text it will be read on.
PREFERRED_EDITION_ORDER_SQL = """(withdrawn_at IS NULL) DESC, (abstract IS NOT NULL AND TRIM(abstract) != '') DESC,
                    first_seen_at DESC,
                    COALESCE(version_number, 0) DESC, edition_id DESC"""
# The edition whose full text is preferred: arXiv first (newest version first), then OpenAlex, then the rest (newest
# sighting first). Shared with source-text acquisition (paperwatch.pipeline.fulltext.source_text), so the edition whose PDF
# is fetched first is the edition that is read.
FULL_TEXT_EDITION_ORDER_SQL = """CASE WHEN edition_key LIKE 'arxiv:%' THEN 0 WHEN edition_key LIKE 'openalex:%'
                    THEN 1 ELSE 2 END, COALESCE(version_number, 0) DESC, first_seen_at DESC, edition_id"""


def select_edition_to_read(connection: sqlite3.Connection, paper_id: str) -> StoredEdition | None:
    edition_row = connection.execute(
        f"""SELECT {STORED_EDITION_COLUMNS} FROM paper_editions
            WHERE paper_id = ? ORDER BY {PREFERRED_EDITION_ORDER_SQL} LIMIT 1""",  # noqa: S608  # interpolates module constants only; values are bound
        (paper_id,),
    ).fetchone()
    return stored_edition_from_row(edition_row) if edition_row is not None else None


def select_reading_input(
    connection: sqlite3.Connection, paper_id: str, reading_generation: str = INITIAL_READING_GENERATION
) -> ReadingInputIdentity | None:
    """The best input available now: usable extracted full text, else the preferred edition's abstract.

    Uses only database columns (no file is read), so the collector can call it inside a write transaction. The
    worker verifies the text file itself before reading (paperwatch.pipeline.reading.review_packet)."""
    extracted_row = connection.execute(
        f"""WITH readable_editions AS (
                SELECT edition.edition_id, edition.edition_key, edition.version_number, edition.first_seen_at,
                       source_text.normalized_text_sha256, source_text.extracted_text_file_name
                FROM paper_editions AS edition
                JOIN edition_source_texts AS source_text ON source_text.edition_id = edition.edition_id
                WHERE edition.paper_id = ? AND edition.withdrawn_at IS NULL
                  AND source_text.extraction_status = 'extracted'
                  AND source_text.normalized_text_sha256 IS NOT NULL
                  AND source_text.extracted_text_characters >= ?)
            SELECT * FROM readable_editions ORDER BY {FULL_TEXT_EDITION_ORDER_SQL} LIMIT 1""",  # noqa: S608  # interpolates module constants only; values are bound
        (paper_id, MINIMUM_USABLE_EXTRACTED_TEXT_CHARACTERS),
    ).fetchone()
    if extracted_row is not None:
        return ReadingInputIdentity(
            edition_id=extracted_row["edition_id"],
            text_kind=TEXT_KIND_EXTRACTED_TEXT,
            source_text_sha256=extracted_row["normalized_text_sha256"],
            reading_generation=reading_generation,
            extracted_text_file_name=extracted_row["extracted_text_file_name"],
        )
    edition = select_edition_to_read(connection, paper_id)
    if edition is None:
        return None
    return build_abstract_reading_identity(edition.edition_id, edition.title, edition.abstract, reading_generation)


def is_title_only_reading_input(connection: sqlite3.Connection, reading_input: ReadingInputIdentity) -> bool:
    """True when the input is an abstract reading of an edition without an abstract: its only passage would be the
    title, and a model reading of a bare title is never made."""
    if reading_input.text_kind != TEXT_KIND_ABSTRACT:
        return False
    abstract_row = connection.execute(
        "SELECT abstract FROM paper_editions WHERE edition_id = ?", (reading_input.edition_id,)
    ).fetchone()
    return abstract_row is None or not (abstract_row["abstract"] and abstract_row["abstract"].strip())


def review_exists_for_input(connection: sqlite3.Connection, paper_id: str, review_input_key: str) -> bool:
    return (
        connection.execute(
            "SELECT 1 FROM reviews WHERE paper_id = ? AND review_input_key = ?", (paper_id, review_input_key)
        ).fetchone()
        is not None
    )


def enqueue_reading_if_needed(
    connection: sqlite3.Connection,
    paper_id: str,
    *,
    dispatch_order: JobDispatchOrder,
    max_attempts: int,
    reading_generation: str = INITIAL_READING_GENERATION,
    operator_reason: str | None = None,
    hold_until: datetime | None = None,
) -> tuple[ReadingEnqueueOutcome, ReadingInputIdentity | None]:
    """Queue a reading of the paper's best available input unless this exact input was already read or queued.

    If the job already exists and is still queued, it is moved up to `dispatch_order` when that is a higher class
    (a paper qualifying for several classes runs in the highest one), never down. Older queued readings of the same
    paper and generation are retired: the new input supersedes them. `hold_until` delays a new job (see the module
    docstring). Call inside a write transaction. Does not change the paper's status; the caller decides that.
    """
    reading_input = select_reading_input(connection, paper_id, reading_generation)
    if reading_input is None:
        return ReadingEnqueueOutcome.NO_EDITION, None
    if is_title_only_reading_input(connection, reading_input):
        return ReadingEnqueueOutcome.NO_TEXT_TO_READ, reading_input
    if review_exists_for_input(connection, paper_id, reading_input.review_input_key):
        return ReadingEnqueueOutcome.ALREADY_REVIEWED, reading_input
    review_job_key = build_review_job_key(paper_id, reading_input.review_input_key)
    job_was_added = enqueue_job_if_absent(
        connection,
        job_key=review_job_key,
        kind=REVIEW_PAPER_JOB_KIND,
        paper_id=paper_id,
        input_version=reading_input.review_input_key,
        input_payload=ReadingJobInput(
            edition_id=reading_input.edition_id,
            reading_generation=reading_generation,
            text_kind=reading_input.text_kind,
            operator_reason=operator_reason,
        ).to_payload(),
        dispatch_order=dispatch_order,
        max_attempts=max_attempts,
        due_at=format_utc_timestamp(hold_until) if hold_until is not None else None,
    )
    if not job_was_added:
        job_was_added = _reopen_job_that_ended_unread(connection, review_job_key, dispatch_order, hold_until)
    if not job_was_added:
        upgrade_queued_job_dispatch_order_if_higher(connection, review_job_key, dispatch_order)
    retire_superseded_queued_readings(connection, paper_id, reading_input)
    return (ReadingEnqueueOutcome.QUEUED if job_was_added else ReadingEnqueueOutcome.ALREADY_HAS_JOB), reading_input


def operator_reread_is_queued(connection: sqlite3.Connection, paper_id: str) -> bool:
    """The operator asked for another reading of the paper, and no worker has taken it yet. The worker will read the
    best text there is at that moment, whatever text the job was queued with."""
    reread_row = connection.execute(
        """SELECT 1 FROM jobs WHERE kind = ? AND paper_id = ? AND status = 'queued'
             AND json_extract(input_json, '$.reading_generation') != ? LIMIT 1""",
        (REVIEW_PAPER_JOB_KIND, paper_id, INITIAL_READING_GENERATION),
    ).fetchone()
    return reread_row is not None


def _reopen_job_that_ended_unread(
    connection: sqlite3.Connection, review_job_key: str, dispatch_order: JobDispatchOrder, hold_until: datetime | None
) -> bool:
    """Queue again a reading job that ended `done` without a review of its input (the caller checked that none
    exists): it was superseded while queued, or its input was superseded while it ran, and that input is the best
    again now. The job keeps its id, so the stage results and model calls recorded under it stay linked to it. A
    `failed` job is never reopened here (only an operator's `retry-failed` or reread does that). True if reopened."""
    now_timestamp = utc_now_timestamp()
    reopen_cursor = connection.execute(
        """UPDATE jobs SET status = 'queued', attempts = 0, lease_token = NULL, lease_expires_at = NULL,
               last_error_component = NULL, last_error = NULL, priority = ?, within_class_order_primary = ?,
               within_class_order_secondary = ?, new_release_fresh_until = ?, due_at = ?, updated_at = ?
           WHERE job_key = ? AND status = 'done'""",
        (
            int(dispatch_order.priority_class),
            dispatch_order.within_class_order_primary,
            dispatch_order.within_class_order_secondary,
            dispatch_order.new_release_fresh_until,
            format_utc_timestamp(hold_until) if hold_until is not None else now_timestamp,
            now_timestamp,
            review_job_key,
        ),
    )
    return reopen_cursor.rowcount == 1


def retire_superseded_queued_readings(
    connection: sqlite3.Connection, paper_id: str, current_input: ReadingInputIdentity
) -> int:
    """Mark still-QUEUED readings of the same paper and generation on another input as done (superseded). A running
    job is left alone: its worker notices at commit time that its input is no longer current."""
    retire_cursor = connection.execute(
        """UPDATE jobs SET status = 'done', last_error_component = NULL,
               last_error = 'superseded by a newer input: ' || ?, updated_at = ?
           WHERE kind = ? AND paper_id = ? AND status = 'queued' AND input_version != ?
             AND json_extract(input_json, '$.reading_generation') = ?""",
        (
            current_input.review_input_key,
            utc_now_timestamp(),
            REVIEW_PAPER_JOB_KIND,
            paper_id,
            current_input.review_input_key,
            current_input.reading_generation,
        ),
    )
    return retire_cursor.rowcount


def compute_source_text_hold_until(moment: datetime, hold_minutes: int) -> datetime | None:
    return moment + timedelta(minutes=hold_minutes) if hold_minutes > 0 else None


# A reading held for its source text: a queued review job never tried (no attempt used, no error recorded) whose due
# time is still in the future. A retry has attempts > 0; a job sent back by a reached spend limit (held until the day
# or month rolls over) has its attempt given back but keeps the limit as its last error, so it is not one of these.
HELD_FOR_SOURCE_TEXT_SQL = "kind = ? AND status = 'queued' AND attempts = 0 AND last_error IS NULL AND due_at > ?"


def release_readings_held_for_source_text(connection: sqlite3.Connection) -> int:
    """Make every reading held for its source text (HELD_FOR_SOURCE_TEXT_SQL) due now. Returns how many."""
    return settle_readings_held_for_source_text(connection).released


@dataclass(frozen=True)
class HeldReadingsOutcome:
    released: int  # due now
    kept_waiting_for_text: int  # still held: a provider could not deliver their text in this run


def settle_readings_held_for_source_text(
    connection: sqlite3.Connection,
    *,
    papers_waiting_for_text: frozenset[str] = frozenset(),
    keep_held_until: datetime | None = None,
    maximum_hold: timedelta | None = None,
) -> HeldReadingsOutcome:
    """After the source-text stage: release every reading held for its source text (HELD_FOR_SOURCE_TEXT_SQL; never
    one that a spend limit holds), except the readings of `papers_waiting_for_text`
    that were queued less than `maximum_hold` ago, which stay held until `keep_held_until` (a later run settles them
    again). Call inside a write transaction."""
    now = utc_now()
    now_timestamp = format_utc_timestamp(now)
    kept_job_ids: list[str] = []
    if papers_waiting_for_text and keep_held_until is not None:
        queued_after = format_utc_timestamp(now - maximum_hold) if maximum_hold is not None else ""
        for paper_id in sorted(papers_waiting_for_text):
            kept_job_ids += [
                job_row["job_id"]
                for job_row in connection.execute(
                    f"""SELECT job_id FROM jobs WHERE {HELD_FOR_SOURCE_TEXT_SQL}
                         AND paper_id = ? AND created_at > ?""",  # noqa: S608  # module constant; values are bound
                    (REVIEW_PAPER_JOB_KIND, now_timestamp, paper_id, queued_after),
                )
            ]
        connection.executemany(
            "UPDATE jobs SET due_at = ?, updated_at = ? WHERE job_id = ?",
            [(format_utc_timestamp(keep_held_until), now_timestamp, job_id) for job_id in kept_job_ids],
        )
    exclusion = f"AND job_id NOT IN ({', '.join('?' for _ in kept_job_ids)})" if kept_job_ids else ""
    release_cursor = connection.execute(
        f"""UPDATE jobs SET due_at = ?, updated_at = ?
            WHERE {HELD_FOR_SOURCE_TEXT_SQL} {exclusion}""",  # noqa: S608  # a module constant and ? placeholders only
        (now_timestamp, now_timestamp, REVIEW_PAPER_JOB_KIND, now_timestamp, *kept_job_ids),
    )
    return HeldReadingsOutcome(released=release_cursor.rowcount, kept_waiting_for_text=len(kept_job_ids))


def load_dispatch_order_of_job(connection: sqlite3.Connection, job_id: str) -> JobDispatchOrder:
    """The dispatch order the job was given, so a superseding job can be queued in the same place."""
    job_row = connection.execute(
        """SELECT priority, within_class_order_primary, within_class_order_secondary, new_release_fresh_until
           FROM jobs WHERE job_id = ?""",
        (job_id,),
    ).fetchone()
    if job_row is None:
        raise LookupError(f"job {job_id} not found")
    return JobDispatchOrder(
        priority_class=JobPriorityClass(job_row["priority"]),
        within_class_order_primary=job_row["within_class_order_primary"],
        within_class_order_secondary=job_row["within_class_order_secondary"],
        new_release_fresh_until=job_row["new_release_fresh_until"],
    )


def new_reading_generation_id() -> str:
    """A fresh generation id for one explicit operator reread, e.g. 'g_3f9a1c0b7d2e4a51'."""
    return new_internal_id(READING_GENERATION_ID_PREFIX)


def refresh_paper_status_from_work(connection: sqlite3.Connection, paper_id: str) -> str:
    """Derive the paper status from its jobs and reviews (used when a job ends without its own clear outcome).

    running job -> reviewing; queued or parked (waiting for a batch) job -> queued; any review -> complete; failed job
    -> failed; a paper still marked queued or reviewing with none of these (its reading ended unread, e.g. because
    every topic it was promoted for was archived) -> waiting_input; otherwise the status is left unchanged (e.g.
    waiting_input or screened_out).
    """
    status_row = connection.execute(
        """SELECT
               EXISTS(SELECT 1 FROM jobs WHERE paper_id = :paper_id AND status = 'running') AS has_running_job,
               EXISTS(SELECT 1 FROM jobs WHERE paper_id = :paper_id AND status IN ('queued', 'waiting_for_batch'))
                   AS has_queued_job,
               EXISTS(SELECT 1 FROM reviews WHERE paper_id = :paper_id) AS has_review,
               EXISTS(SELECT 1 FROM jobs WHERE paper_id = :paper_id AND status = 'failed') AS has_failed_job,
               (SELECT status FROM papers WHERE paper_id = :paper_id) AS current_status""",
        {"paper_id": paper_id},
    ).fetchone()
    derived_status = (
        "reviewing"
        if status_row["has_running_job"]
        else "queued"
        if status_row["has_queued_job"]
        else "complete"
        if status_row["has_review"]
        else "failed"
        if status_row["has_failed_job"]
        else "waiting_input"
        if status_row["current_status"] in ("queued", "reviewing")
        else status_row["current_status"]
    )
    connection.execute(
        "UPDATE papers SET status = ?, updated_at = ? WHERE paper_id = ? AND status != ?",
        (derived_status, utc_now_timestamp(), paper_id, derived_status),
    )
    return derived_status


def count_readings_held_for_inactive_topics(connection: sqlite3.Connection) -> int:
    """Queued readings the worker leaves alone because every topic their paper was promoted for is paused or
    archived (storage.jobs.READING_HELD_FOR_INACTIVE_TOPICS_SQL); resuming a topic releases them."""
    return int(
        connection.execute(
            f"SELECT COUNT(*) FROM jobs WHERE status = 'queued' AND {READING_HELD_FOR_INACTIVE_TOPICS_SQL}"  # noqa: S608  # module constant
        ).fetchone()[0]
    )


READING_ENDED_FOR_ARCHIVED_TOPICS = "not read: every topic this paper was promoted for is archived"


def end_queued_readings_of_archived_topics(connection: sqlite3.Connection) -> int:
    """End the queued readings (never a running one) whose paper was promoted only for topics that are now archived,
    with a last error that says so, and refresh their papers' status. A reading that another topic promoted, or
    that waits for a paused topic, is left queued; an operator's reread is never ended here. Call inside the write
    transaction that archives the topic. Returns how many were ended."""
    ended_rows = connection.execute(
        f"""SELECT job_id, paper_id FROM jobs
            WHERE status = 'queued' AND {READING_HELD_FOR_INACTIVE_TOPICS_SQL}
              AND NOT EXISTS (SELECT 1 FROM paper_promotions AS promotion
                              JOIN topics AS promoting_topic
                                ON promoting_topic.topic_id IN (promotion.topic_id, promotion.best_topic_id)
                              WHERE promotion.paper_id = jobs.paper_id AND promoting_topic.status != 'archived')"""  # noqa: S608  # module constant
    ).fetchall()
    now_timestamp = utc_now_timestamp()
    for ended_row in ended_rows:
        connection.execute(
            """UPDATE jobs SET status = 'done', last_error_component = 'topics', last_error = ?, updated_at = ?
               WHERE job_id = ? AND status = 'queued'""",
            (READING_ENDED_FOR_ARCHIVED_TOPICS, now_timestamp, ended_row["job_id"]),
        )
    for paper_id in sorted({ended_row["paper_id"] for ended_row in ended_rows}):
        refresh_paper_status_from_work(connection, paper_id)
    return len(ended_rows)
