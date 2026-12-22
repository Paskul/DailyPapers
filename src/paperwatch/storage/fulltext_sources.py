"""Source text acquisition (`edition_source_texts`, with the editions and review jobs it depends on): which papers
wait for text, which editions to try, what was downloaded or failed, and which extractions are pending.

An edition's text row is created when a route delivered a file (`acquired`) or when no route could (`unavailable`
or `failed`); extraction then moves it from `pending` to `extracted`, `failed`, or `not_configured`. The page of the
route `arxiv_html` is read as soon as it arrives and is not kept, so its row has a text and no source file.

An `unavailable` row that names the route `arxiv_html` says that the last attempt asked for the paper's HTML version
only: its PDF is still to be tried.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from paperwatch.storage.jobs import REVIEW_PAPER_JOB_KIND
from paperwatch.storage.reading_queue import FULL_TEXT_EDITION_ORDER_SQL

TEXT_ROUTE_ARXIV_HTML = "arxiv_html"


@dataclass(frozen=True)
class EditionToAcquire:
    edition_id: str
    paper_id: str
    edition_key: str  # '<scheme>:<value>'


def list_paper_ids_waiting_for_source_text(connection: sqlite3.Connection, limit: int) -> list[str]:
    """Papers with a queued review job and no acquired text yet, in queue order (priority, then queue age), and
    promoted papers without an abstract whose reading waits for this text (they have no job: a title alone is never
    queued), in the class and at the time they were promoted."""
    return [
        row["paper_id"]
        for row in connection.execute(
            """SELECT paper_id, MIN(priority) AS best_priority, MIN(created_at) AS first_queued_at FROM (
                   SELECT paper_id, priority, created_at FROM jobs
                   WHERE kind = ? AND status = 'queued' AND paper_id IS NOT NULL
                   UNION ALL
                   SELECT promotion.paper_id, promotion.priority_class, promotion.promoted_at
                   FROM paper_promotions AS promotion
                   WHERE NOT EXISTS (SELECT 1 FROM jobs WHERE jobs.paper_id = promotion.paper_id AND jobs.kind = ?)
                     AND NOT EXISTS (SELECT 1 FROM reviews WHERE reviews.paper_id = promotion.paper_id)
                     AND NOT EXISTS (SELECT 1 FROM title_only_notes AS note WHERE note.paper_id = promotion.paper_id)
                     AND NOT EXISTS (SELECT 1 FROM paper_editions AS edition
                                     WHERE edition.paper_id = promotion.paper_id AND edition.abstract IS NOT NULL
                                       AND TRIM(edition.abstract) != ''))
           WHERE paper_id NOT IN (SELECT paper_id FROM edition_source_texts WHERE acquisition_status = 'acquired')
           GROUP BY paper_id ORDER BY best_priority, first_queued_at, paper_id LIMIT ?""",
            (REVIEW_PAPER_JOB_KIND, REVIEW_PAPER_JOB_KIND, limit),
        )
    ]


def list_editions_in_text_preference_order(connection: sqlite3.Connection, paper_id: str) -> list[EditionToAcquire]:
    """arXiv editions first (newest version first), then OpenAlex, then the rest (newest sighting first). The same
    order picks the edition a full-text reading uses (`reading_queue.select_reading_input`). Withdrawn editions are
    left out: their text is no longer used."""
    rows = connection.execute(
        f"""SELECT * FROM paper_editions WHERE paper_id = ? AND withdrawn_at IS NULL
            ORDER BY {FULL_TEXT_EDITION_ORDER_SQL}""",  # noqa: S608  # interpolates module constants only; values are bound
        (paper_id,),
    ).fetchall()
    return [
        EditionToAcquire(edition_id=row["edition_id"], paper_id=row["paper_id"], edition_key=row["edition_key"])
        for row in rows
    ]


def count_network_downloads_since(connection: sqlite3.Connection, since_timestamp: str) -> int:
    """How many source files were downloaded at or after the timestamp."""
    return int(
        connection.execute(
            "SELECT COUNT(*) FROM edition_source_texts WHERE downloaded_from_network = 1 AND acquired_at >= ?",
            (since_timestamp,),
        ).fetchone()[0]
    )


@dataclass(frozen=True)
class SourceTextAttemptHistory:
    attempts: int  # the highest attempt count among the paper's editions
    last_attempt_at: str  # the latest update among them
    pdf_still_to_be_tried: bool  # the last attempt asked for arXiv's HTML version only


def load_unsuccessful_source_text_attempts(
    connection: sqlite3.Connection, paper_id: str
) -> SourceTextAttemptHistory | None:
    """The attempts that ended `unavailable` or `failed` on any edition of the paper, or None if there were none."""
    rows = connection.execute(
        """SELECT attempts, updated_at, text_route IS ? AS asked_for_html_only FROM edition_source_texts
           WHERE paper_id = ? AND acquisition_status IN ('unavailable', 'failed')
           ORDER BY updated_at, asked_for_html_only""",
        (TEXT_ROUTE_ARXIV_HTML, paper_id),
    ).fetchall()
    if not rows:
        return None
    return SourceTextAttemptHistory(
        attempts=max(row["attempts"] for row in rows),
        last_attempt_at=rows[-1]["updated_at"],
        pdf_still_to_be_tried=bool(rows[-1]["asked_for_html_only"]),
    )


@dataclass(frozen=True)
class AcquiredSourceFile:
    edition_id: str
    paper_id: str
    file_name: str | None  # None: the page was read at once and not kept
    content_sha256: str
    content_type: str
    byte_count: int


def record_source_text_acquired(
    connection: sqlite3.Connection,
    source_file: AcquiredSourceFile,
    *,
    text_route: str,
    downloaded_from_network: bool,
    recorded_at: str,
) -> None:
    """Record that a source file arrived for the edition and awaits extraction; an earlier row of the edition is
    replaced and its attempts counted. Call inside a write transaction."""
    connection.execute(
        """INSERT INTO edition_source_texts (edition_id, paper_id, acquisition_status, text_route,
               source_file_name, source_sha256, content_type, source_bytes, extraction_status, attempts,
               last_error, acquired_at, downloaded_from_network, updated_at)
           VALUES (?, ?, 'acquired', ?, ?, ?, ?, ?, 'pending', 1, NULL, ?, ?, ?)
           ON CONFLICT(edition_id) DO UPDATE SET acquisition_status = 'acquired', text_route = excluded.text_route,
               source_file_name = excluded.source_file_name, source_sha256 = excluded.source_sha256,
               content_type = excluded.content_type, source_bytes = excluded.source_bytes,
               extraction_status = 'pending', attempts = attempts + 1, last_error = NULL,
               acquired_at = excluded.acquired_at, downloaded_from_network = excluded.downloaded_from_network,
               updated_at = excluded.updated_at""",
        (
            source_file.edition_id,
            source_file.paper_id,
            text_route,
            source_file.file_name,
            source_file.content_sha256,
            source_file.content_type,
            source_file.byte_count,
            recorded_at,
            int(downloaded_from_network),
            recorded_at,
        ),
    )


def record_source_text_not_acquired(
    connection: sqlite3.Connection,
    edition_id: str,
    paper_id: str,
    acquisition_status: str,
    reason: str,
    *,
    pdf_still_to_be_tried: bool = False,
    counts_as_attempt: bool = True,
    recorded_at: str,
) -> None:
    """Record that no route delivered the edition's text (`unavailable` or `failed`); an already acquired text is
    never overwritten. `pdf_still_to_be_tried`: only arXiv's HTML version was asked for. `counts_as_attempt` is False
    for a paper that still waits for its PDF: the attempt is not over. Call inside a write transaction."""
    connection.execute(
        """INSERT INTO edition_source_texts (edition_id, paper_id, acquisition_status, text_route, attempts,
               last_error, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(edition_id) DO UPDATE SET acquisition_status = excluded.acquisition_status,
               text_route = excluded.text_route, attempts = attempts + excluded.attempts,
               last_error = excluded.last_error, updated_at = excluded.updated_at
           WHERE acquisition_status != 'acquired'""",
        (
            edition_id,
            paper_id,
            acquisition_status,
            TEXT_ROUTE_ARXIV_HTML if pdf_still_to_be_tried else None,
            int(counts_as_attempt),
            reason,
            recorded_at,
        ),
    )


@dataclass(frozen=True)
class PendingExtraction:
    edition_id: str
    paper_id: str
    source_file_name: str
    source_sha256: str
    extraction_status: str  # pending | not_configured | failed (under another image)


def list_pending_extractions(
    connection: sqlite3.Connection, limit: int, *, configured_image: str
) -> list[PendingExtraction]:
    """Acquired source files to extract now, oldest first: those not extracted yet (`pending` or `not_configured`),
    and those whose extraction `failed` under an image other than `configured_image` (a new image may parse them).
    A failure recorded without an image is not tried again."""
    rows = connection.execute(
        """SELECT * FROM edition_source_texts WHERE acquisition_status = 'acquired'
               AND (extraction_status IN ('pending', 'not_configured')
                    OR (extraction_status = 'failed' AND extractor_image IS NOT NULL AND extractor_image != ?
                        AND ? != ''))
           ORDER BY acquired_at, edition_id LIMIT ?""",
        (configured_image, configured_image, limit),
    ).fetchall()
    return [
        PendingExtraction(
            edition_id=row["edition_id"],
            paper_id=row["paper_id"],
            source_file_name=row["source_file_name"],
            source_sha256=row["source_sha256"],
            extraction_status=row["extraction_status"],
        )
        for row in rows
    ]


def update_edition_extraction(
    connection: sqlite3.Connection, edition_id: str, *, updated_at: str, **column_values: object
) -> None:
    """Set the given `edition_source_texts` columns of the edition (the keywords are the column names: they come
    from code, never from data). Call inside a write transaction."""
    assignments = ", ".join(f"{column_name} = ?" for column_name in column_values)
    connection.execute(
        f"UPDATE edition_source_texts SET {assignments}, updated_at = ? WHERE edition_id = ?",  # noqa: S608  # column names come from code; values are bound
        (*column_values.values(), updated_at, edition_id),
    )


@dataclass(frozen=True)
class RemovableSourceFile:
    edition_id: str
    file_name: str


def list_removable_source_files(connection: sqlite3.Connection) -> list[RemovableSourceFile]:
    """Cached source files whose text was extracted and whose paper has no queued or running reading, oldest
    acquisition first."""
    rows = connection.execute(
        """SELECT text.edition_id, text.source_file_name FROM edition_source_texts AS text
               WHERE text.acquisition_status = 'acquired' AND text.extraction_status = 'extracted'
                 AND text.source_file_name IS NOT NULL
                 AND NOT EXISTS (SELECT 1 FROM jobs WHERE jobs.paper_id = text.paper_id
                                   AND jobs.kind = 'review_paper' AND jobs.status IN ('queued', 'running', 'waiting_for_batch'))
               ORDER BY text.acquired_at, text.edition_id"""
    ).fetchall()
    return [RemovableSourceFile(edition_id=row["edition_id"], file_name=row["source_file_name"]) for row in rows]
