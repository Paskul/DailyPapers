"""Papers noted, not read: candidates without an abstract and without a text to read (`title_only_notes`).

A model reading needs text, and a title alone is not enough (paperwatch.storage.reading_queue never queues one).
When promotion's selection reaches a candidate that has no abstract and no text that could be read, the paper is
NOTED instead (paperwatch.pipeline.screening.title_only_notes): a row here, at most
`[screening] title_only_notes_per_topic` per topic and UTC day, outside the daily promotion limit. A paper promoted
for a full text that then did not arrive is noted the same way (reason `text_did_not_arrive`, not capped: it had
already taken a reading slot).

A noted paper stays out of the ranking pools while it still has neither an abstract nor a usable extracted text
(`load_noted_paper_ids_without_text`): it is noted once, not every day. When an edition with an abstract, or a
usable extracted text, arrives later, it returns to the pools as an ordinary candidate. The report lists the day's
notes, `status` counts them, the dashboard shows the paper state `noted`. Titles are untrusted text wherever shown.

Also here: what the catalog knows about the text of papers without an abstract (`load_text_facts`), which decides
whether such a paper can be read at all, and the promoted papers without an abstract that still wait for theirs.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from paperwatch.core.scholarly_identifiers import ARXIV_SCHEME, DOI_SCHEME
from paperwatch.storage.jobs import REVIEW_PAPER_JOB_KIND
from paperwatch.storage.reading_queue import MINIMUM_USABLE_EXTRACTED_TEXT_CHARACTERS

_CHUNK_SIZE = 500  # bound parameters per statement


class NoteReason(StrEnum):
    NO_TEXT_TO_READ = "no_text_to_read"  # the selection reached it and there was nothing to read
    TEXT_DID_NOT_ARRIVE = "text_did_not_arrive"  # promoted for a full text that did not come


@dataclass(frozen=True)
class NewTitleOnlyNote:
    """A note to record. `explanation_json` says why the paper ranked (the selecting topic's signals)."""

    paper_id: str
    topic_id: str | None
    note_reason: NoteReason
    fused_score: float | None = None
    rank_in_topic: int | None = None
    pool_size: int | None = None
    triage_rating: int | None = None
    explanation_json: str = "{}"


@dataclass(frozen=True)
class StoredTitleOnlyNote:
    """A stored note with the paper facts a list needs. `title` and `topic_key` are untrusted text."""

    paper_id: str
    topic_id: str | None
    topic_key: str | None
    note_reason: str
    fused_score: float | None
    rank_in_topic: int | None
    pool_size: int | None
    triage_rating: int | None
    explanation_json: str
    noted_at: str
    title: str
    first_published_date: str | None
    work_type: str | None
    doi: str | None
    arxiv_id: str | None
    was_read: bool = False  # a review exists: the paper was read after all (its abstract or text arrived later)


@dataclass(frozen=True)
class PaperTextFacts:
    """What the catalog knows about the text a paper could be read from, beyond its abstract."""

    paper_id: str
    edition_keys: tuple[str, ...]  # e.g. "arxiv:2401.01234v2", "openalex:W123"
    aliases: tuple[tuple[str, str], ...]  # (scheme, value)
    has_usable_extracted_text: bool
    has_acquired_text_to_extract: bool  # a source file is stored and waits for extraction
    unsuccessful_attempts: int  # the most attempts any edition's acquisition ended unavailable or failed


def _chunks(values: Iterable[str]) -> list[tuple[str, ...]]:
    ordered = sorted(set(values))
    return [tuple(ordered[start : start + _CHUNK_SIZE]) for start in range(0, len(ordered), _CHUNK_SIZE)]


def record_title_only_note(connection: sqlite3.Connection, note: NewTitleOnlyNote, noted_at: str) -> None:
    """Note the paper (call inside a write transaction). A paper noted before is noted again with the new values: it
    returned to the pool and was reached again, or its expected text did not come."""
    connection.execute(
        """INSERT INTO title_only_notes (paper_id, topic_id, note_reason, fused_score, rank_in_topic, pool_size,
               triage_rating, explanation_json, noted_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT (paper_id) DO UPDATE SET topic_id = excluded.topic_id, note_reason = excluded.note_reason,
               fused_score = excluded.fused_score, rank_in_topic = excluded.rank_in_topic,
               pool_size = excluded.pool_size, triage_rating = excluded.triage_rating,
               explanation_json = excluded.explanation_json, noted_at = excluded.noted_at""",
        (
            note.paper_id,
            note.topic_id,
            note.note_reason.value,
            note.fused_score,
            note.rank_in_topic,
            note.pool_size,
            note.triage_rating,
            note.explanation_json,
            noted_at,
        ),
    )


def count_selection_notes_by_topic_since(connection: sqlite3.Connection, since_timestamp: str) -> dict[str, int]:
    """{topic id: notes the selection made at or after the timestamp}: what the per-topic daily cap counts."""
    return {
        row["topic_id"]: row["note_count"]
        for row in connection.execute(
            """SELECT topic_id, COUNT(*) AS note_count FROM title_only_notes
               WHERE noted_at >= ? AND topic_id IS NOT NULL AND note_reason = ? GROUP BY topic_id""",
            (since_timestamp, NoteReason.NO_TEXT_TO_READ.value),
        )
    }


def count_notes_since(connection: sqlite3.Connection, since_timestamp: str) -> int:
    """Every note made at or after the timestamp (`paperwatch status` shows today's)."""
    return int(
        connection.execute("SELECT COUNT(*) FROM title_only_notes WHERE noted_at >= ?", (since_timestamp,)).fetchone()[
            0
        ]
    )


def load_noted_paper_ids_without_text(connection: sqlite3.Connection) -> frozenset[str]:
    """Noted papers that still have neither an abstract nor a usable extracted text: they stay out of the pools."""
    return frozenset(
        row["paper_id"]
        for row in connection.execute(
            """SELECT note.paper_id FROM title_only_notes AS note
               WHERE NOT EXISTS (SELECT 1 FROM paper_editions AS edition
                                 WHERE edition.paper_id = note.paper_id AND edition.abstract IS NOT NULL
                                   AND TRIM(edition.abstract) != '')
                 AND NOT EXISTS (SELECT 1 FROM edition_source_texts AS source_text
                                 WHERE source_text.paper_id = note.paper_id
                                   AND source_text.extraction_status = 'extracted'
                                   AND source_text.normalized_text_sha256 IS NOT NULL
                                   AND source_text.extracted_text_characters >= ?)""",
            (MINIMUM_USABLE_EXTRACTED_TEXT_CHARACTERS,),
        )
    )


def load_note(connection: sqlite3.Connection, paper_id: str) -> StoredTitleOnlyNote | None:
    notes = _load_notes(connection, "note.paper_id = ?", (paper_id,))
    return notes[0] if notes else None


def load_notes_between(
    connection: sqlite3.Connection, since_timestamp: str, until_timestamp: str
) -> list[StoredTitleOnlyNote]:
    """Notes made in [since, until), by topic key, then rank in the topic, then paper id."""
    return _load_notes(connection, "note.noted_at >= ? AND note.noted_at < ?", (since_timestamp, until_timestamp))


def _load_notes(
    connection: sqlite3.Connection, condition: str, parameters: tuple[object, ...]
) -> list[StoredTitleOnlyNote]:
    rows = connection.execute(
        f"""SELECT note.*, topic.topic_key, paper.title, paper.first_published_date, paper.work_type,
                   (SELECT provider_paper_id FROM paper_aliases AS alias
                    WHERE alias.paper_id = note.paper_id AND alias.provider = ?
                    ORDER BY alias.link_kind != 'own', provider_paper_id LIMIT 1) AS doi,
                   (SELECT provider_paper_id FROM paper_aliases AS alias
                    WHERE alias.paper_id = note.paper_id AND alias.provider = ?
                    ORDER BY alias.link_kind != 'own', provider_paper_id LIMIT 1) AS arxiv_id,
                   EXISTS (SELECT 1 FROM reviews WHERE reviews.paper_id = note.paper_id) AS was_read
            FROM title_only_notes AS note
            JOIN papers AS paper ON paper.paper_id = note.paper_id
            LEFT JOIN topics AS topic ON topic.topic_id = note.topic_id
            WHERE {condition}
            ORDER BY topic.topic_key, note.rank_in_topic IS NULL, note.rank_in_topic, note.paper_id""",  # noqa: S608  # interpolates fixed conditions only; values are bound
        (DOI_SCHEME, ARXIV_SCHEME, *parameters),
    ).fetchall()
    return [
        StoredTitleOnlyNote(
            paper_id=row["paper_id"],
            topic_id=row["topic_id"],
            topic_key=row["topic_key"],
            note_reason=row["note_reason"],
            fused_score=row["fused_score"],
            rank_in_topic=row["rank_in_topic"],
            pool_size=row["pool_size"],
            triage_rating=row["triage_rating"],
            explanation_json=row["explanation_json"],
            noted_at=row["noted_at"],
            title=row["title"],
            first_published_date=row["first_published_date"],
            work_type=row["work_type"],
            doi=row["doi"],
            arxiv_id=row["arxiv_id"],
            was_read=bool(row["was_read"]),
        )
        for row in rows
    ]


def load_text_facts(connection: sqlite3.Connection, paper_ids: Iterable[str]) -> dict[str, PaperTextFacts]:
    """{paper id: what is known about its text} for the given papers (papers without an edition are left out)."""
    edition_keys: dict[str, list[str]] = {}
    aliases: dict[str, list[tuple[str, str]]] = {}
    usable: set[str] = set()
    to_extract: set[str] = set()
    attempts: dict[str, int] = {}
    for chunk in _chunks(paper_ids):
        placeholders = ", ".join("?" * len(chunk))
        for row in connection.execute(
            f"""SELECT paper_id, edition_key FROM paper_editions
                WHERE paper_id IN ({placeholders}) AND withdrawn_at IS NULL ORDER BY edition_key""",  # noqa: S608  # only ? placeholders
            chunk,
        ):
            edition_keys.setdefault(row["paper_id"], []).append(row["edition_key"])
        for row in connection.execute(
            f"""SELECT paper_id, provider, provider_paper_id FROM paper_aliases WHERE paper_id IN ({placeholders})
                ORDER BY provider, provider_paper_id""",  # noqa: S608  # only ? placeholders
            chunk,
        ):
            aliases.setdefault(row["paper_id"], []).append((row["provider"], row["provider_paper_id"]))
        for row in connection.execute(
            f"""SELECT paper_id, acquisition_status, extraction_status, normalized_text_sha256,
                       extracted_text_characters, attempts
                FROM edition_source_texts WHERE paper_id IN ({placeholders})""",  # noqa: S608  # only ? placeholders
            chunk,
        ):
            paper_id = row["paper_id"]
            if (
                row["extraction_status"] == "extracted"
                and row["normalized_text_sha256"] is not None
                and (row["extracted_text_characters"] or 0) >= MINIMUM_USABLE_EXTRACTED_TEXT_CHARACTERS
            ):
                usable.add(paper_id)
            if row["acquisition_status"] == "acquired" and row["extraction_status"] in ("pending", "not_configured"):
                to_extract.add(paper_id)
            if row["acquisition_status"] in ("unavailable", "failed"):
                attempts[paper_id] = max(attempts.get(paper_id, 0), row["attempts"])
    return {
        paper_id: PaperTextFacts(
            paper_id=paper_id,
            edition_keys=tuple(keys),
            aliases=tuple(aliases.get(paper_id, ())),
            has_usable_extracted_text=paper_id in usable,
            has_acquired_text_to_extract=paper_id in to_extract,
            unsuccessful_attempts=attempts.get(paper_id, 0),
        )
        for paper_id, keys in edition_keys.items()
    }


# A promoted paper without an abstract and without a reading: its reading waits for a full text.
_AWAITING_TEXT_CONDITION = """
    NOT EXISTS (SELECT 1 FROM jobs WHERE jobs.paper_id = promotion.paper_id AND jobs.kind = ?)
    AND NOT EXISTS (SELECT 1 FROM reviews WHERE reviews.paper_id = promotion.paper_id)
    AND NOT EXISTS (SELECT 1 FROM title_only_notes WHERE title_only_notes.paper_id = promotion.paper_id)
    AND NOT EXISTS (SELECT 1 FROM paper_editions AS edition
                    WHERE edition.paper_id = promotion.paper_id AND edition.abstract IS NOT NULL
                      AND TRIM(edition.abstract) != '')"""


@dataclass(frozen=True)
class PromotedPaperAwaitingText:
    paper_id: str
    topic_id: str | None
    promoted_at: str
    screening_score: float | None
    explanation_json: str


def load_promoted_papers_awaiting_text(connection: sqlite3.Connection) -> list[PromotedPaperAwaitingText]:
    """Promoted papers without an abstract that have no reading (no review job, no review) and are not noted: they
    were promoted because a full text was expected, and the source-text stage looks for it. Oldest first."""
    return [
        PromotedPaperAwaitingText(
            paper_id=row["paper_id"],
            topic_id=row["topic_id"],
            promoted_at=row["promoted_at"],
            screening_score=row["screening_score"],
            explanation_json=row["explanation_json"],
        )
        for row in connection.execute(
            f"""SELECT promotion.paper_id, promotion.topic_id, promotion.promoted_at, promotion.screening_score,
                       promotion.explanation_json
                FROM paper_promotions AS promotion WHERE {_AWAITING_TEXT_CONDITION}
                ORDER BY promotion.promoted_at, promotion.paper_id""",  # noqa: S608  # interpolates a module constant only
            (REVIEW_PAPER_JOB_KIND,),
        )
    ]


def note_promoted_paper_without_text(connection: sqlite3.Connection, paper_id: str, noted_at: str) -> None:
    """Note a promoted paper whose only text is its title (reason `text_did_not_arrive`), with what its promotion
    recorded: the selecting topic, the score, and why it ranked. Its status becomes `screened_out`: it is not read,
    and the note keeps it from candidate retention. Call inside a write transaction."""
    promotion_row = connection.execute(
        "SELECT topic_id, screening_score, explanation_json FROM paper_promotions WHERE paper_id = ?", (paper_id,)
    ).fetchone()
    explanation_json = promotion_row["explanation_json"] if promotion_row is not None else "{}"
    explanation = json.loads(explanation_json or "{}")
    record_title_only_note(
        connection,
        NewTitleOnlyNote(
            paper_id=paper_id,
            topic_id=promotion_row["topic_id"] if promotion_row is not None else None,
            note_reason=NoteReason.TEXT_DID_NOT_ARRIVE,
            fused_score=promotion_row["screening_score"] if promotion_row is not None else None,
            rank_in_topic=_integer_or_none(explanation.get("rank_in_topic")),
            pool_size=_integer_or_none(explanation.get("pool_size")),
            triage_rating=_integer_or_none(explanation.get("triage_rating")),
            explanation_json=explanation_json or "{}",
        ),
        noted_at,
    )
    connection.execute(
        "UPDATE papers SET status = 'screened_out', updated_at = ? WHERE paper_id = ? AND status != 'screened_out'",
        (noted_at, paper_id),
    )


def _integer_or_none(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None
