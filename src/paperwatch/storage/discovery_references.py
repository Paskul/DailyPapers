"""Reference following (`reference_fetches`, `reference_selections`, `reference_selection_runs`,
`bibliography_identifiers`): which reviewed papers are followed, which cited works are offered to the research role,
what the role chose, and which choices were admitted to a reading.

The functions return plain values or the small frozen records defined here. Rules about hop depth, daily limits, and
who may be admitted live in `paperwatch.pipeline.discovery`; this module only reads and writes the rows.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from paperwatch.core.clock import utc_now_timestamp
from paperwatch.core.scholarly_identifiers import NormalizedIdentifier
from paperwatch.storage.jobs import REVIEW_PAPER_JOB_KIND

ADMISSION_WAITING_DAILY_CAP = "waiting_daily_cap"


# --------------------------------------------------------------------------------------------------------------------
# Hop depth and the reviewed papers whose references are followed
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LatestReviewOfPaper:
    review_id: str
    paper_id: str


def load_promotion_reason_of_paper(connection: sqlite3.Connection, paper_id: str) -> str | None:
    """Why the paper was promoted to a reading, or None if it never was."""
    row = connection.execute("SELECT promotion_reason FROM paper_promotions WHERE paper_id = ?", (paper_id,)).fetchone()
    return None if row is None else str(row["promotion_reason"])


def load_smallest_admitted_hop_depth(connection: sqlite3.Connection, paper_id: str) -> int | None:
    """The smallest citation hop depth under which the paper was admitted as a reference, or None if never."""
    depth_row = connection.execute(
        """SELECT MIN(citation_hop_depth) AS depth FROM reference_selections
           WHERE cited_paper_id = ? AND admission_status = 'admitted'""",
        (paper_id,),
    ).fetchone()
    return int(depth_row["depth"]) if depth_row["depth"] is not None else None


def load_latest_reviews_of_unwithdrawn_papers(connection: sqlite3.Connection) -> list[LatestReviewOfPaper]:
    """The newest review of each paper that is not withdrawn, newest completion first."""
    rows = connection.execute(
        """SELECT review.review_id, review.paper_id, review.completed_at FROM reviews AS review
           WHERE review.paper_id NOT IN (SELECT paper_id FROM paper_withdrawals)
             AND review.review_id = (SELECT newest.review_id FROM reviews AS newest
                                     WHERE newest.paper_id = review.paper_id
                                     ORDER BY newest.completed_at DESC, newest.review_id DESC LIMIT 1)
           ORDER BY review.completed_at DESC, review.review_id"""
    ).fetchall()
    return [LatestReviewOfPaper(review_id=row["review_id"], paper_id=row["paper_id"]) for row in rows]


def load_paper_ids_with_finished_reference_fetch(
    connection: sqlite3.Connection, final_statuses: tuple[str, ...], maximum_attempts: int
) -> set[str]:
    """Papers whose references were fetched (one of `final_statuses`) or whose fetch was tried `maximum_attempts`
    times."""
    return {
        row["citing_paper_id"]
        for row in connection.execute(
            f"""SELECT citing_paper_id FROM reference_fetches
            WHERE fetch_status IN ({", ".join("?" * len(final_statuses))}) OR attempts >= ?""",  # noqa: S608  # only ? placeholders are interpolated
            (*final_statuses, maximum_attempts),
        )
    }


def load_reference_fetch_attempts(connection: sqlite3.Connection) -> dict[str, int]:
    """Paper id -> the attempts counted so far for fetching its references (papers never tried are absent)."""
    return {
        row["citing_paper_id"]: row["attempts"]
        for row in connection.execute("SELECT citing_paper_id, attempts FROM reference_fetches")
    }


# --------------------------------------------------------------------------------------------------------------------
# The cited works offered to the research role
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CitedWorkCandidate:
    paper_id: str
    best_screening_score: float | None  # raw 0-1 score of its best topic; None if not screened yet


def list_unreviewed_cited_works(connection: sqlite3.Connection, parent_paper_id: str) -> list[CitedWorkCandidate]:
    """The catalog papers the parent cites that are not the parent, withdrawn, reviewed, promoted, or queued for a
    reading, best screening score first (unscreened last), then by paper id."""
    rows = connection.execute(
        f"""SELECT edge.cited_paper_id AS paper_id,
                   (SELECT MAX(score.unnormalized_score) FROM candidate_topic_scores AS score
                    WHERE score.paper_id = edge.cited_paper_id) AS best_screening_score
            FROM citation_edges AS edge
            WHERE edge.citing_paper_id = :parent AND edge.cited_paper_id IS NOT NULL
              AND edge.cited_paper_id != :parent
              AND edge.cited_paper_id NOT IN (SELECT paper_id FROM paper_withdrawals)
              AND edge.cited_paper_id NOT IN (SELECT paper_id FROM reviews)
              AND edge.cited_paper_id NOT IN (SELECT paper_id FROM paper_promotions)
              AND edge.cited_paper_id NOT IN (SELECT paper_id FROM jobs
                                              WHERE kind = '{REVIEW_PAPER_JOB_KIND}' AND paper_id IS NOT NULL)
            GROUP BY edge.cited_paper_id
            ORDER BY best_screening_score IS NULL, best_screening_score DESC, edge.cited_paper_id""",  # noqa: S608  # interpolates module constants only; values are bound
        {"parent": parent_paper_id},
    ).fetchall()
    return [
        CitedWorkCandidate(paper_id=row["paper_id"], best_screening_score=row["best_screening_score"]) for row in rows
    ]


def load_alias_values_of_paper(connection: sqlite3.Connection, paper_id: str, schemes: tuple[str, ...]) -> list[str]:
    """The provider ids the paper has under any of `schemes` (for example DOI and arXiv)."""
    return [
        row["provider_paper_id"]
        for row in connection.execute(
            f"SELECT provider_paper_id FROM paper_aliases WHERE paper_id = ? AND provider IN ({', '.join('?' * len(schemes))})",  # noqa: S608  # only ? placeholders are interpolated
            (paper_id, *schemes),
        )
    ]


# --------------------------------------------------------------------------------------------------------------------
# Fetching references
# --------------------------------------------------------------------------------------------------------------------


def record_openalex_alias_if_new(
    connection: sqlite3.Connection, paper_id: str, openalex_identifier: NormalizedIdentifier, discovery_route: str
) -> None:
    """Add the OpenAlex id as an alias of the paper unless it is one already. Call inside a write transaction."""
    connection.execute(
        """INSERT OR IGNORE INTO paper_aliases (provider, provider_paper_id, paper_id, asserted_by_route,
               first_seen_at) VALUES (?, ?, ?, ?, ?)""",
        (openalex_identifier.scheme, openalex_identifier.value, paper_id, discovery_route, utc_now_timestamp()),
    )


@dataclass(frozen=True)
class PendingBibliographyIdentifier:
    citing_paper_id: str
    identifier: NormalizedIdentifier
    entry_excerpt: str


def has_citation_edge_to_identifier(
    connection: sqlite3.Connection, citing_paper_id: str, identifier: NormalizedIdentifier, cited_paper_id: str | None
) -> bool:
    """The paper has an edge to the identifier, or to the catalog paper `cited_paper_id` (None matches no paper)."""
    return (
        connection.execute(
            """SELECT 1 FROM citation_edges WHERE citing_paper_id = ?
             AND ((cited_scheme = ? AND cited_value = ?) OR (cited_paper_id IS NOT NULL AND cited_paper_id = ?))
           LIMIT 1""",
            (citing_paper_id, identifier.scheme, identifier.value, cited_paper_id),
        ).fetchone()
        is not None
    )


def record_pending_bibliography_identifier(
    connection: sqlite3.Connection,
    citing_paper_id: str,
    identifier: NormalizedIdentifier,
    *,
    passage_id: str,
    entry_excerpt: str,
) -> None:
    """Store an identifier found in the paper's bibliography, to be looked up later (an existing row is kept).
    Call inside a write transaction."""
    connection.execute(
        """INSERT OR IGNORE INTO bibliography_identifiers (citing_paper_id, identifier_scheme,
               identifier_value, passage_id, entry_excerpt, confirmation_status, recorded_at)
           VALUES (?, ?, ?, ?, ?, 'pending', ?)""",
        (citing_paper_id, identifier.scheme, identifier.value, passage_id, entry_excerpt, utc_now_timestamp()),
    )


def load_pending_bibliography_identifiers(
    connection: sqlite3.Connection, citing_paper_id: str, limit: int
) -> list[PendingBibliographyIdentifier]:
    """The identifiers not looked up yet, oldest first."""
    rows = connection.execute(
        """SELECT * FROM bibliography_identifiers WHERE citing_paper_id = ? AND confirmation_status = 'pending'
           ORDER BY recorded_at, identifier_scheme, identifier_value LIMIT ?""",
        (citing_paper_id, limit),
    ).fetchall()
    return [
        PendingBibliographyIdentifier(
            citing_paper_id=row["citing_paper_id"],
            identifier=NormalizedIdentifier(row["identifier_scheme"], row["identifier_value"]),
            entry_excerpt=row["entry_excerpt"],
        )
        for row in rows
    ]


def settle_bibliography_identifier(
    connection: sqlite3.Connection,
    pending: PendingBibliographyIdentifier,
    new_status: str,
    confirmed_paper_id: str | None,
) -> None:
    """Record the outcome of looking the identifier up. Call inside a write transaction."""
    connection.execute(
        """UPDATE bibliography_identifiers SET confirmation_status = ?, confirmed_paper_id = ?, checked_at = ?
           WHERE citing_paper_id = ? AND identifier_scheme = ? AND identifier_value = ?""",
        (
            new_status,
            confirmed_paper_id,
            utc_now_timestamp(),
            pending.citing_paper_id,
            pending.identifier.scheme,
            pending.identifier.value,
        ),
    )


def count_catalogued_references(connection: sqlite3.Connection, citing_paper_id: str) -> int:
    """How many distinct catalog papers the paper cites."""
    return int(
        connection.execute(
            "SELECT COUNT(DISTINCT cited_paper_id) FROM citation_edges WHERE citing_paper_id = ? "
            "AND cited_paper_id IS NOT NULL",
            (citing_paper_id,),
        ).fetchone()[0]
    )


@dataclass(frozen=True)
class ReferenceFetchRecord:
    citing_paper_id: str
    parent_review_id: str
    citation_hop_depth: int
    fetch_status: str
    openalex_work_id: str | None
    referenced_work_count: int
    catalogued_reference_count: int
    bibliography_identifier_count: int
    last_error: str | None
    fetched_at: str | None
    updated_at: str
    counts_as_attempt: bool = True  # False when nothing was sent for the paper (a pause or a used-up budget)


def record_reference_fetch(connection: sqlite3.Connection, record: ReferenceFetchRecord) -> None:
    """Insert the fetch record, or update the paper's earlier one and count one more attempt (none when the record
    says it does not count as one). Call inside a write transaction."""
    connection.execute(
        """INSERT INTO reference_fetches (citing_paper_id, parent_review_id, citation_hop_depth, fetch_status,
               openalex_work_id, referenced_work_count, catalogued_reference_count, bibliography_identifier_count,
               attempts, last_error, fetched_at, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT (citing_paper_id) DO UPDATE SET
               parent_review_id = excluded.parent_review_id, fetch_status = excluded.fetch_status,
               openalex_work_id = COALESCE(excluded.openalex_work_id, openalex_work_id),
               referenced_work_count = excluded.referenced_work_count,
               catalogued_reference_count = excluded.catalogued_reference_count,
               bibliography_identifier_count = excluded.bibliography_identifier_count,
               attempts = attempts + excluded.attempts, last_error = excluded.last_error,
               fetched_at = COALESCE(excluded.fetched_at, fetched_at), updated_at = excluded.updated_at""",
        (
            record.citing_paper_id,
            record.parent_review_id,
            record.citation_hop_depth,
            record.fetch_status,
            record.openalex_work_id,
            record.referenced_work_count,
            record.catalogued_reference_count,
            record.bibliography_identifier_count,
            1 if record.counts_as_attempt else 0,
            record.last_error,
            record.fetched_at,
            record.updated_at,
        ),
    )


# --------------------------------------------------------------------------------------------------------------------
# Selecting references
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FetchedParentReview:
    citing_paper_id: str
    parent_review_id: str


def list_fetched_parents_without_selection(connection: sqlite3.Connection) -> list[FetchedParentReview]:
    """Parent reviews whose references were fetched and that the research role has not decided yet, oldest fetch
    first."""
    rows = connection.execute(
        """SELECT fetched.citing_paper_id, fetched.parent_review_id FROM reference_fetches AS fetched
               WHERE fetched.fetch_status = 'fetched'
                 AND fetched.parent_review_id NOT IN (SELECT parent_review_id FROM reference_selection_runs)
               ORDER BY fetched.fetched_at, fetched.citing_paper_id"""
    ).fetchall()
    return [
        FetchedParentReview(citing_paper_id=row["citing_paper_id"], parent_review_id=row["parent_review_id"])
        for row in rows
    ]


@dataclass(frozen=True)
class ParentReviewForSelection:
    review_id: str
    coverage: str
    review_json: str
    paper_title: str
    paper_first_published_date: str | None


def load_parent_review_for_selection(
    connection: sqlite3.Connection, parent_review_id: str, parent_paper_id: str
) -> ParentReviewForSelection | None:
    """The parent's review and its paper's title and first publication date, or None if the review does not exist."""
    review_row = connection.execute(
        "SELECT * FROM reviews WHERE review_id = ? AND paper_id = ?", (parent_review_id, parent_paper_id)
    ).fetchone()
    if review_row is None:
        return None
    paper_row = connection.execute(
        "SELECT title, first_published_date FROM papers WHERE paper_id = ?", (parent_paper_id,)
    ).fetchone()
    return ParentReviewForSelection(
        review_id=review_row["review_id"],
        coverage=review_row["coverage"],
        review_json=review_row["review_json"],
        paper_title=paper_row["title"],
        paper_first_published_date=paper_row["first_published_date"],
    )


@dataclass(frozen=True)
class ReferenceSelectionRunRecord:
    parent_review_id: str
    parent_paper_id: str
    job_id: str
    offered_candidate_count: int
    offered_branch_count: int
    research_output_json: str
    role_name: str | None
    prompt_version: str | None
    model_identity: str | None
    backend_build: str | None


def record_reference_selection_run(connection: sqlite3.Connection, run: ReferenceSelectionRunRecord) -> None:
    """Store that the parent's references were decided (an earlier record is kept). Call inside a write
    transaction."""
    connection.execute(
        """INSERT OR IGNORE INTO reference_selection_runs (parent_review_id, parent_paper_id, job_id,
               offered_candidate_count, offered_branch_count, research_output_json, role_name, prompt_version,
               model_identity, backend_build, completed_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            run.parent_review_id,
            run.parent_paper_id,
            run.job_id,
            run.offered_candidate_count,
            run.offered_branch_count,
            run.research_output_json,
            run.role_name,
            run.prompt_version,
            run.model_identity,
            run.backend_build,
            utc_now_timestamp(),
        ),
    )


@dataclass(frozen=True)
class ReferenceSelectionRecord:
    parent_review_id: str
    cited_paper_id: str
    parent_paper_id: str
    citation_hop_depth: int
    role_in_parent: str
    importance: int
    explanation: str
    selected_at: str


def record_waiting_reference_selection(connection: sqlite3.Connection, selection: ReferenceSelectionRecord) -> None:
    """Store a choice, waiting for the daily limit (an existing choice is kept). Call inside a write transaction."""
    connection.execute(
        """INSERT OR IGNORE INTO reference_selections (parent_review_id, cited_paper_id, parent_paper_id,
               citation_hop_depth, role_in_parent, importance, explanation, admission_status, selected_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            selection.parent_review_id,
            selection.cited_paper_id,
            selection.parent_paper_id,
            selection.citation_hop_depth,
            selection.role_in_parent,
            selection.importance,
            selection.explanation,
            ADMISSION_WAITING_DAILY_CAP,
            selection.selected_at,
        ),
    )


def count_reference_admissions_since(connection: sqlite3.Connection, since_timestamp: str) -> int:
    """How many choices were admitted at or after the timestamp."""
    return int(
        connection.execute(
            "SELECT COUNT(*) FROM reference_selections WHERE admission_status = 'admitted' AND admitted_at >= ?",
            (since_timestamp,),
        ).fetchone()[0]
    )


@dataclass(frozen=True)
class WaitingReferenceSelection:
    parent_review_id: str
    cited_paper_id: str
    citation_hop_depth: int
    importance: float


def list_waiting_reference_selections(
    connection: sqlite3.Connection, only_parent_review_id: str | None
) -> list[WaitingReferenceSelection]:
    """The choices waiting for the daily limit (of one parent review, or of all if None), most important first."""
    rows = connection.execute(
        f"""SELECT * FROM reference_selections WHERE admission_status = '{ADMISSION_WAITING_DAILY_CAP}'
              AND (:parent IS NULL OR parent_review_id = :parent)
            ORDER BY importance DESC, selected_at, parent_review_id, cited_paper_id""",  # noqa: S608  # interpolates module constants only; values are bound
        {"parent": only_parent_review_id},
    ).fetchall()
    return [
        WaitingReferenceSelection(
            parent_review_id=row["parent_review_id"],
            cited_paper_id=row["cited_paper_id"],
            citation_hop_depth=row["citation_hop_depth"],
            importance=float(row["importance"]),
        )
        for row in rows
    ]


def is_paper_reviewed(connection: sqlite3.Connection, paper_id: str) -> bool:
    return connection.execute("SELECT 1 FROM reviews WHERE paper_id = ? LIMIT 1", (paper_id,)).fetchone() is not None


def has_reading_job_in_progress(connection: sqlite3.Connection, paper_id: str) -> bool:
    """A reading job of the paper is queued or running."""
    return (
        connection.execute(
            "SELECT 1 FROM jobs WHERE kind = ? AND paper_id = ? AND status IN ('queued', 'running', 'waiting_for_batch') LIMIT 1",
            (REVIEW_PAPER_JOB_KIND, paper_id),
        ).fetchone()
        is not None
    )


def is_paper_promoted(connection: sqlite3.Connection, paper_id: str) -> bool:
    return connection.execute("SELECT 1 FROM paper_promotions WHERE paper_id = ?", (paper_id,)).fetchone() is not None


@dataclass(frozen=True)
class BestTopicScore:
    topic_id: str
    unnormalized_score: float


def load_best_topic_score(connection: sqlite3.Connection, paper_id: str) -> BestTopicScore | None:
    """The paper's highest raw topic score (ties: the smaller topic id), or None if it was never scored."""
    row = connection.execute(
        """SELECT topic_id, unnormalized_score FROM candidate_topic_scores WHERE paper_id = ?
           ORDER BY unnormalized_score DESC, topic_id LIMIT 1""",
        (paper_id,),
    ).fetchone()
    return None if row is None else BestTopicScore(row["topic_id"], row["unnormalized_score"])


def settle_reference_selection(
    connection: sqlite3.Connection,
    parent_review_id: str,
    cited_paper_id: str,
    *,
    admission_status: str,
    skip_reason: str | None,
    admitted_at: str | None,
) -> None:
    """Record whether the choice was admitted or skipped (and why). Call inside a write transaction."""
    connection.execute(
        """UPDATE reference_selections SET admission_status = ?, skip_reason = ?, admitted_at = ?
           WHERE parent_review_id = ? AND cited_paper_id = ?""",
        (admission_status, skip_reason, admitted_at, parent_review_id, cited_paper_id),
    )
