"""What a daily report's snapshot reads and saves: the latest completed reviews, the window statistics, the
corrections due, and the frozen `reports` / `report_items` rows (tables `reports`, `report_items`,
`paper_withdrawals`; read-only on `reviews`, `papers`, `comparisons`, `jobs`, `service_state`, `source_checkpoints`).

`paperwatch.pipeline.reporting.report_snapshot` decides what the numbers mean and freezes the snapshot in one write
transaction; the functions here only read or write rows. A "window" is a pair of stored UTC timestamps
(exclusive start, inclusive end).
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass


@dataclass(frozen=True)
class LatestReviewForReport:
    """A paper's newest completed review as of a cutoff, with what the selection and the revision check need."""

    paper_id: str
    review_id: str
    coverage: str
    first_published_date: str | None
    discovered_at: str
    promotion_reason: str | None  # None when the paper was never promoted
    review_json: str
    source_text_sha256: str | None
    review_input_key: str
    edition_id: str  # the version of the paper the review read
    completed_at: str


@dataclass(frozen=True)
class PreviousReportItem:
    """The most recent earlier report entry of a paper."""

    review_id: str
    report_date: str
    reading_priority: int | None


@dataclass(frozen=True)
class ComparisonReportRecord:
    """A saved comparison with the titles of the two papers it compares (untrusted text)."""

    topic_id: str
    topic_key: str  # the user's name of the topic, for display
    lower_review_id: str
    higher_review_id: str
    lower_title: str
    higher_title: str
    comparison_json: str


@dataclass(frozen=True)
class NewReportRow:
    """The `reports` row written when a snapshot is frozen."""

    report_date: str
    scheduled_cutoff_at: str
    cutoff_at: str
    published_early: bool
    status: str
    output_path: str
    snapshot_json: str
    created_at: str


@dataclass(frozen=True)
class NewReportItemRow:
    """One `report_items` row written when a snapshot is frozen."""

    report_date: str
    rank: int
    paper_id: str
    review_id: str
    entry_label: str
    reading_priority: int | None
    best_topic_id: str | None
    previous_review_id: str | None
    previous_report_date: str | None
    revision_changes_json: str


@dataclass(frozen=True)
class FrozenReportRow:
    """The `reports` columns a rerun needs to rebuild the snapshot."""

    scheduled_cutoff_at: str
    cutoff_at: str
    published_early: bool
    snapshot_json: str | None


@dataclass(frozen=True)
class FrozenReportItemRow:
    """One frozen `report_items` row with the coverage of its review."""

    rank: int
    paper_id: str
    review_id: str
    entry_label: str
    reading_priority: int | None
    best_topic_id: str | None
    coverage: str
    previous_review_id: str | None
    previous_report_date: str | None
    revision_changes_json: str


@dataclass(frozen=True)
class PreviousReportWindowEnd:
    """The report before a date: where the statistics window starts."""

    report_date: str
    cutoff_at: str


@dataclass(frozen=True)
class ReviewCompletedInWindow:
    """A paper's latest review at the cutoff, completed in the window, with the paper's title (untrusted text) and
    date, and its withdrawal notice when a provider reported one."""

    review_id: str
    paper_id: str
    title: str
    first_published_date: str | None
    withdrawal_notice_kind: str | None  # withdrawn | retracted | None


@dataclass(frozen=True)
class NewReleaseCandidateReview:
    """A paper's latest review at the cutoff, completed in the window, with what classifies the paper as a new
    release."""

    review_id: str
    paper_id: str
    first_published_date: str | None
    discovered_at: str


@dataclass(frozen=True)
class BlockedSearchCheckpoint:
    """A search whose coverage was blocked inside a window."""

    search_key: str
    stop_reason: str | None


@dataclass(frozen=True)
class PendingWithdrawalCorrection:
    """A withdrawn or retracted paper that an earlier report recommended and no report has corrected yet."""

    paper_id: str
    title: str
    notice_kind: str
    detected_at: str
    first_reported_on: str


def load_latest_reviews_for_report(connection: sqlite3.Connection, cutoff_at: str) -> list[LatestReviewForReport]:
    """The newest review (completed at or before the cutoff) of every paper that is not withdrawn."""
    return [
        LatestReviewForReport(
            paper_id=row["paper_id"],
            review_id=row["review_id"],
            coverage=row["coverage"],
            first_published_date=row["first_published_date"],
            discovered_at=row["discovered_at"],
            promotion_reason=row["promotion_reason"],
            review_json=row["review_json"],
            source_text_sha256=row["source_text_sha256"],
            review_input_key=row["review_input_key"],
            edition_id=row["edition_id"],
            completed_at=row["completed_at"],
        )
        for row in connection.execute(
            """SELECT review.*, paper.first_published_date, paper.discovered_at, promotion.promotion_reason
               FROM reviews AS review
               JOIN papers AS paper ON paper.paper_id = review.paper_id
               LEFT JOIN paper_promotions AS promotion ON promotion.paper_id = review.paper_id
               WHERE review.completed_at <= :cutoff
                 AND review.paper_id NOT IN (SELECT paper_id FROM paper_withdrawals)
                 AND review.review_id = (SELECT newest.review_id FROM reviews AS newest
                                         WHERE newest.paper_id = review.paper_id AND newest.completed_at <= :cutoff
                                         ORDER BY newest.completed_at DESC, newest.review_id DESC LIMIT 1)""",
            {"cutoff": cutoff_at},
        ).fetchall()
    ]


def load_previous_report_item(
    connection: sqlite3.Connection, paper_id: str, report_date: str
) -> PreviousReportItem | None:
    """The paper's entry in the latest published report dated before `report_date`, or None. A later report is never
    "previous": a catch-up report for an earlier date compares only with what was reported before that date. Nor is
    a report that was never published: nobody has seen what it chose."""
    row = connection.execute(
        """SELECT item.review_id, item.report_date, item.reading_priority FROM report_items AS item
           JOIN reports AS report ON report.report_date = item.report_date
           WHERE item.paper_id = ? AND item.report_date < ? AND report.status = 'published'
           ORDER BY item.report_date DESC LIMIT 1""",
        (paper_id, report_date),
    ).fetchone()
    if row is None:
        return None
    return PreviousReportItem(
        review_id=row["review_id"], report_date=row["report_date"], reading_priority=row["reading_priority"]
    )


def load_comparison_report_record(connection: sqlite3.Connection, comparison_id: str) -> ComparisonReportRecord | None:
    """A saved comparison and the titles of its two papers, or None when it does not exist."""
    row = connection.execute(
        """SELECT comparison.*, topic.topic_key, lower_paper.title AS lower_title, higher_paper.title AS higher_title
           FROM comparisons AS comparison
           JOIN topics AS topic ON topic.topic_id = comparison.topic_id
           JOIN reviews AS lower_review ON lower_review.review_id = comparison.lower_review_id
           JOIN papers AS lower_paper ON lower_paper.paper_id = lower_review.paper_id
           JOIN reviews AS higher_review ON higher_review.review_id = comparison.higher_review_id
           JOIN papers AS higher_paper ON higher_paper.paper_id = higher_review.paper_id
           WHERE comparison.comparison_id = ?""",
        (comparison_id,),
    ).fetchone()
    if row is None:
        return None
    return ComparisonReportRecord(
        topic_id=row["topic_id"],
        topic_key=row["topic_key"],
        lower_review_id=row["lower_review_id"],
        higher_review_id=row["higher_review_id"],
        lower_title=row["lower_title"],
        higher_title=row["higher_title"],
        comparison_json=row["comparison_json"],
    )


def mark_withdrawals_corrected(connection: sqlite3.Connection, report_date: str, paper_ids: list[str]) -> None:
    """Record that the report of `report_date` announces the correction of each paper
    (load_pending_withdrawal_corrections found that no published report does). Call inside a write transaction."""
    connection.executemany(
        "UPDATE paper_withdrawals SET correction_report_date = ? WHERE paper_id = ?",
        [(report_date, paper_id) for paper_id in paper_ids],
    )


def insert_report_row(connection: sqlite3.Connection, report: NewReportRow) -> None:
    """Add the report row of a frozen snapshot. Call inside a write transaction."""
    connection.execute(
        """INSERT INTO reports (report_date, scheduled_cutoff_at, cutoff_at, published_early, status, output_path,
               snapshot_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            report.report_date,
            report.scheduled_cutoff_at,
            report.cutoff_at,
            int(report.published_early),
            report.status,
            report.output_path,
            report.snapshot_json,
            report.created_at,
        ),
    )


def insert_report_items(connection: sqlite3.Connection, items: list[NewReportItemRow]) -> None:
    """Add the ranked entries of a frozen snapshot. Call inside a write transaction."""
    connection.executemany(
        """INSERT INTO report_items (report_date, rank, paper_id, review_id, entry_label, reading_priority,
               best_topic_id, previous_review_id, previous_report_date, revision_changes_json)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        [
            (
                item.report_date,
                item.rank,
                item.paper_id,
                item.review_id,
                item.entry_label,
                item.reading_priority,
                item.best_topic_id,
                item.previous_review_id,
                item.previous_report_date,
                item.revision_changes_json,
            )
            for item in items
        ],
    )


def load_frozen_report_row(connection: sqlite3.Connection, report_date: str) -> FrozenReportRow:
    """The frozen report row of the date; raises LookupError when no snapshot was frozen for it."""
    row = connection.execute(
        "SELECT scheduled_cutoff_at, cutoff_at, published_early, snapshot_json FROM reports WHERE report_date = ?",
        (report_date,),
    ).fetchone()
    if row is None:
        raise LookupError(f"no report snapshot for {report_date}")
    return FrozenReportRow(
        scheduled_cutoff_at=row["scheduled_cutoff_at"],
        cutoff_at=row["cutoff_at"],
        published_early=bool(row["published_early"]),
        snapshot_json=row["snapshot_json"],
    )


def load_frozen_report_items(connection: sqlite3.Connection, report_date: str) -> list[FrozenReportItemRow]:
    """The frozen entries of a report in rank order, each with its review's coverage."""
    return [
        FrozenReportItemRow(
            rank=row["rank"],
            paper_id=row["paper_id"],
            review_id=row["review_id"],
            entry_label=row["entry_label"],
            reading_priority=row["reading_priority"],
            best_topic_id=row["best_topic_id"],
            coverage=row["coverage"],
            previous_review_id=row["previous_review_id"],
            previous_report_date=row["previous_report_date"],
            revision_changes_json=row["revision_changes_json"],
        )
        for row in connection.execute(
            """SELECT item.*, review.coverage FROM report_items AS item
               JOIN reviews AS review ON review.review_id = item.review_id
               WHERE item.report_date = ? ORDER BY item.rank""",
            (report_date,),
        )
    ]


def load_report_before(connection: sqlite3.Connection, report_date: str) -> PreviousReportWindowEnd | None:
    """The latest published report dated before `report_date`, or None for the first report."""
    row = connection.execute(
        """SELECT report_date, cutoff_at FROM reports WHERE report_date < ? AND status = 'published'
           ORDER BY report_date DESC LIMIT 1""",
        (report_date,),
    ).fetchone()
    return None if row is None else PreviousReportWindowEnd(report_date=row["report_date"], cutoff_at=row["cutoff_at"])


def count_papers_discovered_in_window(connection: sqlite3.Connection, window: tuple[str, str]) -> int:
    return int(
        connection.execute(
            "SELECT COUNT(*) FROM papers WHERE discovered_at > ? AND discovered_at <= ?", window
        ).fetchone()[0]
    )


def count_papers_screened_in_window(connection: sqlite3.Connection, window: tuple[str, str]) -> int:
    return int(
        connection.execute(
            "SELECT COUNT(DISTINCT paper_id) FROM candidate_topic_scores WHERE scored_at > ? AND scored_at <= ?", window
        ).fetchone()[0]
    )


def count_reviews_completed_in_window(connection: sqlite3.Connection, window: tuple[str, str]) -> int:
    return int(
        connection.execute(
            "SELECT COUNT(*) FROM reviews WHERE completed_at > ? AND completed_at <= ?", window
        ).fetchone()[0]
    )


def count_papers_in_catalog(connection: sqlite3.Connection, cutoff_at: str) -> int:
    """The papers known at `cutoff_at`: a report written late does not count what was found after its cutoff."""
    return int(connection.execute("SELECT COUNT(*) FROM papers WHERE discovered_at <= ?", (cutoff_at,)).fetchone()[0])


def count_reviews_completed_by(connection: sqlite3.Connection, cutoff_at: str) -> int:
    return int(connection.execute("SELECT COUNT(*) FROM reviews WHERE completed_at <= ?", (cutoff_at,)).fetchone()[0])


def count_unfinished_jobs(connection: sqlite3.Connection, cutoff_at: str) -> int:
    """Jobs that were queued or running at `cutoff_at`: created by then and not yet finished or failed by then."""
    return int(
        connection.execute(
            """SELECT COUNT(*) FROM jobs WHERE created_at <= ?
                   AND (status IN ('queued', 'running', 'waiting_for_batch') OR updated_at > ?)""",
            (cutoff_at, cutoff_at),
        ).fetchone()[0]
    )


def count_failed_jobs(connection: sqlite3.Connection, cutoff_at: str) -> int:
    """Jobs that had failed for good by `cutoff_at`."""
    return int(
        connection.execute(
            "SELECT COUNT(*) FROM jobs WHERE status = 'failed' AND updated_at <= ?", (cutoff_at,)
        ).fetchone()[0]
    )


def load_reviews_completed_in_window_with_release_facts(
    connection: sqlite3.Connection, window: tuple[str, str]
) -> list[NewReleaseCandidateReview]:
    """For each paper whose latest review at the window's end (the cutoff) was completed in the window: that review
    and the paper's dates. Withdrawn papers are left out, as the report's selection leaves them out."""
    return [
        NewReleaseCandidateReview(
            review_id=row["review_id"],
            paper_id=row["paper_id"],
            first_published_date=row["first_published_date"],
            discovered_at=row["discovered_at"],
        )
        for row in connection.execute(
            """SELECT review.review_id, review.paper_id, paper.first_published_date, paper.discovered_at
               FROM reviews AS review JOIN papers AS paper ON paper.paper_id = review.paper_id
               WHERE review.completed_at > :window_start AND review.completed_at <= :cutoff
                 AND review.paper_id NOT IN (SELECT paper_id FROM paper_withdrawals)
                 AND review.review_id = (SELECT newest.review_id FROM reviews AS newest
                                         WHERE newest.paper_id = review.paper_id AND newest.completed_at <= :cutoff
                                         ORDER BY newest.completed_at DESC, newest.review_id DESC LIMIT 1)
               ORDER BY review.paper_id""",
            {"window_start": window[0], "cutoff": window[1]},
        )
    ]


def load_latest_reviews_completed_in_window(
    connection: sqlite3.Connection, window: tuple[str, str]
) -> list[ReviewCompletedInWindow]:
    """For each paper whose latest review at the window's end (the cutoff) was completed in the window: that review,
    withdrawn and retracted papers included (with their notice), by paper id."""
    return [
        ReviewCompletedInWindow(
            review_id=row["review_id"],
            paper_id=row["paper_id"],
            title=row["title"],
            first_published_date=row["first_published_date"],
            withdrawal_notice_kind=row["notice_kind"],
        )
        for row in connection.execute(
            """SELECT review.review_id, review.paper_id, paper.title, paper.first_published_date,
                      withdrawal.notice_kind
               FROM reviews AS review JOIN papers AS paper ON paper.paper_id = review.paper_id
               LEFT JOIN paper_withdrawals AS withdrawal ON withdrawal.paper_id = review.paper_id
               WHERE review.completed_at > :window_start AND review.completed_at <= :cutoff
                 AND review.review_id = (SELECT newest.review_id FROM reviews AS newest
                                         WHERE newest.paper_id = review.paper_id AND newest.completed_at <= :cutoff
                                         ORDER BY newest.completed_at DESC, newest.review_id DESC LIMIT 1)
               ORDER BY review.paper_id""",
            {"window_start": window[0], "cutoff": window[1]},
        )
    ]


def load_service_names_with_prefix(connection: sqlite3.Connection, prefix: str) -> list[str]:
    """Names in `service_state` that start with the prefix, in name order."""
    return [
        row["service"]
        for row in connection.execute(
            "SELECT service FROM service_state WHERE service LIKE ? || '%' ORDER BY service", (prefix,)
        )
    ]


def load_blocked_searches_in_window(
    connection: sqlite3.Connection, window: tuple[str, str]
) -> list[BlockedSearchCheckpoint]:
    """Searches whose coverage was blocked and whose checkpoint was updated inside the window."""
    return [
        BlockedSearchCheckpoint(search_key=row["search_key"], stop_reason=row["stop_reason"])
        for row in connection.execute(
            """SELECT search_key, stop_reason FROM source_checkpoints WHERE coverage_status = 'blocked'
                   AND updated_at > ? AND updated_at <= ? ORDER BY search_key""",
            window,
        )
    ]


def load_comparison_ids_involving_reviews(
    connection: sqlite3.Connection, review_ids: list[str], cutoff_at: str
) -> tuple[str, ...]:
    """Completed comparisons (as of the cutoff) in which one of the reviews takes part."""
    if not review_ids:
        return ()
    placeholders = ", ".join("?" for _ in review_ids)
    return tuple(
        row["comparison_id"]
        for row in connection.execute(
            f"""SELECT comparison_id FROM comparisons WHERE completed_at <= ?
            AND (lower_review_id IN ({placeholders}) OR higher_review_id IN ({placeholders}))
            ORDER BY completed_at, comparison_id""",  # noqa: S608  # only ? placeholders are interpolated
            (cutoff_at, *review_ids, *review_ids),
        )
    )


def load_pending_withdrawal_corrections(
    connection: sqlite3.Connection, report_date: str
) -> list[PendingWithdrawalCorrection]:
    """Withdrawn or retracted papers that an earlier report recommended and no report has corrected yet. Only a
    published report counts on either side: one that was started and never published told nobody."""
    return [
        PendingWithdrawalCorrection(
            paper_id=row["paper_id"],
            title=row["title"],
            notice_kind=row["notice_kind"],
            detected_at=row["detected_at"],
            first_reported_on=row["first_reported_on"],
        )
        for row in connection.execute(
            """SELECT withdrawal.paper_id, paper.title, withdrawal.notice_kind, withdrawal.detected_at,
                      MIN(item.report_date) AS first_reported_on
               FROM paper_withdrawals AS withdrawal
               JOIN report_items AS item ON item.paper_id = withdrawal.paper_id
               JOIN reports AS report ON report.report_date = item.report_date AND report.status = 'published'
               JOIN papers AS paper ON paper.paper_id = withdrawal.paper_id
               WHERE item.report_date < ?
                 AND NOT EXISTS (SELECT 1 FROM reports AS correcting
                                 WHERE correcting.report_date = withdrawal.correction_report_date
                                   AND correcting.status = 'published')
               GROUP BY withdrawal.paper_id ORDER BY first_reported_on, withdrawal.paper_id""",
            (report_date,),
        )
    ]
