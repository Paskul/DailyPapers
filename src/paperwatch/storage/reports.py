"""Daily reports and their ranked entries (tables `reports` and `report_items`): the publication state of a report.

A report row moves from `writing` to `pending` (exact bytes saved) to `published`; the status values are defined by
`paperwatch.pipeline.reporting.report_snapshot`, which also freezes the snapshot and the entries.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class ReportPublicationState:
    """Where the publication of one report stands."""

    report_date: str
    status: str
    synthesis_status: str | None
    rendered_bytes: bytes | None  # None until the report is rendered


@dataclass(frozen=True)
class RenderedReport:
    """The exact bytes of a rendered report and how its synthesis was made."""

    rendered_bytes: bytes
    rendered_sha256: str
    synthesis_status: str
    synthesis_json: str | None  # validated writer output, only for a model synthesis
    fallback_reason: str | None


@dataclass(frozen=True)
class UnfinishedReport:
    """A report that was started (its papers are chosen) and never published."""

    report_date: str
    started_at: str
    paper_count: int
    catch_up_tries: int  # runs that tried to finish it while a later report waited (the activity log keeps 30 days)


def load_report_publication_state(connection: sqlite3.Connection, report_date: str) -> ReportPublicationState | None:
    """The report row of the date, or None before its snapshot was frozen."""
    report_row = connection.execute(
        "SELECT report_date, status, synthesis_status, rendered_bytes FROM reports WHERE report_date = ?",
        (report_date,),
    ).fetchone()
    if report_row is None:
        return None
    return ReportPublicationState(
        report_date=report_row["report_date"],
        status=report_row["status"],
        synthesis_status=report_row["synthesis_status"],
        rendered_bytes=report_row["rendered_bytes"],
    )


def save_rendered_report(
    connection: sqlite3.Connection,
    report_date: str,
    rendered_report: RenderedReport,
    *,
    from_status: str,
    to_status: str,
) -> None:
    """Save the rendered bytes and the synthesis, moving the report from `from_status` to `to_status`; a report in
    any other status is left alone. Call inside a write transaction."""
    connection.execute(
        """UPDATE reports SET status = ?, rendered_bytes = ?, rendered_sha256 = ?, synthesis_status = ?,
               synthesis_json = ?, fallback_reason = ?
           WHERE report_date = ? AND status = ?""",
        (
            to_status,
            rendered_report.rendered_bytes,
            rendered_report.rendered_sha256,
            rendered_report.synthesis_status,
            rendered_report.synthesis_json,
            rendered_report.fallback_reason,
            report_date,
            from_status,
        ),
    )


def mark_report_published(connection: sqlite3.Connection, report_date: str, *, status: str, published_at: str) -> None:
    """Set the report's published status and time. A single autocommit statement; opens no transaction."""
    connection.execute(
        "UPDATE reports SET status = ?, published_at = ? WHERE report_date = ?", (status, published_at, report_date)
    )


def load_report_review_ids(connection: sqlite3.Connection, report_date: str) -> list[str]:
    """The review of every entry of the report, in rank order."""
    return [
        str(row["review_id"])
        for row in connection.execute(
            "SELECT review_id FROM report_items WHERE report_date = ? ORDER BY rank", (report_date,)
        )
    ]


def load_previously_reported_review_ids(connection: sqlite3.Connection, report_date: str) -> list[str]:
    """For the report's update entries, the reviews that earlier reports used."""
    return [
        str(row["previous_review_id"])
        for row in connection.execute(
            "SELECT previous_review_id FROM report_items WHERE report_date = ? AND previous_review_id IS NOT NULL",
            (report_date,),
        )
    ]


def load_published_report_dates(connection: sqlite3.Connection) -> list[str]:
    return [
        str(row["report_date"])
        for row in connection.execute("SELECT report_date FROM reports WHERE status = 'published'")
    ]


def load_report_dates_being_written(
    connection: sqlite3.Connection, is_writer_alive: Callable[[str | None], bool]
) -> frozenset[str]:
    """The dates of the reports that a live process is writing now. `is_writer_alive` tells from a process token
    whether its process lives (paperwatch.storage.process_liveness)."""
    return frozenset(
        str(run_row["report_date"])
        for run_row in connection.execute(
            """SELECT json_extract(detail_json, '$.report_date') AS report_date, process_token FROM activity_log
               WHERE finished_at IS NULL AND component = 'report' AND step = 'run'"""
        )
        if is_writer_alive(run_row["process_token"])
    )


def load_unfinished_reports(
    connection: sqlite3.Connection, is_writer_alive: Callable[[str | None], bool] | None = None
) -> list[UnfinishedReport]:
    """The reports that were started and never published, oldest first. With `is_writer_alive`, a report that a live
    process is writing now is left out (load_report_dates_being_written)."""
    dates_being_written = (
        load_report_dates_being_written(connection, is_writer_alive) if is_writer_alive is not None else frozenset()
    )
    return [
        UnfinishedReport(
            report_date=row["report_date"],
            started_at=row["created_at"],
            paper_count=row["paper_count"],
            catch_up_tries=row["catch_up_tries"],
        )
        for row in connection.execute(
            """SELECT report.report_date, report.created_at,
                      (SELECT COUNT(*) FROM report_items AS item WHERE item.report_date = report.report_date)
                          AS paper_count,
                      (SELECT COUNT(*) FROM activity_log AS run
                       WHERE run.component = 'report' AND run.step = 'run' AND run.parent_activity_id IS NULL
                         AND json_extract(run.detail_json, '$.catch_up') = 1
                         AND json_extract(run.detail_json, '$.report_date') = report.report_date) AS catch_up_tries
               FROM reports AS report WHERE report.status != 'published' ORDER BY report.report_date"""
        )
        if row["report_date"] not in dates_being_written
    ]
