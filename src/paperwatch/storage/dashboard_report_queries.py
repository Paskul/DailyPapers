"""Read models for the dashboard's reports: the list of daily reports, and one report with its items as data."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass


@dataclass(frozen=True)
class ReportSummary:
    report_date: str
    status: str  # writing | pending | published
    published_early: bool
    scheduled_cutoff_at: str
    cutoff_at: str
    synthesis_status: str | None  # model | fallback | not_needed
    created_at: str
    published_at: str | None
    item_count: int


@dataclass(frozen=True)
class ReportDetail:
    summary: ReportSummary
    synthesis_json: str | None  # the writer role's validated output (untrusted model text)
    fallback_reason: str | None


@dataclass(frozen=True)
class ReportItemRecord:
    rank: int
    paper_id: str
    title: str
    review_id: str
    entry_label: str  # new_release | older | reference | update | undated | reassessed
    reading_priority: int | None
    best_topic_key: str | None
    previous_review_id: str | None
    previous_report_date: str | None
    revision_changes_json: str
    one_sentence_summary: str | None
    coverage: str  # full_text | partial_text | abstract_only
    review_json: str  # the reported reading (untrusted model text)
    arxiv_id: str | None
    doi: str | None


REPORT_SUMMARY_SELECT = """SELECT report.report_date, report.status, report.published_early,
       report.scheduled_cutoff_at, report.cutoff_at, report.synthesis_status, report.created_at, report.published_at,
       (SELECT COUNT(*) FROM report_items AS item WHERE item.report_date = report.report_date) AS item_count"""


def _summary_from_row(row: sqlite3.Row) -> ReportSummary:
    return ReportSummary(
        report_date=row["report_date"],
        status=row["status"],
        published_early=bool(row["published_early"]),
        scheduled_cutoff_at=row["scheduled_cutoff_at"],
        cutoff_at=row["cutoff_at"],
        synthesis_status=row["synthesis_status"],
        created_at=row["created_at"],
        published_at=row["published_at"],
        item_count=int(row["item_count"]),
    )


def load_report_summaries(
    connection: sqlite3.Connection, *, before_report_date: str | None, limit: int
) -> list[ReportSummary]:
    """Reports newest first, starting below `before_report_date` (the page cursor)."""
    return [
        _summary_from_row(row)
        for row in connection.execute(
            REPORT_SUMMARY_SELECT
            + """ FROM reports AS report WHERE (? IS NULL OR report.report_date < ?)
                  ORDER BY report.report_date DESC LIMIT ?""",
            (before_report_date, before_report_date, limit),
        )
    ]


def load_report_detail(connection: sqlite3.Connection, report_date: str) -> ReportDetail | None:
    row = connection.execute(
        REPORT_SUMMARY_SELECT + ", report.synthesis_json, report.fallback_reason FROM reports AS report "
        "WHERE report.report_date = ?",
        (report_date,),
    ).fetchone()
    if row is None:
        return None
    return ReportDetail(_summary_from_row(row), row["synthesis_json"], row["fallback_reason"])


def load_report_items(connection: sqlite3.Connection, report_date: str) -> list[ReportItemRecord]:
    """Every item of one report, by rank (a report holds at most a few dozen)."""
    return [
        ReportItemRecord(
            rank=int(row["rank"]),
            paper_id=row["paper_id"],
            title=row["title"],
            review_id=row["review_id"],
            entry_label=row["entry_label"],
            reading_priority=row["reading_priority"],
            best_topic_key=row["topic_key"],
            previous_review_id=row["previous_review_id"],
            previous_report_date=row["previous_report_date"],
            revision_changes_json=row["revision_changes_json"],
            one_sentence_summary=row["one_sentence_summary"],
            coverage=row["coverage"],
            review_json=row["review_json"],
            arxiv_id=row["arxiv_id"],
            doi=row["doi"],
        )
        for row in connection.execute(
            """SELECT item.*, paper.title, topic.topic_key, review.coverage, review.review_json,
                      (SELECT alias.provider_paper_id FROM paper_aliases AS alias
                        WHERE alias.paper_id = paper.paper_id AND alias.provider = 'arxiv' LIMIT 1) AS arxiv_id,
                      (SELECT alias.provider_paper_id FROM paper_aliases AS alias
                        WHERE alias.paper_id = paper.paper_id AND alias.provider = 'doi' LIMIT 1) AS doi,
                      json_extract(review.review_json, '$.one_sentence_summary') AS one_sentence_summary
               FROM report_items AS item
               JOIN papers AS paper ON paper.paper_id = item.paper_id
               JOIN reviews AS review ON review.review_id = item.review_id
               LEFT JOIN topics AS topic ON topic.topic_id = item.best_topic_id
               WHERE item.report_date = ? ORDER BY item.rank""",
            (report_date,),
        )
    ]


def load_published_report_dates_from(connection: sqlite3.Connection, first_report_date: str) -> frozenset[str]:
    """The dates from `first_report_date` on whose report is published: `report` does nothing for them any more."""
    return frozenset(
        str(row[0])
        for row in connection.execute(
            "SELECT report_date FROM reports WHERE status = 'published' AND report_date >= ?", (first_report_date,)
        )
    )
