"""Counts and summaries over the whole database for `paperwatch status`.

Each function answers one question about the catalog, the job queue, reviews, references, search coverage, source
texts, or the last report. They only read, and return plain values or frozen dataclasses.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass


@dataclass(frozen=True)
class UnresolvedPossibleMatch:
    first_paper_id: str
    second_paper_id: str
    match_reason: str


@dataclass(frozen=True)
class JobGroupSummary:
    """The jobs of one kind in one status; `oldest_due_at` is the earliest due time among them."""

    kind: str
    status: str
    job_count: int
    oldest_due_at: str | None


@dataclass(frozen=True)
class FailedJobSummary:
    job_id: str
    paper_id: str | None
    last_error_component: str | None
    last_error: str | None


@dataclass(frozen=True)
class SuccessfulModelCall:
    role_name: str
    prompt_version: str
    model_identity: str
    backend_build: str | None
    started_at: str


@dataclass(frozen=True)
class PromotionGroupCount:
    """Promotions of one reason for one topic; `topic_id` is '-' for promotions without a topic."""

    promotion_reason: str
    topic_id: str
    promotion_count: int


@dataclass(frozen=True)
class ProviderFetchSummary:
    """The last successful fetch from a provider and the last failure, if any."""

    provider_name: str
    last_success_at: str
    last_failure_at: str | None


@dataclass(frozen=True)
class ReadingPriorityCounts:
    """Reviews scored on the 0-100 priority scale for an active topic: how many, and how many reached the minimum
    reading priority for their best topic."""

    assessed_review_count: int
    at_or_above_minimum_count: int


@dataclass(frozen=True)
class CitationEdgeCounts:
    edge_count: int
    unresolved_edge_count: int  # the cited paper is not in the catalog


@dataclass(frozen=True)
class SourceTextGroupCount:
    acquisition_status: str
    extraction_status: str
    edition_count: int


@dataclass(frozen=True)
class LastReportSummary:
    report_date: str
    status: str
    output_path: str
    synthesis_status: str | None
    paper_count: int


def count_papers_by_status(connection: sqlite3.Connection) -> list[tuple[str, int]]:
    """(status, paper count) pairs ordered by status."""
    return [
        (row["status"], row["paper_count"])
        for row in connection.execute(
            "SELECT status, COUNT(*) AS paper_count FROM papers GROUP BY status ORDER BY status"
        )
    ]


def count_paper_editions(connection: sqlite3.Connection) -> int:
    return int(connection.execute("SELECT COUNT(*) FROM paper_editions").fetchone()[0])


def count_paper_aliases(connection: sqlite3.Connection) -> int:
    return int(connection.execute("SELECT COUNT(*) FROM paper_aliases").fetchone()[0])


def load_unresolved_possible_matches(connection: sqlite3.Connection) -> list[UnresolvedPossibleMatch]:
    return [
        UnresolvedPossibleMatch(row["first_paper_id"], row["second_paper_id"], row["match_reason"])
        for row in connection.execute(
            """SELECT first_paper_id, second_paper_id, match_reason FROM paper_possible_matches
               WHERE resolution = 'unresolved' ORDER BY detected_at, first_paper_id"""
        )
    ]


def summarize_jobs_by_kind_and_status(connection: sqlite3.Connection) -> list[JobGroupSummary]:
    return [
        JobGroupSummary(row["kind"], row["status"], row["job_count"], row["oldest_due"])
        for row in connection.execute(
            """SELECT kind, status, COUNT(*) AS job_count, MIN(due_at) AS oldest_due FROM jobs
               GROUP BY kind, status ORDER BY kind, status"""
        )
    ]


def count_running_jobs_with_expired_lease(connection: sqlite3.Connection, moment_timestamp: str) -> int:
    """Running jobs whose lease ended at or before `moment_timestamp` (a stored UTC timestamp)."""
    return int(
        connection.execute(
            "SELECT COUNT(*) FROM jobs WHERE status = 'running' AND lease_expires_at <= ?", (moment_timestamp,)
        ).fetchone()[0]
    )


def load_most_recently_failed_jobs(connection: sqlite3.Connection, limit: int) -> list[FailedJobSummary]:
    return [
        FailedJobSummary(row["job_id"], row["paper_id"], row["last_error_component"], row["last_error"])
        for row in connection.execute(
            """SELECT job_id, paper_id, last_error_component, last_error FROM jobs
               WHERE status = 'failed' ORDER BY updated_at DESC LIMIT ?""",
            (limit,),
        )
    ]


def count_reviews_by_coverage(connection: sqlite3.Connection) -> list[tuple[str, int]]:
    """(coverage, review count) pairs, in the order the database returns the groups."""
    return [
        (row["coverage"], row["review_count"])
        for row in connection.execute("SELECT coverage, COUNT(*) AS review_count FROM reviews GROUP BY coverage")
    ]


def load_last_successful_model_call(connection: sqlite3.Connection) -> SuccessfulModelCall | None:
    row = connection.execute(
        """SELECT role_name, prompt_version, model_identity, backend_build, started_at FROM model_calls
           WHERE outcome = 'ok' ORDER BY started_at DESC LIMIT 1"""
    ).fetchone()
    if row is None:
        return None
    return SuccessfulModelCall(
        row["role_name"], row["prompt_version"], row["model_identity"], row["backend_build"], row["started_at"]
    )


def count_papers_with_topic_scores(connection: sqlite3.Connection) -> int:
    return int(connection.execute("SELECT COUNT(DISTINCT paper_id) FROM candidate_topic_scores").fetchone()[0])


def count_waiting_papers_without_topic_score(connection: sqlite3.Connection) -> int:
    return int(
        connection.execute(
            """SELECT COUNT(*) FROM papers WHERE status = 'waiting_input'
                 AND paper_id NOT IN (SELECT paper_id FROM candidate_topic_scores)"""
        ).fetchone()[0]
    )


def count_promotions_by_reason_and_topic_since(
    connection: sqlite3.Connection, since_timestamp: str
) -> list[PromotionGroupCount]:
    return [
        PromotionGroupCount(row["promotion_reason"], row["topic_id"], row["promotion_count"])
        for row in connection.execute(
            """SELECT promotion_reason, COALESCE(topic_id, '-') AS topic_id, COUNT(*) AS promotion_count
               FROM paper_promotions WHERE promoted_at >= ? GROUP BY promotion_reason, topic_id
               ORDER BY promotion_reason, topic_id""",
            (since_timestamp,),
        )
    ]


def load_last_fetch_per_provider(connection: sqlite3.Connection) -> list[ProviderFetchSummary]:
    """For every provider with a successful fetch (`ok` or `not_modified`): when, and its latest real failure."""
    return [
        ProviderFetchSummary(row["provider_name"], row["last_success"], row["last_failure"])
        for row in connection.execute(
            """SELECT provider_name, MAX(started_at) AS last_success,
                      (SELECT MAX(failure.started_at) FROM outbound_requests AS failure
                       WHERE failure.provider_name = request.provider_name
                         AND failure.outcome NOT IN ('ok', 'redirect', 'not_modified', 'not_found')) AS last_failure
               FROM outbound_requests AS request WHERE outcome IN ('ok', 'not_modified')
               GROUP BY provider_name ORDER BY provider_name"""
        )
    ]


def load_service_names_with_prefix(connection: sqlite3.Connection, service_name_prefix: str) -> list[str]:
    return [
        row["service"]
        for row in connection.execute(
            "SELECT service FROM service_state WHERE service LIKE ? || '%' ORDER BY service", (service_name_prefix,)
        )
    ]


def summarize_reading_priorities(connection: sqlite3.Connection, minimum_priority: int) -> ReadingPriorityCounts:
    """Count the reviews that have an assessment for an active topic, and those whose best topic score reaches
    `minimum_priority`. Only the latest assessment of a review for a topic counts: an earlier one was made against a
    definition the topic no longer has."""
    row = connection.execute(
        """SELECT COUNT(*) AS assessed, SUM(best_score >= ?) AS reaching_minimum FROM (
               SELECT review_id, MAX(topic_score) AS best_score FROM (
                   SELECT assessment.review_id, assessment.topic_score,
                          ROW_NUMBER() OVER (PARTITION BY assessment.review_id, assessment.topic_id
                                             ORDER BY assessment.assessed_at DESC, assessment.rowid DESC) AS recency
                   FROM review_topic_assessments AS assessment
                   JOIN topics ON topics.topic_id = assessment.topic_id
                   WHERE topics.status = 'active')
               WHERE recency = 1 GROUP BY review_id)""",
        (minimum_priority,),
    ).fetchone()
    return ReadingPriorityCounts(row["assessed"], row["reaching_minimum"] or 0)


@dataclass(frozen=True)
class UnusedBatchResults:
    """Paid batch answers that no reading used: how many, and what they cost."""

    request_count: int
    cost_usd: float


def summarize_unused_paid_batch_results(
    connection: sqlite3.Connection, *, waited_since_timestamp: str
) -> UnusedBatchResults:
    """Succeeded batch requests with a cost that no role call has used, although their job has ended or they have
    waited since `waited_since_timestamp`. A result that arrived minutes ago for a job about to run is not counted."""
    row = connection.execute(
        """SELECT COUNT(*) AS unused, COALESCE(SUM(request.cost_usd), 0.0) AS cost
           FROM batch_requests AS request JOIN jobs ON jobs.job_id = request.job_id
           WHERE request.status = 'succeeded' AND request.consumed_at IS NULL AND request.cost_usd > 0
             AND (jobs.status IN ('done', 'failed') OR request.result_at < ?)""",
        (waited_since_timestamp,),
    ).fetchone()
    return UnusedBatchResults(row["unused"], float(row["cost"]))


def count_reference_fetches_by_status(connection: sqlite3.Connection) -> dict[str, int]:
    return {
        row["fetch_status"]: row["paper_count"]
        for row in connection.execute(
            "SELECT fetch_status, COUNT(*) AS paper_count FROM reference_fetches GROUP BY fetch_status"
        )
    }


def count_citation_edges(connection: sqlite3.Connection) -> CitationEdgeCounts:
    row = connection.execute(
        "SELECT COUNT(*) AS edges, SUM(cited_paper_id IS NULL) AS unresolved FROM citation_edges"
    ).fetchone()
    return CitationEdgeCounts(row["edges"], row["unresolved"] or 0)


def count_unresolved_bibliography_identifiers(connection: sqlite3.Connection) -> int:
    return int(
        connection.execute(
            "SELECT COUNT(*) FROM bibliography_identifiers WHERE confirmation_status IN ('mismatch', 'not_found')"
        ).fetchone()[0]
    )


def count_reference_selections_by_admission_status(connection: sqlite3.Connection) -> dict[str, int]:
    return {
        row["admission_status"]: row["selection_count"]
        for row in connection.execute(
            "SELECT admission_status, COUNT(*) AS selection_count FROM reference_selections GROUP BY admission_status"
        )
    }


def count_research_branches_by_status(connection: sqlite3.Connection) -> dict[str, int]:
    return {
        row["branch_status"]: row["branch_count"]
        for row in connection.execute(
            "SELECT branch_status, COUNT(*) AS branch_count FROM research_branches GROUP BY branch_status"
        )
    }


def count_comparisons(connection: sqlite3.Connection) -> int:
    return int(connection.execute("SELECT COUNT(*) FROM comparisons").fetchone()[0])


def count_search_windows_by_coverage_status(connection: sqlite3.Connection, topic_id: str) -> list[tuple[str, int]]:
    """For one topic's historical search: (coverage status, number of window searches) ordered by status."""
    return [
        (row["coverage_status"], row["band_count"])
        for row in connection.execute(
            """SELECT coverage_status, COUNT(*) AS band_count FROM source_checkpoints
               WHERE topic_id = ? AND search_key LIKE 'history:%' GROUP BY coverage_status ORDER BY coverage_status""",
            (topic_id,),
        )
    ]


def count_candidates_admitted_by_search_window(connection: sqlite3.Connection, topic_id: str, window_label: str) -> int:
    """The candidates admitted by one topic's historical window searches whose key ends in `window_label`."""
    return int(
        connection.execute(
            "SELECT COALESCE(SUM(candidates_admitted), 0) FROM source_checkpoints WHERE topic_id = ? AND "
            "search_key LIKE 'history:%' AND search_key LIKE '%:' || ?",
            (topic_id, window_label),
        ).fetchone()[0]
    )


def count_source_texts_by_status(connection: sqlite3.Connection) -> list[SourceTextGroupCount]:
    return [
        SourceTextGroupCount(row["acquisition_status"], row["extraction_status"], row["edition_count"])
        for row in connection.execute(
            """SELECT acquisition_status, extraction_status, COUNT(*) AS edition_count FROM edition_source_texts
               GROUP BY acquisition_status, extraction_status ORDER BY acquisition_status, extraction_status"""
        )
    ]


def count_source_text_downloads_since(connection: sqlite3.Connection, since_timestamp: str) -> int:
    return int(
        connection.execute(
            "SELECT COUNT(*) FROM edition_source_texts WHERE downloaded_from_network = 1 AND acquired_at >= ?",
            (since_timestamp,),
        ).fetchone()[0]
    )


def count_withdrawn_papers(connection: sqlite3.Connection) -> int:
    return int(connection.execute("SELECT COUNT(*) FROM paper_withdrawals").fetchone()[0])


def load_last_report_summary(connection: sqlite3.Connection) -> LastReportSummary | None:
    row = connection.execute(
        """SELECT report.report_date, report.status, report.output_path, report.synthesis_status,
                  (SELECT COUNT(*) FROM report_items AS item WHERE item.report_date = report.report_date) AS papers
           FROM reports AS report ORDER BY report.report_date DESC LIMIT 1"""
    ).fetchone()
    if row is None:
        return None
    return LastReportSummary(
        row["report_date"], row["status"], row["output_path"], row["synthesis_status"], row["papers"]
    )
