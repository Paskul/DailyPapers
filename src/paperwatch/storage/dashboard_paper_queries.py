"""Read models for the dashboard's papers: a filtered, keyset-paginated list, and everything stored about one paper.

The list never loads a table into Python: each page is one query that walks an index in the requested order and
stops after `limit + 1` rows (the extra row says whether there is a next page). Per-row details are correlated
subqueries on primary keys, so their cost grows with the page, not with the catalog.

Titles, abstracts, passages and model output are untrusted text; they are returned as values only.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from enum import StrEnum

from paperwatch.storage.dashboard_triage_queries import CURRENT_RATING_SQL, WAITING_ON_SHORTLIST_SQL


class PaperOrder(StrEnum):
    DISCOVERED = "discovered"  # newest in the catalog first
    FUSED_SCORE = "fused_score"  # a topic's ranked pool, best first (candidates outside the pool are left out)
    RAW_SCORE = "raw_score"  # a topic's raw screening score, best first (every scored candidate)
    TRIAGE_RATING = "triage_rating"  # a topic's current abstract ratings, best first (rated papers only)


class TriageFilter(StrEnum):
    """The list's abstract-triage filter, for the filtered topic or any topic."""

    SHORTLISTED = "shortlisted"  # on the short list
    RATED = "rated"  # has a current rating
    WAITING = "waiting"  # on the short list, no current rating yet, and still offered to the model


@dataclass(frozen=True)
class PaperListQuery:
    """One page of the paper list. A score order needs `topic_id`. The cursor is the last row's sort key."""

    order: PaperOrder = PaperOrder.DISCOVERED
    status: str | None = None
    topic_id: str | None = None  # only papers scored for this topic
    route: str | None = None  # only papers found by this discovery route
    discovered_from: str | None = None  # UTC timestamp, inclusive
    discovered_before: str | None = None  # UTC timestamp, exclusive
    title_pattern: str | None = None  # a LIKE pattern with '\' as escape character
    triage: TriageFilter | None = None
    current_relevance_json: str = "{}"  # {topic id: present relevance hash}: which abstract ratings are current
    cursor_sort_value: str | float | int | None = None
    cursor_paper_id: str | None = None
    limit: int = 50
    hidden_paper_ids_json: str = "[]"  # a JSON array of paper ids the list leaves out (private seeds, for viewers)


@dataclass(frozen=True)
class PaperListItem:
    paper_id: str
    title: str
    status: str
    discovered_at: str
    first_published_date: str | None
    origin_route: str
    work_type: str | None
    language: str | None
    best_fused_score: float | None  # the best fused score over topics (or of the filtered topic)
    raw_score: float | None  # the filtered topic's raw score; else the best over topics
    promotion_reason: str | None
    review_count: int
    latest_review_at: str | None
    arxiv_id: str | None
    doi: str | None
    noted: bool  # relevant by title, noted instead of read: no abstract and no text to read (title_only_notes)
    triage_rating: int | None  # the filtered topic's current abstract rating; else the best current one over topics
    sort_value: str | float | int | None  # the cursor value of this row


@dataclass(frozen=True)
class PaperIdentifier:
    scheme: str  # doi | arxiv | openalex | a provider name
    value: str


@dataclass(frozen=True)
class EditionRecord:
    edition_id: str
    edition_key: str
    version_label: str | None
    title: str
    published_date: str | None
    announcement_kind: str | None
    first_seen_route: str
    first_seen_at: str
    abstract_added_at: str | None


@dataclass(frozen=True)
class DiscoveryRecord:
    route: str
    discovered_at: str
    announcement_kind: str | None
    reported_publication_date: str | None
    reported_rank: int | None


@dataclass(frozen=True)
class SourceTextRecord:
    edition_id: str
    acquisition_status: str
    text_route: str | None
    extraction_status: str
    extracted_text_characters: int | None
    attempts: int
    last_error: str | None
    acquired_at: str | None
    updated_at: str


@dataclass(frozen=True)
class PaperJobRecord:
    job_id: str
    kind: str
    status: str
    priority: int
    attempts: int
    max_attempts: int
    due_at: str
    last_error: str | None
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class ReviewSummaryRecord:
    review_id: str
    edition_id: str
    coverage: str
    reading_generation: str
    role_name: str
    prompt_version: str
    model_identity: str
    completed_at: str


@dataclass(frozen=True)
class ReviewRecord:
    summary: ReviewSummaryRecord
    review_json: str
    reading_record_json: str


@dataclass(frozen=True)
class EvidencePassageRecord:
    passage_id: str
    page_number: int | None
    section_title: str
    passage_text: str


@dataclass(frozen=True)
class TopicAssessmentRecord:
    topic_id: str
    topic_key: str
    topic_score: int
    reassessment: bool
    assessment_json: str
    assessed_at: str


@dataclass(frozen=True)
class ComparisonRecord:
    comparison_id: str
    topic_key: str
    other_review_id: str
    other_paper_id: str
    other_title: str
    comparison_json: str
    completed_at: str


@dataclass(frozen=True)
class FeedbackRecord:
    verdict: str
    topic_key: str | None
    note: str | None
    given_by: str
    given_at: str


@dataclass(frozen=True)
class ReportAppearance:
    report_date: str
    rank: int
    entry_label: str


@dataclass(frozen=True)
class PossibleMatchRecord:
    other_paper_id: str
    match_reason: str
    resolution: str


@dataclass(frozen=True)
class WithdrawalRecord:
    notice_kind: str
    reported_by_route: str
    detected_at: str


@dataclass(frozen=True)
class CitationCountRecord:
    counted_by: str
    citation_count: int
    reported_at: str


# --------------------------------------------------------------------------------------------------------------------
# The list
# --------------------------------------------------------------------------------------------------------------------

LIST_COLUMNS = """paper.paper_id, paper.title, paper.status, paper.discovered_at, paper.first_published_date,
       paper.origin_route, paper.work_type, paper.language,
       (SELECT promotion.promotion_reason FROM paper_promotions AS promotion
        WHERE promotion.paper_id = paper.paper_id) AS promotion_reason,
       (SELECT COUNT(*) FROM reviews AS review WHERE review.paper_id = paper.paper_id) AS review_count,
       (SELECT MAX(review.completed_at) FROM reviews AS review WHERE review.paper_id = paper.paper_id)
           AS latest_review_at,
       (SELECT alias.provider_paper_id FROM paper_aliases AS alias
        WHERE alias.paper_id = paper.paper_id AND alias.provider = 'arxiv' LIMIT 1) AS arxiv_id,
       (SELECT alias.provider_paper_id FROM paper_aliases AS alias
        WHERE alias.paper_id = paper.paper_id AND alias.provider = 'doi' LIMIT 1) AS doi,
       EXISTS (SELECT 1 FROM title_only_notes AS note WHERE note.paper_id = paper.paper_id) AS noted"""
# The list's state filter `noted`: papers noted instead of read, not a value of papers.status.
NOTED_STATE = "noted"


def load_paper_page(connection: sqlite3.Connection, query: PaperListQuery) -> list[PaperListItem]:
    """Up to `query.limit + 1` papers in the query's order after its cursor (module docstring)."""
    conditions: list[str] = []
    values: list[object] = []
    if query.status == NOTED_STATE:
        conditions.append("EXISTS (SELECT 1 FROM title_only_notes AS note WHERE note.paper_id = paper.paper_id)")
    elif query.status is not None:
        conditions.append("paper.status = ?")
        values.append(query.status)
    if query.route is not None:
        conditions.append(
            "EXISTS (SELECT 1 FROM paper_discoveries AS found WHERE found.paper_id = paper.paper_id AND found.route = ?)"
        )
        values.append(query.route)
    if query.discovered_from is not None:
        conditions.append("paper.discovered_at >= ?")
        values.append(query.discovered_from)
    if query.discovered_before is not None:
        conditions.append("paper.discovered_at < ?")
        values.append(query.discovered_before)
    if query.title_pattern is not None:
        conditions.append("paper.title LIKE ? ESCAPE '\\'")
        values.append(query.title_pattern)
    if query.hidden_paper_ids_json != "[]":
        conditions.append("paper.paper_id NOT IN (SELECT value FROM json_each(?))")
        values.append(query.hidden_paper_ids_json)
    if query.triage is not None:
        condition, condition_values = _triage_condition(query.triage, query.topic_id, query.current_relevance_json)
        conditions.append(condition)
        values += condition_values

    if query.order is PaperOrder.DISCOVERED:
        return _load_page_by_discovery(connection, query, conditions, values)
    if query.topic_id is None:
        raise ValueError("a score order needs a topic")
    if query.order is PaperOrder.TRIAGE_RATING:
        return _load_page_by_triage_rating(connection, query, conditions, values)
    return _load_page_by_topic_score(connection, query, conditions, values)


def _triage_condition(
    triage: TriageFilter, topic_id: str | None, current_relevance_json: str
) -> tuple[str, list[object]]:
    """The list's triage filter as a condition on `paper`; only constant SQL fragments are joined."""
    topic_values: list[object] = [] if topic_id is None else [topic_id]
    if triage is TriageFilter.RATED:
        topic_sql = "" if topic_id is None else " AND rating.topic_id = ?"
        rated_sql = f"""EXISTS (SELECT 1 FROM abstract_triage_ratings AS rating
            WHERE rating.paper_id = paper.paper_id AND {CURRENT_RATING_SQL}{topic_sql})"""  # noqa: S608  # constants
        return rated_sql, [current_relevance_json, *topic_values]
    topic_sql = "" if topic_id is None else " AND shortlist.topic_id = ?"
    waiting_sql = f" AND {WAITING_ON_SHORTLIST_SQL}" if triage is TriageFilter.WAITING else ""
    listed_sql = f"""EXISTS (SELECT 1 FROM abstract_triage_shortlist AS shortlist
        WHERE shortlist.paper_id = paper.paper_id{topic_sql}{waiting_sql})"""  # noqa: S608  # constants only
    return listed_sql, topic_values


def _triage_rating_column(topic_id: str | None, current_relevance_json: str) -> tuple[str, list[object]]:
    """The `triage_rating` column: the topic's current rating, or the best current rating over topics."""
    if topic_id is None:
        best_sql = f"""(SELECT MAX(rating.rating) FROM abstract_triage_ratings AS rating
            WHERE rating.paper_id = paper.paper_id AND {CURRENT_RATING_SQL}) AS triage_rating"""  # noqa: S608
        return best_sql, [current_relevance_json]
    topic_rating_sql = f"""(SELECT rating.rating FROM abstract_triage_ratings AS rating
        WHERE rating.paper_id = paper.paper_id AND rating.topic_id = ? AND {CURRENT_RATING_SQL}) AS triage_rating"""  # noqa: S608
    return topic_rating_sql, [topic_id, current_relevance_json]


def _load_page_by_discovery(
    connection: sqlite3.Connection, query: PaperListQuery, conditions: list[str], values: list[object]
) -> list[PaperListItem]:
    if query.topic_id is not None:
        conditions.append(
            "EXISTS (SELECT 1 FROM candidate_topic_scores AS scored "
            "WHERE scored.paper_id = paper.paper_id AND scored.topic_id = ?)"
        )
        values.append(query.topic_id)
    if query.cursor_paper_id is not None and isinstance(query.cursor_sort_value, str):
        conditions.append("(paper.discovered_at < ? OR (paper.discovered_at = ? AND paper.paper_id < ?))")
        values += [query.cursor_sort_value, query.cursor_sort_value, query.cursor_paper_id]
    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    score_columns = (
        """(SELECT MAX(score.fused_score) FROM candidate_topic_scores AS score
            WHERE score.paper_id = paper.paper_id) AS best_fused_score,
           (SELECT MAX(score.unnormalized_score) FROM candidate_topic_scores AS score
            WHERE score.paper_id = paper.paper_id) AS raw_score"""
        if query.topic_id is None
        else """(SELECT score.fused_score FROM candidate_topic_scores AS score
                 WHERE score.paper_id = paper.paper_id AND score.topic_id = ?) AS best_fused_score,
                (SELECT score.unnormalized_score FROM candidate_topic_scores AS score
                 WHERE score.paper_id = paper.paper_id AND score.topic_id = ?) AS raw_score"""
    )
    score_values: list[object] = [] if query.topic_id is None else [query.topic_id, query.topic_id]
    triage_column, triage_values = _triage_rating_column(query.topic_id, query.current_relevance_json)
    rows = connection.execute(
        f"""SELECT {LIST_COLUMNS}, {score_columns}, {triage_column}, paper.discovered_at AS sort_value
            FROM papers AS paper {where_clause}
            ORDER BY paper.discovered_at DESC, paper.paper_id DESC LIMIT ?""",  # noqa: S608  # constant SQL only
        (*score_values, *triage_values, *values, query.limit + 1),
    ).fetchall()
    return [_list_item(row) for row in rows]


def _load_page_by_topic_score(
    connection: sqlite3.Connection, query: PaperListQuery, conditions: list[str], values: list[object]
) -> list[PaperListItem]:
    score_column = "fused_score" if query.order is PaperOrder.FUSED_SCORE else "unnormalized_score"
    conditions = ["score.topic_id = ?", f"score.{score_column} IS NOT NULL", *conditions]
    values = [query.topic_id, *values]
    if query.cursor_paper_id is not None and isinstance(query.cursor_sort_value, float):
        conditions.append(f"(score.{score_column} < ? OR (score.{score_column} = ? AND score.paper_id < ?))")
        values += [query.cursor_sort_value, query.cursor_sort_value, query.cursor_paper_id]
    triage_column, triage_values = _triage_rating_column(query.topic_id, query.current_relevance_json)
    rows = connection.execute(
        f"""SELECT {LIST_COLUMNS}, score.fused_score AS best_fused_score, score.unnormalized_score AS raw_score,
                   {triage_column}, score.{score_column} AS sort_value
            FROM candidate_topic_scores AS score JOIN papers AS paper ON paper.paper_id = score.paper_id
            WHERE {" AND ".join(conditions)}
            ORDER BY score.{score_column} DESC, score.paper_id DESC LIMIT ?""",  # noqa: S608  # constant SQL only
        (*triage_values, *values, query.limit + 1),
    ).fetchall()
    return [_list_item(row) for row in rows]


def _load_page_by_triage_rating(
    connection: sqlite3.Connection, query: PaperListQuery, conditions: list[str], values: list[object]
) -> list[PaperListItem]:
    """The topic's currently rated papers, best rating first: a walk of the ratings index of one topic."""
    conditions = ["rating.topic_id = ?", CURRENT_RATING_SQL, *conditions]
    values = [query.topic_id, query.current_relevance_json, *values]
    if query.cursor_paper_id is not None and isinstance(query.cursor_sort_value, int):
        conditions.append("(rating.rating < ? OR (rating.rating = ? AND rating.paper_id < ?))")
        values += [query.cursor_sort_value, query.cursor_sort_value, query.cursor_paper_id]
    rows = connection.execute(
        f"""SELECT {LIST_COLUMNS},
                   (SELECT score.fused_score FROM candidate_topic_scores AS score
                    WHERE score.paper_id = paper.paper_id AND score.topic_id = rating.topic_id) AS best_fused_score,
                   (SELECT score.unnormalized_score FROM candidate_topic_scores AS score
                    WHERE score.paper_id = paper.paper_id AND score.topic_id = rating.topic_id) AS raw_score,
                   rating.rating AS triage_rating, rating.rating AS sort_value
            FROM abstract_triage_ratings AS rating JOIN papers AS paper ON paper.paper_id = rating.paper_id
            WHERE {" AND ".join(conditions)}
            ORDER BY rating.rating DESC, rating.paper_id DESC LIMIT ?""",  # noqa: S608  # constant SQL only
        (*values, query.limit + 1),
    ).fetchall()
    return [_list_item(row) for row in rows]


def _list_item(row: sqlite3.Row) -> PaperListItem:
    return PaperListItem(
        paper_id=row["paper_id"],
        title=row["title"],
        status=row["status"],
        discovered_at=row["discovered_at"],
        first_published_date=row["first_published_date"],
        origin_route=row["origin_route"],
        work_type=row["work_type"],
        language=row["language"],
        best_fused_score=row["best_fused_score"],
        raw_score=row["raw_score"],
        promotion_reason=row["promotion_reason"],
        review_count=int(row["review_count"]),
        latest_review_at=row["latest_review_at"],
        arxiv_id=row["arxiv_id"],
        doi=row["doi"],
        noted=bool(row["noted"]),
        triage_rating=row["triage_rating"],
        sort_value=row["sort_value"],
    )


def load_discovery_route_names(connection: sqlite3.Connection) -> list[str]:
    """The discovery routes that found any paper (for the list's route filter): a scan of a small distinct set."""
    return [str(row[0]) for row in connection.execute("SELECT DISTINCT route FROM paper_discoveries ORDER BY route")]


# --------------------------------------------------------------------------------------------------------------------
# One paper
# --------------------------------------------------------------------------------------------------------------------


def load_paper_identifiers(connection: sqlite3.Connection, paper_id: str) -> list[PaperIdentifier]:
    return [
        PaperIdentifier(row["provider"], row["provider_paper_id"])
        for row in connection.execute(
            "SELECT provider, provider_paper_id FROM paper_aliases WHERE paper_id = ? ORDER BY provider, "
            "provider_paper_id",
            (paper_id,),
        )
    ]


def load_paper_editions(connection: sqlite3.Connection, paper_id: str) -> list[EditionRecord]:
    return [
        EditionRecord(
            edition_id=row["edition_id"],
            edition_key=row["edition_key"],
            version_label=row["version_label"],
            title=row["title"],
            published_date=row["published_date"],
            announcement_kind=row["announcement_kind"],
            first_seen_route=row["first_seen_route"],
            first_seen_at=row["first_seen_at"],
            abstract_added_at=row["abstract_added_at"],
        )
        for row in connection.execute(
            "SELECT * FROM paper_editions WHERE paper_id = ? ORDER BY first_seen_at, edition_id", (paper_id,)
        )
    ]


def load_paper_discoveries(connection: sqlite3.Connection, paper_id: str) -> list[DiscoveryRecord]:
    return [
        DiscoveryRecord(
            route=row["route"],
            discovered_at=row["discovered_at"],
            announcement_kind=row["announcement_kind"],
            reported_publication_date=row["reported_publication_date"],
            reported_rank=row["reported_rank"],
        )
        for row in connection.execute(
            "SELECT * FROM paper_discoveries WHERE paper_id = ? ORDER BY discovered_at, route", (paper_id,)
        )
    ]


def load_paper_source_texts(connection: sqlite3.Connection, paper_id: str) -> list[SourceTextRecord]:
    """The state of each edition's full text (file names stay out: they are internal)."""
    return [
        SourceTextRecord(
            edition_id=row["edition_id"],
            acquisition_status=row["acquisition_status"],
            text_route=row["text_route"],
            extraction_status=row["extraction_status"],
            extracted_text_characters=row["extracted_text_characters"],
            attempts=int(row["attempts"]),
            last_error=row["last_error"],
            acquired_at=row["acquired_at"],
            updated_at=row["updated_at"],
        )
        for row in connection.execute(
            "SELECT * FROM edition_source_texts WHERE paper_id = ? ORDER BY updated_at, edition_id", (paper_id,)
        )
    ]


def load_paper_jobs(connection: sqlite3.Connection, paper_id: str, limit: int) -> list[PaperJobRecord]:
    return [
        PaperJobRecord(
            job_id=row["job_id"],
            kind=row["kind"],
            status=row["status"],
            priority=int(row["priority"]),
            attempts=int(row["attempts"]),
            max_attempts=int(row["max_attempts"]),
            due_at=row["due_at"],
            last_error=row["last_error"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
        for row in connection.execute(
            "SELECT * FROM jobs WHERE paper_id = ? ORDER BY created_at DESC, job_id LIMIT ?", (paper_id, limit)
        )
    ]


def _review_summary(row: sqlite3.Row) -> ReviewSummaryRecord:
    return ReviewSummaryRecord(
        review_id=row["review_id"],
        edition_id=row["edition_id"],
        coverage=row["coverage"],
        reading_generation=row["reading_generation"],
        role_name=row["role_name"],
        prompt_version=row["prompt_version"],
        model_identity=row["model_identity"],
        completed_at=row["completed_at"],
    )


def load_paper_review_summaries(connection: sqlite3.Connection, paper_id: str) -> list[ReviewSummaryRecord]:
    """Every review of the paper, the latest first."""
    return [
        _review_summary(row)
        for row in connection.execute(
            "SELECT * FROM reviews WHERE paper_id = ? ORDER BY completed_at DESC, review_id", (paper_id,)
        )
    ]


def load_review(connection: sqlite3.Connection, paper_id: str, review_id: str) -> ReviewRecord | None:
    """One review of the paper (None when the paper has no such review)."""
    row = connection.execute(
        "SELECT * FROM reviews WHERE paper_id = ? AND review_id = ?", (paper_id, review_id)
    ).fetchone()
    if row is None:
        return None
    return ReviewRecord(_review_summary(row), row["review_json"], row["reading_record_json"])


def load_review_evidence_passages(connection: sqlite3.Connection, review_id: str) -> list[EvidencePassageRecord]:
    return [
        EvidencePassageRecord(row["passage_id"], row["page_number"], row["section_title"], row["passage_text"])
        for row in connection.execute(
            "SELECT * FROM review_evidence_passages WHERE review_id = ? ORDER BY passage_id", (review_id,)
        )
    ]


def load_review_topic_assessments(connection: sqlite3.Connection, review_id: str) -> list[TopicAssessmentRecord]:
    """The latest assessment of the review per topic."""
    return [
        TopicAssessmentRecord(
            topic_id=row["topic_id"],
            topic_key=row["topic_key"],
            topic_score=int(row["topic_score"]),
            reassessment=bool(row["reassessment"]),
            assessment_json=row["assessment_json"],
            assessed_at=row["assessed_at"],
        )
        for row in connection.execute(
            """SELECT assessment.*, topic.topic_key FROM review_topic_assessments AS assessment
               JOIN topics AS topic ON topic.topic_id = assessment.topic_id
               WHERE assessment.review_id = ? AND assessment.assessed_at = (
                   SELECT MAX(latest.assessed_at) FROM review_topic_assessments AS latest
                   WHERE latest.review_id = assessment.review_id AND latest.topic_id = assessment.topic_id)
               ORDER BY topic.topic_key""",
            (review_id,),
        )
    ]


def load_review_comparisons(connection: sqlite3.Connection, review_id: str) -> list[ComparisonRecord]:
    return [
        ComparisonRecord(
            comparison_id=row["comparison_id"],
            topic_key=row["topic_key"],
            other_review_id=row["other_review_id"],
            other_paper_id=row["other_paper_id"],
            other_title=row["other_title"],
            comparison_json=row["comparison_json"],
            completed_at=row["completed_at"],
        )
        for row in connection.execute(
            """SELECT comparison.comparison_id, topic.topic_key, comparison.comparison_json, comparison.completed_at,
                      other.review_id AS other_review_id, other.paper_id AS other_paper_id, paper.title AS other_title
               FROM comparisons AS comparison
               JOIN topics AS topic ON topic.topic_id = comparison.topic_id
               JOIN reviews AS other ON other.review_id = CASE WHEN comparison.lower_review_id = ?
                    THEN comparison.higher_review_id ELSE comparison.lower_review_id END
               JOIN papers AS paper ON paper.paper_id = other.paper_id
               WHERE comparison.lower_review_id = ? OR comparison.higher_review_id = ?
               ORDER BY comparison.completed_at, comparison.comparison_id""",
            (review_id, review_id, review_id),
        )
    ]


def load_paper_feedback(connection: sqlite3.Connection, paper_id: str) -> list[FeedbackRecord]:
    """Every verdict on the paper, oldest first (the latest per topic counts)."""
    return [
        FeedbackRecord(row["verdict"], row["topic_key"], row["note"], row["given_by"], row["given_at"])
        for row in connection.execute(
            """SELECT feedback.verdict, topic.topic_key, feedback.note, feedback.given_by, feedback.given_at
               FROM paper_feedback AS feedback LEFT JOIN topics AS topic ON topic.topic_id = feedback.topic_id
               WHERE feedback.paper_id = ? ORDER BY feedback.feedback_id""",
            (paper_id,),
        )
    ]


def load_paper_report_appearances(connection: sqlite3.Connection, paper_id: str) -> list[ReportAppearance]:
    return [
        ReportAppearance(row["report_date"], int(row["rank"]), row["entry_label"])
        for row in connection.execute(
            "SELECT report_date, rank, entry_label FROM report_items WHERE paper_id = ? ORDER BY report_date",
            (paper_id,),
        )
    ]


def load_paper_possible_matches(connection: sqlite3.Connection, paper_id: str) -> list[PossibleMatchRecord]:
    return [
        PossibleMatchRecord(row["other_paper_id"], row["match_reason"], row["resolution"])
        for row in connection.execute(
            """SELECT CASE WHEN first_paper_id = ? THEN second_paper_id ELSE first_paper_id END AS other_paper_id,
                      match_reason, resolution
               FROM paper_possible_matches WHERE first_paper_id = ? OR second_paper_id = ?
               ORDER BY other_paper_id""",
            (paper_id, paper_id, paper_id),
        )
    ]


def load_paper_withdrawal(connection: sqlite3.Connection, paper_id: str) -> WithdrawalRecord | None:
    row = connection.execute(
        "SELECT notice_kind, reported_by_route, detected_at FROM paper_withdrawals WHERE paper_id = ?", (paper_id,)
    ).fetchone()
    return None if row is None else WithdrawalRecord(row["notice_kind"], row["reported_by_route"], row["detected_at"])


def load_paper_citation_counts(connection: sqlite3.Connection, paper_id: str) -> list[CitationCountRecord]:
    return [
        CitationCountRecord(row["counted_by"], int(row["citation_count"]), row["reported_at"])
        for row in connection.execute(
            "SELECT counted_by, citation_count, reported_at FROM paper_citation_counts WHERE paper_id = ? "
            "ORDER BY counted_by",
            (paper_id,),
        )
    ]
