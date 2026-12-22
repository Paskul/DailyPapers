"""Choose the papers of one daily report from completed reviews. Pure reads; no model call.

Eligible: the LATEST review per canonical paper among those completed at or before the cutoff, whose best topic score
(as assessed by the cutoff) reaches report.minimum_reading_priority, except
  * withdrawn or retracted papers,
  * papers in the user's active seed library (they stay comparison anchors, never recommendations),
  * papers an earlier report already recommended, UNLESS the newer review is an update that changes a result,
    assumption, or conclusion (pipeline/reporting/revision_changes.py); then it is labelled "update" and both reviews are
    linked.
An earlier reading that qualifies only through a re-assessment (paperwatch.pipeline.reading.topic_reassessment) is
labelled "reassessed": the reading itself is not new, the topic it now answers is.
Order: final score (best reading priority) descending, then evidence coverage (full text > partial > abstract only),
then the stable paper id. The first report.max_papers_per_report are chosen; the other eligible reviews are simply
not reported yet, so a later report picks them up (nothing is marked for them).
The selection also tells, for each latest review it looked at and did not choose, which of these rules kept it out
(UnrankedReason), so the report's "Also read" list can say so; withdrawn papers never reach it (the report store
leaves them out).
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import timedelta
from enum import StrEnum

from paperwatch.core.clock import parse_utc_timestamp
from paperwatch.core.publication_dates import ReleaseClass, classify_release
from paperwatch.pipeline.reporting.revision_changes import (
    ReviewedVersion,
    RevisionChange,
    describe_material_revision_changes,
    text_fingerprint_of_review,
)
from paperwatch.storage.report_snapshots import (
    LatestReviewForReport,
    PreviousReportItem,
    load_latest_reviews_for_report,
    load_previous_report_item,
)
from paperwatch.storage.reviews import (
    StoredReview,
    TopicAssessment,
    load_latest_topic_assessments,
    load_review,
    load_review_evidence_passages,
)

COVERAGE_ORDER = {"full_text": 3, "partial_text": 2, "abstract_only": 1}
REFERENCE_PROMOTION_REASON = "reference"

# A newer version's text is compared with the reported one in the reports of this many days after its reading. After
# that the paper comes back only for a new verdict or priority, so a report never compares years of old versions.
DAYS_A_CHANGED_TEXT_IS_NEWS = 14

ReviewedTextReader = Callable[[str], str | None]
"""Review id -> the text that review read, or None when it is not available any more (app/reviewed_texts.py)."""


class VersionComparisons:
    """What changed between two read versions of a paper, worked out once per pair.

    Comparing two versions reads both texts, which takes tenths of a second: too long while the report holds the
    database's write lock. The report therefore selects twice with one object: first without the lock, then inside its
    transaction, where every answer is known already. Without a reader (a caller that only counts), an update that
    rests on changed numbers or assumptions alone is not seen."""

    def __init__(self, read_reviewed_text: ReviewedTextReader | None = None) -> None:
        self._read_reviewed_text = read_reviewed_text
        self._known_changes: dict[tuple[str, int | None, str, int | None], list[RevisionChange]] = {}

    def changes_since_reported(
        self,
        connection: sqlite3.Connection,
        reported: StoredReview,
        reported_priority: int | None,
        newer: LatestReviewForReport,
        newer_priority: int | None,
        cutoff_at: str,
    ) -> list[RevisionChange]:
        pair = (reported.review_id, reported_priority, newer.review_id, newer_priority)
        if pair not in self._known_changes:
            news_until = parse_utc_timestamp(newer.completed_at) + timedelta(days=DAYS_A_CHANGED_TEXT_IS_NEWS)
            compare_texts = reported.edition_id != newer.edition_id and parse_utc_timestamp(cutoff_at) <= news_until
            self._known_changes[pair] = describe_material_revision_changes(
                self._reviewed_version(connection, reported, reported_priority, with_text=compare_texts),
                self._reviewed_version(connection, newer, newer_priority, with_text=compare_texts),
            )
        return self._known_changes[pair]

    def _reviewed_version(
        self,
        connection: sqlite3.Connection,
        review: StoredReview | LatestReviewForReport,
        reading_priority: int | None,
        *,
        with_text: bool,
    ) -> ReviewedVersion:
        version = ReviewedVersion(
            json.loads(review.review_json),
            text_fingerprint_of_review(review.source_text_sha256, review.review_input_key),
            reading_priority,
            edition_id=review.edition_id,
            coverage=review.coverage,
        )
        if not with_text or self._read_reviewed_text is None:
            return version
        cited_passages = load_review_evidence_passages(connection, review.review_id)
        return replace(
            version,
            text=self._read_reviewed_text(review.review_id),
            cited_passages={passage_id: passage.passage_text for passage_id, passage in cited_passages.items()},
        )


class EntryLabel(StrEnum):
    NEW_RELEASE = "new_release"
    OLDER = "older"
    REFERENCE = "reference"
    UPDATE = "update"
    UNDATED = "undated"
    REASSESSED = "reassessed"  # an earlier reading that qualifies after a re-assessment for a new or changed topic


ENTRY_LABEL_TEXT = {
    EntryLabel.NEW_RELEASE: "new release",
    EntryLabel.OLDER: "older paper",
    EntryLabel.REFERENCE: "reference",
    EntryLabel.UPDATE: "update",
    EntryLabel.UNDATED: "publication date unknown",
    EntryLabel.REASSESSED: "earlier reading, re-assessed",
}


class UnrankedReason(StrEnum):
    """Why a latest review is not ranked by a report."""

    BELOW_THRESHOLD = "below_threshold"  # its best topic score does not reach report.minimum_reading_priority
    HELD_FOR_LATER = "held_for_later"  # eligible, but beyond report.max_papers_per_report
    SEED = "seed"  # the paper is in the user's active seed library
    ALREADY_RECOMMENDED = "already_recommended"  # an earlier report recommended it, and this reading changes nothing
    WITHDRAWN = "withdrawn"  # set by the report store's facts, not by the selection
    RETRACTED = "retracted"


@dataclass(frozen=True)
class ReportEntry:
    """One ranked paper of a report, exactly as frozen at the snapshot."""

    rank: int
    paper_id: str
    review_id: str
    entry_label: str  # an EntryLabel value
    reading_priority: int | None  # best topic score 0-100 (None: not rated)
    best_topic_id: str | None
    coverage: str
    previous_review_id: str | None = None  # update: the review the earlier report used
    previous_report_date: str | None = None
    revision_changes: tuple[RevisionChange, ...] = field(default_factory=tuple)

    @property
    def is_update(self) -> bool:
        return self.entry_label == EntryLabel.UPDATE


@dataclass(frozen=True)
class ReportSelection:
    entries: tuple[ReportEntry, ...]
    eligible_held_for_later_count: int  # above the floor, but beyond today's limit
    below_floor_count: int  # latest unreported reviews that do not reach the floor
    # Every latest review the selection looked at and did not choose, with the rule that kept it out.
    unranked_reason_by_review_id: Mapping[str, UnrankedReason] = field(default_factory=dict)


def best_topic_assessment(topic_assessments: list[TopicAssessment]) -> TopicAssessment | None:
    """Highest reading priority; ties go to the lowest topic id (deterministic)."""
    return min(
        topic_assessments,
        key=lambda assessment: (-assessment.priority_score_out_of_100, assessment.topic_id),
        default=None,
    )


def select_report_entries(
    connection: sqlite3.Connection,
    *,
    report_date: str,
    cutoff_at: str,
    minimum_reading_priority: int,
    maximum_entries: int,
    excluded_paper_ids: frozenset[str],
    reportable_topic_ids: frozenset[str],
    version_comparisons: VersionComparisons | None = None,
) -> ReportSelection:
    """`cutoff_at` is a stored UTC timestamp; `excluded_paper_ids` are the active seed-library papers. Only
    assessments for `reportable_topic_ids` (the active topics) count: a paused or archived topic's assessments stay
    stored, but they neither select a paper nor rank it."""
    version_comparisons = version_comparisons or VersionComparisons()
    latest_reviews = load_latest_reviews_for_report(connection, cutoff_at)

    candidates: list[ReportEntry] = []
    below_floor_count = 0
    unranked_reasons: dict[str, UnrankedReason] = {}
    for review_row in latest_reviews:
        if review_row.paper_id in excluded_paper_ids:
            unranked_reasons[review_row.review_id] = UnrankedReason.SEED
            continue
        best_assessment = best_topic_assessment(
            _reportable_assessments(connection, review_row.review_id, cutoff_at, reportable_topic_ids)
        )
        reading_priority = None if best_assessment is None else round(best_assessment.priority_score_out_of_100)
        previous_item = load_previous_report_item(connection, review_row.paper_id, report_date)
        if previous_item is not None and previous_item.review_id == review_row.review_id:
            unranked_reasons[review_row.review_id] = UnrankedReason.ALREADY_RECOMMENDED
            continue  # already recommended with this very review
        if not _reaches_floor(reading_priority, minimum_reading_priority):
            below_floor_count += previous_item is None
            unranked_reasons[review_row.review_id] = UnrankedReason.BELOW_THRESHOLD
            continue
        entry = ReportEntry(
            rank=0,
            paper_id=review_row.paper_id,
            review_id=review_row.review_id,
            entry_label=(
                EntryLabel.REASSESSED.value
                if best_assessment is not None and best_assessment.reassessment
                else _label_for_new_entry(review_row)
            ),
            reading_priority=reading_priority,
            best_topic_id=None if best_assessment is None else best_assessment.topic_id,
            coverage=review_row.coverage,
        )
        if previous_item is not None:
            revision_changes = version_comparisons.changes_since_reported(
                connection,
                load_review(connection, previous_item.review_id),
                _reported_priority(connection, previous_item, cutoff_at, reportable_topic_ids),
                review_row,
                reading_priority,
                cutoff_at,
            )
            if not revision_changes:
                unranked_reasons[review_row.review_id] = UnrankedReason.ALREADY_RECOMMENDED
                continue  # a newer reading that changes no result, assumption, or conclusion
            entry = replace(
                entry,
                entry_label=EntryLabel.UPDATE.value,
                previous_review_id=previous_item.review_id,
                previous_report_date=previous_item.report_date,
                revision_changes=tuple(revision_changes),
            )
        candidates.append(entry)

    candidates.sort(
        key=lambda candidate: (
            -(candidate.reading_priority if candidate.reading_priority is not None else -1),
            -COVERAGE_ORDER.get(candidate.coverage, 0),
            candidate.paper_id,
        )
    )
    chosen = [
        replace(candidate, rank=position) for position, candidate in enumerate(candidates[:maximum_entries], start=1)
    ]
    for held_candidate in candidates[maximum_entries:]:
        unranked_reasons[held_candidate.review_id] = UnrankedReason.HELD_FOR_LATER
    return ReportSelection(
        entries=tuple(chosen),
        eligible_held_for_later_count=max(0, len(candidates) - maximum_entries),
        below_floor_count=below_floor_count,
        unranked_reason_by_review_id=unranked_reasons,
    )


def reportable_reading_priority(
    connection: sqlite3.Connection, review_id: str, cutoff_at: str, reportable_topic_ids: frozenset[str]
) -> int | None:
    """The reading priority the selection gives a review: its best score among the active topics' latest
    assessments made by the cutoff (None: not rated)."""
    best_assessment = reportable_best_assessment(connection, review_id, cutoff_at, reportable_topic_ids)
    return None if best_assessment is None else round(best_assessment.priority_score_out_of_100)


def reportable_best_assessment(
    connection: sqlite3.Connection, review_id: str, cutoff_at: str, reportable_topic_ids: frozenset[str]
) -> TopicAssessment | None:
    """The assessment that gives a review its reading priority in the selection (None: not rated)."""
    return best_topic_assessment(_reportable_assessments(connection, review_id, cutoff_at, reportable_topic_ids))


def _reportable_assessments(
    connection: sqlite3.Connection, review_id: str, cutoff_at: str, reportable_topic_ids: frozenset[str]
) -> list[TopicAssessment]:
    return [
        assessment
        for assessment in load_latest_topic_assessments(connection, review_id, assessed_no_later_than=cutoff_at)
        if assessment.topic_id in reportable_topic_ids
    ]


def _reaches_floor(reading_priority: int | None, minimum_reading_priority: int) -> bool:
    """An unrated review (no topic assessment) qualifies only when the floor is 0."""
    if reading_priority is None:
        return minimum_reading_priority <= 0
    return reading_priority >= minimum_reading_priority


def _label_for_new_entry(review_row: LatestReviewForReport) -> str:
    if review_row.promotion_reason == REFERENCE_PROMOTION_REASON:
        return EntryLabel.REFERENCE.value
    release_class = classify_release(review_row.first_published_date, parse_utc_timestamp(review_row.discovered_at))
    return {
        ReleaseClass.NEW_RELEASE: EntryLabel.NEW_RELEASE,
        ReleaseClass.OLDER_LITERATURE: EntryLabel.OLDER,
        ReleaseClass.UNKNOWN: EntryLabel.UNDATED,
    }[release_class].value


def _reported_priority(
    connection: sqlite3.Connection,
    previous_item: PreviousReportItem,
    cutoff_at: str,
    reportable_topic_ids: frozenset[str],
) -> int | None:
    if previous_item.reading_priority is not None:
        return previous_item.reading_priority
    # Reported before scores were frozen: use its assessments as of now.
    reported_best = best_topic_assessment(
        _reportable_assessments(connection, previous_item.review_id, cutoff_at, reportable_topic_ids)
    )
    return None if reported_best is None else round(reported_best.priority_score_out_of_100)
