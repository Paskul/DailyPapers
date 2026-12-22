"""The frozen snapshot of one daily report: "At the cutoff, take a short database snapshot of completed,
eligible reviews ... Save the snapshot and the final Markdown bytes before publishing."

`freeze_report_snapshot` runs ONE short write transaction that reads everything the report needs and saves it:
  * the selection (report_items, with labels, frozen scores and update details),
  * the opening's statistics for the window since the previous report (found, screened, reviewed, backlog, source and
    model outages, time since the previous report),
  * the ids of completed comparisons that involve a selected review,
  * the corrections due for previously reported papers (marked as announced by this date),
  * the window's readings that the report does not rank ("Also read", report_also_read.py),
and records the report as `writing`. From then on the report is rendered only from this snapshot, so a rerun after a
crash renders the same selection, and reviews completed later stay for the next report.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

from paperwatch.config import ReportSettings
from paperwatch.core.clock import format_utc_timestamp, parse_utc_timestamp, utc_now_timestamp
from paperwatch.core.plurals import count_noun
from paperwatch.core.publication_dates import ReleaseClass, classify_release
from paperwatch.core.topic_records import ActiveTopic
from paperwatch.models.registry import MODEL_SERVICE_NAME_PREFIX
from paperwatch.pipeline.reporting.report_also_read import AlsoReadEntry, AlsoReadList, collect_also_read
from paperwatch.pipeline.reporting.report_schedule import ReportTiming
from paperwatch.pipeline.reporting.report_selection import (
    ReportEntry,
    ReviewedTextReader,
    VersionComparisons,
    reportable_reading_priority,
    select_report_entries,
)
from paperwatch.pipeline.reporting.report_title_only_notes import ReportNote, collect_report_notes
from paperwatch.pipeline.reporting.revision_changes import RevisionChange
from paperwatch.providers.provider_pauses import (
    PROVIDER_SERVICE_NAME_PREFIX,
    parse_provider_service_name,
    provider_display_name,
    route_display_name,
)
from paperwatch.storage.database import write_transaction
from paperwatch.storage.model_calls import model_was_last_hosted
from paperwatch.storage.report_snapshots import (
    NewReportItemRow,
    NewReportRow,
    count_failed_jobs,
    count_papers_discovered_in_window,
    count_papers_in_catalog,
    count_papers_screened_in_window,
    count_reviews_completed_by,
    count_reviews_completed_in_window,
    count_unfinished_jobs,
    insert_report_items,
    insert_report_row,
    load_blocked_searches_in_window,
    load_comparison_ids_involving_reviews,
    load_frozen_report_items,
    load_frozen_report_row,
    load_pending_withdrawal_corrections,
    load_report_before,
    load_reviews_completed_in_window_with_release_facts,
    load_service_names_with_prefix,
    mark_withdrawals_corrected,
)
from paperwatch.storage.service_health import ServiceHealthState, read_service_health_state

REPORT_STATUS_WRITING = "writing"  # snapshot frozen; synthesis and rendering not finished
REPORT_STATUS_PENDING = "pending"  # exact bytes saved; the file may not be written yet
REPORT_STATUS_PUBLISHED = "published"
BEGINNING_OF_TIME = "0000"  # sorts before every stored timestamp


@dataclass(frozen=True)
class ReportCorrection:
    """A previously reported paper that a provider now reports withdrawn or retracted.

    The historical report file is never altered; the next report carries this correction instead."""

    paper_id: str
    title: str
    notice_kind: str  # withdrawn | retracted
    first_reported_on: str  # report date (YYYY-MM-DD) that recommended it
    detected_at: str  # UTC timestamp of the provider notice


@dataclass(frozen=True)
class ReportStatistics:
    """The opening's numbers. "Window" means after the previous report's cutoff, up to this report's cutoff."""

    previous_report_date: str | None
    hours_since_previous_report: float | None
    papers_found_in_window: int
    papers_screened_in_window: int
    reviews_completed_in_window: int
    papers_in_catalog: int
    reviews_in_total: int
    eligible_held_for_later: int
    below_floor: int
    jobs_queued: int
    jobs_failed: int
    topics_configured: int
    source_outages: tuple[str, ...]  # host-written lines
    # Set when a model was unavailable at the snapshot or failed in the window: one part per model, each naming it.
    model_outage: str | None
    # New releases (first published at most 7 days before they were found) among the reviews completed in the window,
    # and the best reading priority among them, so the report can say when new releases were read but none reached
    # it. Older snapshots lack these.
    new_releases_reviewed_in_window: int = 0
    best_new_release_reading_priority: int | None = None
    # How many of those new releases this report lists, under any label (new release, update, re-assessed). Older
    # snapshots lack it: the opening then counts the entries labelled "new release".
    new_releases_selected: int | None = None


@dataclass(frozen=True)
class ReportSnapshot:
    report_date: str
    timezone_name: str
    publish_time: str
    scheduled_cutoff_at: str  # stored UTC timestamps
    cutoff_at: str
    published_early: bool
    minimum_reading_priority: int
    entries: tuple[ReportEntry, ...]
    statistics: ReportStatistics
    comparison_ids: tuple[str, ...]
    corrections: tuple[ReportCorrection, ...]
    # Papers noted since the previous report instead of read (no abstract or open text; report_title_only_notes.py).
    title_only_notes: tuple[ReportNote, ...] = ()
    # The window's readings the report does not rank (report_also_read.py). Older snapshots lack it: no section.
    also_read: AlsoReadList = field(default_factory=AlsoReadList)

    @property
    def selected_review_ids(self) -> list[str]:
        return [entry.review_id for entry in self.entries]

    def snapshot_record(self) -> dict[str, Any]:
        """What reports.snapshot_json stores (entries live in report_items, timing in the reports columns)."""
        return {
            "timezone_name": self.timezone_name,
            "publish_time": self.publish_time,
            "minimum_reading_priority": self.minimum_reading_priority,
            "statistics": asdict(self.statistics),
            "comparison_ids": list(self.comparison_ids),
            "corrections": [asdict(correction) for correction in self.corrections],
            "title_only_notes": [note.to_record() for note in self.title_only_notes],
            "also_read": [entry.to_record() for entry in self.also_read.entries],
            "also_read_not_shown": self.also_read.not_shown_count,
        }


# --------------------------------------------------------------------------------------------------------------------
# Freezing
# --------------------------------------------------------------------------------------------------------------------


def freeze_report_snapshot(
    connection: sqlite3.Connection,
    report_settings: ReportSettings,
    topics: tuple[ActiveTopic, ...],
    timing: ReportTiming,
    report_output_path: Path,
    *,
    active_seed_paper_ids: frozenset[str],
    hosted_by_model_name: Mapping[str, bool] | None = None,
    read_reviewed_text: ReviewedTextReader | None = None,
) -> ReportSnapshot:
    """Read and save the snapshot in one transaction; the report row becomes `writing`. `hosted_by_model_name`
    tells, per configured model, whether it is hosted, so an outage names it rightly. `read_reviewed_text` serves the
    comparison of two versions of a paper, which is done before the transaction (VersionComparisons)."""
    cutoff_at = format_utc_timestamp(timing.cutoff_at)
    reportable_topic_ids = frozenset(topic.topic_id for topic in topics)
    select_entries = partial(
        select_report_entries,
        connection,
        report_date=timing.report_date,
        cutoff_at=cutoff_at,
        minimum_reading_priority=report_settings.minimum_reading_priority,
        maximum_entries=report_settings.max_papers_per_report,
        excluded_paper_ids=active_seed_paper_ids,
        reportable_topic_ids=reportable_topic_ids,
        version_comparisons=VersionComparisons(read_reviewed_text),
    )
    select_entries()  # does the slow comparisons of paper versions while nobody waits for the write lock
    with write_transaction(connection):
        selection = select_entries()
        snapshot = ReportSnapshot(
            report_date=timing.report_date,
            timezone_name=report_settings.timezone,
            publish_time=report_settings.publish_time,
            scheduled_cutoff_at=format_utc_timestamp(timing.scheduled_cutoff_at),
            cutoff_at=cutoff_at,
            published_early=timing.published_early,
            minimum_reading_priority=report_settings.minimum_reading_priority,
            entries=selection.entries,
            statistics=_collect_statistics(
                connection,
                len(topics),
                timing,
                cutoff_at,
                eligible_held_for_later=selection.eligible_held_for_later_count,
                below_floor=selection.below_floor_count,
                hosted_by_model_name=hosted_by_model_name or {},
                new_release_rule=_NewReleaseRule(
                    reportable_topic_ids=frozenset(topic.topic_id for topic in topics),
                    excluded_paper_ids=active_seed_paper_ids,
                    selected_paper_ids=frozenset(entry.paper_id for entry in selection.entries),
                ),
            ),
            comparison_ids=_comparisons_involving(
                connection, [entry.review_id for entry in selection.entries], cutoff_at
            ),
            corrections=_pending_corrections(connection, timing.report_date),
            title_only_notes=collect_report_notes(
                connection,
                (_previous_cutoff(connection, timing.report_date), cutoff_at),
                frozenset(topic.topic_id for topic in topics),
            ),
            also_read=collect_also_read(
                connection,
                (_previous_cutoff(connection, timing.report_date), cutoff_at),
                ranked_review_ids=frozenset(entry.review_id for entry in selection.entries),
                unranked_reason_by_review_id=selection.unranked_reason_by_review_id,
                reportable_topic_ids=reportable_topic_ids,
            ),
        )
        _save_frozen_snapshot(connection, snapshot, report_output_path)
    return snapshot


def _save_frozen_snapshot(connection: sqlite3.Connection, snapshot: ReportSnapshot, report_output_path: Path) -> None:
    mark_withdrawals_corrected(
        connection, snapshot.report_date, [correction.paper_id for correction in snapshot.corrections]
    )
    insert_report_row(
        connection,
        NewReportRow(
            report_date=snapshot.report_date,
            scheduled_cutoff_at=snapshot.scheduled_cutoff_at,
            cutoff_at=snapshot.cutoff_at,
            published_early=snapshot.published_early,
            status=REPORT_STATUS_WRITING,
            output_path=str(report_output_path),
            snapshot_json=json.dumps(snapshot.snapshot_record(), ensure_ascii=False),
            created_at=utc_now_timestamp(),
        ),
    )
    insert_report_items(
        connection,
        [
            NewReportItemRow(
                report_date=snapshot.report_date,
                rank=entry.rank,
                paper_id=entry.paper_id,
                review_id=entry.review_id,
                entry_label=entry.entry_label,
                reading_priority=entry.reading_priority,
                best_topic_id=entry.best_topic_id,
                previous_review_id=entry.previous_review_id,
                previous_report_date=entry.previous_report_date,
                revision_changes_json=json.dumps(
                    [change.to_record() for change in entry.revision_changes], ensure_ascii=False
                ),
            )
            for entry in snapshot.entries
        ],
    )


# --------------------------------------------------------------------------------------------------------------------
# Loading a frozen snapshot (rerun after a crash)
# --------------------------------------------------------------------------------------------------------------------


def load_frozen_report_snapshot(connection: sqlite3.Connection, report_date: str) -> ReportSnapshot:
    report_row = load_frozen_report_row(connection, report_date)
    snapshot_record = json.loads(report_row.snapshot_json or "{}")
    entries = tuple(
        ReportEntry(
            rank=item_row.rank,
            paper_id=item_row.paper_id,
            review_id=item_row.review_id,
            entry_label=item_row.entry_label,
            reading_priority=item_row.reading_priority,
            best_topic_id=item_row.best_topic_id,
            coverage=item_row.coverage,
            previous_review_id=item_row.previous_review_id,
            previous_report_date=item_row.previous_report_date,
            revision_changes=tuple(
                RevisionChange.from_record(record) for record in json.loads(item_row.revision_changes_json)
            ),
        )
        for item_row in load_frozen_report_items(connection, report_date)
    )
    statistics_record = snapshot_record["statistics"]
    return ReportSnapshot(
        report_date=report_date,
        timezone_name=snapshot_record["timezone_name"],
        publish_time=snapshot_record["publish_time"],
        scheduled_cutoff_at=report_row.scheduled_cutoff_at,
        cutoff_at=report_row.cutoff_at,
        published_early=report_row.published_early,
        minimum_reading_priority=snapshot_record["minimum_reading_priority"],
        entries=entries,
        statistics=ReportStatistics(
            **{**statistics_record, "source_outages": tuple(statistics_record["source_outages"])}
        ),
        comparison_ids=tuple(snapshot_record["comparison_ids"]),
        corrections=tuple(ReportCorrection(**record) for record in snapshot_record["corrections"]),
        title_only_notes=tuple(
            ReportNote.from_record(record) for record in snapshot_record.get("title_only_notes", [])
        ),
        also_read=AlsoReadList(
            entries=tuple(AlsoReadEntry.from_record(record) for record in snapshot_record.get("also_read", [])),
            not_shown_count=snapshot_record.get("also_read_not_shown", 0),
        ),
    )


def _previous_cutoff(connection: sqlite3.Connection, report_date: str) -> str:
    previous_report = load_report_before(connection, report_date)
    return previous_report.cutoff_at if previous_report else BEGINNING_OF_TIME


# --------------------------------------------------------------------------------------------------------------------
# What the snapshot reads
# --------------------------------------------------------------------------------------------------------------------


def _collect_statistics(
    connection: sqlite3.Connection,
    configured_topic_count: int,
    timing: ReportTiming,
    cutoff_at: str,
    *,
    eligible_held_for_later: int,
    below_floor: int,
    hosted_by_model_name: Mapping[str, bool],
    new_release_rule: _NewReleaseRule,
) -> ReportStatistics:
    previous_report = load_report_before(connection, timing.report_date)
    window_start = previous_report.cutoff_at if previous_report else BEGINNING_OF_TIME
    window = (window_start, cutoff_at)

    new_release_priorities = _new_release_reading_priorities(connection, window, new_release_rule)
    hours_since_previous = None
    if previous_report is not None:
        hours_since_previous = round(
            (timing.cutoff_at - parse_utc_timestamp(previous_report.cutoff_at)).total_seconds() / 3600, 1
        )
    return ReportStatistics(
        previous_report_date=previous_report.report_date if previous_report else None,
        hours_since_previous_report=hours_since_previous,
        papers_found_in_window=count_papers_discovered_in_window(connection, window),
        papers_screened_in_window=count_papers_screened_in_window(connection, window),
        reviews_completed_in_window=count_reviews_completed_in_window(connection, window),
        papers_in_catalog=count_papers_in_catalog(connection, cutoff_at),
        reviews_in_total=count_reviews_completed_by(connection, cutoff_at),
        eligible_held_for_later=eligible_held_for_later,
        below_floor=below_floor,
        jobs_queued=count_unfinished_jobs(connection, cutoff_at),
        jobs_failed=count_failed_jobs(connection, cutoff_at),
        topics_configured=configured_topic_count,
        source_outages=_describe_source_outages(connection, window),
        model_outage=_describe_model_outages(connection, window, hosted_by_model_name),
        new_releases_reviewed_in_window=len(new_release_priorities),
        best_new_release_reading_priority=max(new_release_priorities.values(), default=None),
        new_releases_selected=len(new_release_priorities.keys() & new_release_rule.selected_paper_ids),
    )


@dataclass(frozen=True)
class _NewReleaseRule:
    """What the selection counts, so the opening's line about new releases agrees with it."""

    reportable_topic_ids: frozenset[str]  # the active topics
    excluded_paper_ids: frozenset[str]  # the active seed library
    selected_paper_ids: frozenset[str]  # the papers this report lists, under any label


def _new_release_reading_priorities(
    connection: sqlite3.Connection, window: tuple[str, str], rule: _NewReleaseRule
) -> dict[str, int]:
    """{paper id: reading priority} of each new release whose latest review at the cutoff was completed in the
    window, with the priority the selection gives it (active topics, assessed by the cutoff; 0 if not rated)."""
    priorities: dict[str, int] = {}
    for review_row in load_reviews_completed_in_window_with_release_facts(connection, window):
        if review_row.paper_id in rule.excluded_paper_ids:
            continue
        release_class = classify_release(review_row.first_published_date, parse_utc_timestamp(review_row.discovered_at))
        if release_class == ReleaseClass.NEW_RELEASE:
            reading_priority = reportable_reading_priority(
                connection, review_row.review_id, window[1], rule.reportable_topic_ids
            )
            priorities[review_row.paper_id] = reading_priority or 0
    return priorities


def _describe_service_outage(health: ServiceHealthState, window: tuple[str, str], *, include_error: bool) -> str | None:
    """A description when the service is paused now, or failed inside the window; None when it was healthy."""
    cutoff = parse_utc_timestamp(window[1])
    # A pause that began after the cutoff (the report is written later) was not in force at the cutoff.
    started_by_cutoff = health.last_failure_at is not None and health.last_failure_at <= window[1]
    if started_by_cutoff and (paused_until := health.pause_end_at(cutoff)) is not None:
        description = (
            f"unavailable at the cutoff ({count_noun(health.consecutive_failures, 'consecutive failure')}, "
            f"paused until {format_utc_timestamp(paused_until)})"
        )
    elif health.last_failure_at and window[0] < health.last_failure_at <= window[1]:
        description = f"failed at least once since the previous report (last at {health.last_failure_at})"
    else:
        return None
    if include_error and health.last_error:
        description += f"; last error: {health.last_error[:200]}"
    return description


def _describe_model_outages(
    connection: sqlite3.Connection, window: tuple[str, str], hosted_by_model_name: Mapping[str, bool]
) -> str | None:
    """Every model that was paused at the cutoff or failed in the window, named as a local model server or a hosted
    model (a model no longer configured: by its latest call)."""
    descriptions = []
    for service_name in load_service_names_with_prefix(connection, MODEL_SERVICE_NAME_PREFIX):
        model_name = service_name.removeprefix(MODEL_SERVICE_NAME_PREFIX)
        description = _describe_service_outage(
            read_service_health_state(connection, service_name), window, include_error=True
        )
        if description is None:
            continue
        hosted = hosted_by_model_name.get(model_name, model_was_last_hosted(connection, model_name))
        label = "model" if hosted is None else ("hosted model" if hosted else "local model server")
        descriptions.append(f"{label} '{model_name}' {description}")
    return "; ".join(descriptions) or None


def _describe_source_outages(connection: sqlite3.Connection, window: tuple[str, str]) -> tuple[str, ...]:
    """Paper providers, and single routes of a provider, that were paused or failed, and searches that were blocked,
    inside the window. Provider error texts are left out: they can contain request details (keys are redacted in the ledger, not here)."""
    outage_lines = []
    for service_name in load_service_names_with_prefix(connection, PROVIDER_SERVICE_NAME_PREFIX):
        provider_name, operation = parse_provider_service_name(service_name)
        description = _describe_service_outage(
            read_service_health_state(connection, service_name), window, include_error=False
        )
        if not description:
            continue
        if operation is None:
            outage_lines.append(f"provider {provider_name} {description}")
        else:  # a partial outage: one route of the provider was refused, its other routes went on
            outage_lines.append(
                f"provider {provider_name}, {route_display_name(provider_name, operation)} only (refused with "
                f"HTTP 429; other {provider_display_name(provider_name)} requests continued), {description}"
            )
    for checkpoint in load_blocked_searches_in_window(connection, window):
        outage_lines.append(f"search {checkpoint.search_key} blocked: {checkpoint.stop_reason or 'no reason recorded'}")
    return tuple(outage_lines)


def _comparisons_involving(connection: sqlite3.Connection, review_ids: list[str], cutoff_at: str) -> tuple[str, ...]:
    """Completed comparisons (as of the cutoff) in which a selected review takes part."""
    return load_comparison_ids_involving_reviews(connection, review_ids, cutoff_at)


def _pending_corrections(connection: sqlite3.Connection, report_date: str) -> tuple[ReportCorrection, ...]:
    """Withdrawn or retracted papers that an earlier report recommended and no report has corrected yet."""
    return tuple(
        ReportCorrection(
            paper_id=row.paper_id,
            title=row.title,
            notice_kind=row.notice_kind,
            first_reported_on=row.first_reported_on,
            detected_at=row.detected_at,
        )
        for row in load_pending_withdrawal_corrections(connection, report_date)
    )
