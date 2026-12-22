"""Publication of one coherent Markdown report per reporting date (`paperwatch report`).

Publication runs in recoverable stages, one process at a time (state/report-publication.lock) and one row per date:
  1. FREEZE    at the cutoff, one short transaction saves the snapshot: the selected reviews (with labels, frozen
               scores, and update details), the opening's statistics, the comparisons involved, and the corrections
               due. The report is now `writing`. (pipeline/reporting/report_snapshot.py)
  2. SYNTHESIZE  reserve the next inference slot and run the writer under the deadline, or fall back to the saved
               summaries with a label. Not called when nothing was selected. (pipeline/reporting/report_synthesis.py)
  3. RENDER    the Markdown from the snapshot, the saved reviews, and the synthesis; save the exact bytes and the
               synthesis in one transaction. The report is now `pending`. (pipeline/reporting/daily_report_rendering.py)
  4. PUBLISH   restore any missing reading or comparison note from the database, write the report through a temp
               file and an atomic rename, then mark the report `published`.
A rerun resumes where the previous run stopped: `writing` -> synthesize again over the same frozen selection;
`pending` -> write the saved bytes (a kill between the rename and the database update republishes identical bytes);
`published` -> restore the file from the saved bytes if it was deleted, otherwise change nothing.
A report of an earlier date that never got that far is finished before a newer one (app/unfinished_reports.py).
Eligibility and the default date are explained in pipeline/reporting/report_schedule.py and
pipeline/reporting/report_selection.py.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

from paperwatch.app.context import AppContext, extracted_text_settings
from paperwatch.app.reviewed_texts import reviewed_text_reader
from paperwatch.config import ReportSettings
from paperwatch.core.clock import format_utc_timestamp, utc_now_timestamp
from paperwatch.core.errors import DatabaseError, UnsafeOutputPath
from paperwatch.core.file_output import make_output_file_group_readable, write_output_file_atomically
from paperwatch.core.plurals import count_noun
from paperwatch.pipeline.reporting.daily_report_rendering import (
    describe_moment_in_report_timezone,
    render_daily_report,
)
from paperwatch.pipeline.reporting.publication_lock import hold_report_publication_lock
from paperwatch.pipeline.reporting.report_comparisons import load_comparison_summaries
from paperwatch.pipeline.reporting.report_schedule import (
    ReportTiming,
    local_date_at,
    scheduled_cutoff_for_report_date,
)
from paperwatch.pipeline.reporting.report_selection import select_report_entries
from paperwatch.pipeline.reporting.report_snapshot import (
    REPORT_STATUS_PENDING,
    REPORT_STATUS_PUBLISHED,
    REPORT_STATUS_WRITING,
    ReportSnapshot,
    freeze_report_snapshot,
    load_frozen_report_snapshot,
)
from paperwatch.pipeline.reporting.report_synthesis import ReportSynthesis, write_report_synthesis
from paperwatch.rendering.comparison_notes import restore_missing_comparison_notes
from paperwatch.rendering.note_locations import daily_report_path
from paperwatch.rendering.notes import SelectedReview
from paperwatch.rendering.review_notes import load_selected_review, write_paper_note_if_missing
from paperwatch.storage.activity_log import COMPONENT_REPORT, recorded_activity
from paperwatch.storage.database import write_transaction
from paperwatch.storage.report_snapshots import load_frozen_report_row
from paperwatch.storage.reports import (
    RenderedReport,
    ReportPublicationState,
    load_previously_reported_review_ids,
    load_report_publication_state,
    load_report_review_ids,
    mark_report_published,
    save_rendered_report,
)
from paperwatch.topics.active_topics import load_active_topics
from paperwatch.topics.research_profile import load_active_seed_library_paper_ids

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReportRunResult:
    """What one publication run did, for the operator."""

    report_date: str
    report_output_path: Path
    already_published: bool
    restored_missing_file: bool = False  # an already published report's file was rewritten from the saved bytes
    published_paper_count: int = 0  # the papers the report lists (also when it was published before)
    synthesis_status: str | None = None
    cutoff_at: str = ""  # the report's stored eligibility cutoff (UTC timestamp)
    scheduled_cutoff_at: str = ""

    def describe_cutoff(self, timezone_name: str) -> str:
        return f"cutoff {describe_moment_in_report_timezone(self.cutoff_at, timezone_name)}"

    def describe_publication(self, timezone_name: str) -> str:
        """One line for the operator: what was published now, and where."""
        return (
            f"published report for {self.report_date} with {count_noun(self.published_paper_count, 'paper')} "
            f"(synthesis: {self.synthesis_status}; {self.describe_cutoff(timezone_name)}): {self.report_output_path}"
        )


@dataclass(frozen=True)
class ReadingsHeldForNextReport:
    """Finished readings that no published report holds yet, as the next scheduled report would see them now."""

    next_report_date: str  # YYYY-MM-DD in the report timezone
    next_scheduled_cutoff_at: datetime  # UTC
    qualifying_count: int  # reach the reading-priority floor: the next report lists them (up to its size limit)
    below_floor_count: int  # finished, but below the floor: they appear in no report

    def describe(self, timezone_name: str, *, paper_notes_dir: Path, command: str = "paperwatch") -> str:
        """One line for the operator: how many readings wait, for which report, and how to look at them now (each
        reading's note is written when the reading finishes). `command` is how the operator calls paperwatch."""
        next_cutoff = describe_moment_in_report_timezone(
            format_utc_timestamp(self.next_scheduled_cutoff_at), timezone_name
        )
        below_floor = (
            f" ({self.below_floor_count} more below the reading-priority floor appear in no report)"
            if self.below_floor_count
            else ""
        )
        return (
            f"{count_noun(self.qualifying_count, 'finished reading')} held for the report of "
            f"{self.next_report_date} (cutoff {next_cutoff}){below_floor}; read them now as notes in "
            f"{paper_notes_dir} or in the dashboard's Papers view (`{command} dashboard`)"
        )


def find_readings_held_for_next_report(
    connection: sqlite3.Connection, report_settings: ReportSettings, moment: datetime
) -> ReadingsHeldForNextReport:
    """What the report after today's would select if it were frozen at `moment`. Reads only; writes nothing."""
    next_report_date: date = local_date_at(moment, report_settings) + timedelta(days=1)
    topics = load_active_topics(connection)
    selection = select_report_entries(
        connection,
        report_date=next_report_date.isoformat(),
        cutoff_at=format_utc_timestamp(moment),
        minimum_reading_priority=report_settings.minimum_reading_priority,
        maximum_entries=2**31,  # count every qualifying reading, not only those one report would show
        excluded_paper_ids=load_active_seed_library_paper_ids(connection, topics),
        reportable_topic_ids=frozenset(topic.topic_id for topic in topics),
    )
    return ReadingsHeldForNextReport(
        next_report_date=next_report_date.isoformat(),
        next_scheduled_cutoff_at=scheduled_cutoff_for_report_date(next_report_date, report_settings),
        qualifying_count=len(selection.entries),
        below_floor_count=selection.below_floor_count,
    )


def publish_daily_report(app: AppContext, timing: ReportTiming, *, catch_up: bool = False) -> ReportRunResult:
    """Run the stages that are still open for the report date of `timing`, holding the publication lock. `catch_up`
    marks a try to finish an older report while a later one waits: the activity log counts these."""
    report_date = timing.report_date
    report_output_path = daily_report_path(app.config.daily_reports_dir, report_date)

    with (
        hold_report_publication_lock(app.config.report_publication_lock_path),
        recorded_activity(
            app.connection,
            "run",
            {"report_date": report_date, "early": timing.published_early, "catch_up": catch_up},
            component=COMPONENT_REPORT,
        ) as run_activity,
    ):
        report_state = load_report_publication_state(app.connection, report_date)
        if report_state is not None and report_state.status == REPORT_STATUS_PUBLISHED:
            restored_missing_file = not report_output_path.exists()
            if restored_missing_file:  # restore a deleted file from the saved bytes
                write_output_file_atomically(
                    report_output_path,
                    _required_rendered_bytes(report_state),
                    containing_dir=app.config.daily_reports_dir,
                )
            make_output_file_group_readable(report_output_path)
            run_activity.end_as("already_published")
            frozen_row = load_frozen_report_row(app.connection, report_date)
            return ReportRunResult(
                report_date,
                report_output_path,
                already_published=True,
                restored_missing_file=restored_missing_file,
                published_paper_count=len(load_report_review_ids(app.connection, report_date)),
                cutoff_at=frozen_row.cutoff_at,
                scheduled_cutoff_at=frozen_row.scheduled_cutoff_at,
            )

        if report_state is None:  # stage 1
            topics = app.load_active_topics(pause_expired=True)
            with recorded_activity(app.connection, "freeze"):
                freeze_report_snapshot(
                    app.connection,
                    app.config.report,
                    topics,
                    timing,
                    report_output_path,
                    active_seed_paper_ids=load_active_seed_library_paper_ids(app.connection, topics),
                    hosted_by_model_name={model.name: model.is_hosted for model in app.model_registry.models},
                    read_reviewed_text=reviewed_text_reader(app.connection, extracted_text_settings(app.config)),
                )
            report_state = _load_existing_report_state(app.connection, report_date)
        if report_state.status == REPORT_STATUS_WRITING:  # stages 2 and 3 (also after a crash in them)
            with recorded_activity(app.connection, "synthesize"):
                _synthesize_and_render(app, report_date)
        with recorded_activity(app.connection, "publish"):
            published_paper_count = _publish_saved_report(app, report_date, report_output_path)  # stage 4
        run_activity.add_detail(papers=published_paper_count)

    frozen_row = load_frozen_report_row(app.connection, report_date)
    return ReportRunResult(
        report_date,
        report_output_path,
        already_published=False,
        published_paper_count=published_paper_count,
        synthesis_status=_load_existing_report_state(app.connection, report_date).synthesis_status,
        cutoff_at=frozen_row.cutoff_at,
        scheduled_cutoff_at=frozen_row.scheduled_cutoff_at,
    )


def _load_existing_report_state(connection: sqlite3.Connection, report_date: str) -> ReportPublicationState:
    """The report row a later stage relies on (stage 1 saved it)."""
    report_state = load_report_publication_state(connection, report_date)
    if report_state is None:
        raise DatabaseError(f"the report row for {report_date} is missing")
    return report_state


def _synthesize_and_render(app: AppContext, report_date: str) -> None:
    snapshot = load_frozen_report_snapshot(app.connection, report_date)
    selected_reviews = load_selected_reviews_as_frozen(app.connection, snapshot)
    comparisons = load_comparison_summaries(app.connection, snapshot.comparison_ids)
    synthesis = write_report_synthesis(
        app, app.config.report, app.load_active_topics(), snapshot, selected_reviews, comparisons
    )
    report_bytes = render_daily_report(
        snapshot, selected_reviews, comparisons, synthesis, banner=app.config.display.banner
    ).encode("utf-8")
    _save_rendered_report(app.connection, report_date, report_bytes, synthesis)


def load_selected_reviews_as_frozen(connection: sqlite3.Connection, snapshot: ReportSnapshot) -> list[SelectedReview]:
    """The selected reviews in rank order, with topic assessments as of the cutoff."""
    return [
        load_selected_review(connection, entry.review_id, rank=entry.rank, assessed_no_later_than=snapshot.cutoff_at)
        for entry in snapshot.entries
    ]


def _save_rendered_report(
    connection: sqlite3.Connection, report_date: str, report_bytes: bytes, synthesis: ReportSynthesis
) -> None:
    synthesis_record = synthesis.synthesis_record()
    rendered_report = RenderedReport(
        rendered_bytes=report_bytes,
        rendered_sha256=hashlib.sha256(report_bytes).hexdigest(),
        synthesis_status=synthesis.synthesis_status,
        synthesis_json=None if synthesis_record is None else json.dumps(synthesis_record, ensure_ascii=False),
        fallback_reason=synthesis.fallback_reason,
    )
    with write_transaction(connection):
        save_rendered_report(
            connection, report_date, rendered_report, from_status=REPORT_STATUS_WRITING, to_status=REPORT_STATUS_PENDING
        )


def _publish_saved_report(app: AppContext, report_date: str, report_output_path: Path) -> int:
    """Restore missing notes first, then write the saved bytes atomically, then mark the report published. A note
    whose ids are not internal ids is skipped and logged by name (UnsafeOutputPath); the report is still published."""
    report_state = _load_existing_report_state(app.connection, report_date)
    entry_review_ids = load_report_review_ids(app.connection, report_date)
    # Notes render from the saved review, exactly as the worker wrote them; an update links the earlier note too.
    for review_id in [*entry_review_ids, *load_previously_reported_review_ids(app.connection, report_date)]:
        try:
            write_paper_note_if_missing(
                app.config.paper_notes_dir,
                load_selected_review(app.connection, review_id),
                banner=app.config.display.banner,
            )
        except UnsafeOutputPath as unsafe_path:
            logger.warning("reading note of review %r not written: %s", review_id[:80], unsafe_path)
    restore_missing_comparison_notes(app.connection, app.config.comparison_notes_dir, banner=app.config.display.banner)
    write_output_file_atomically(
        report_output_path, _required_rendered_bytes(report_state), containing_dir=app.config.daily_reports_dir
    )
    mark_report_published(app.connection, report_date, status=REPORT_STATUS_PUBLISHED, published_at=utc_now_timestamp())
    return len(entry_review_ids)


def _required_rendered_bytes(report_state: ReportPublicationState) -> bytes:
    """The saved bytes of a report that is pending or published (the schema guarantees they exist)."""
    if report_state.rendered_bytes is None:
        raise DatabaseError(f"the report for {report_state.report_date} has no saved bytes")
    return report_state.rendered_bytes
