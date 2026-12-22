"""The closing lines of `paperwatch run --once`: what the run did, where the report is, what needs attention, and
what to do next. Also printed when the run is stopped, then with what was finished and what was not.

Every number comes from the database (paperwatch.storage.once_run_queries), counted from the moment the run started,
and every path and command named is a real one. Nothing here changes the run's exit status.
"""

from __future__ import annotations

import shlex
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from paperwatch.app.report_run import find_readings_held_for_next_report
from paperwatch.app.scheduler.supervisor import OnceRunOutcome
from paperwatch.config import AppConfig
from paperwatch.core.clock import format_utc_timestamp
from paperwatch.core.plurals import count_noun
from paperwatch.models.registry import MODEL_SERVICE_NAME_PREFIX
from paperwatch.pipeline.fulltext.sandboxed_extractor import describe_extractor_readiness
from paperwatch.pipeline.reporting.daily_report_rendering import describe_moment_in_report_timezone
from paperwatch.pipeline.reporting.report_schedule import local_date_at
from paperwatch.pipeline.screening.embedding_progress import describe_duration
from paperwatch.providers.provider_gateway import PROVIDER_SERVICE_NAME_PREFIX
from paperwatch.storage.once_run_queries import (
    ReportPublicationRecord,
    RunResultCounts,
    count_results_since,
    load_paused_service_names,
    load_report_publication_record,
)

MODEL_COMPONENT = "model"


@dataclass(frozen=True)
class _SummaryContext:
    app_config: AppConfig
    outcome: OnceRunOutcome
    counts: RunResultCounts
    finished_at: datetime
    command: str  # `paperwatch --home <home>`, ready to paste
    reports_published_before: frozenset[str]  # report dates already published when the run started

    @property
    def logs_dir(self) -> Path:
        return self.app_config.scheduler_logs_dir


def summarize_once_run(
    connection: sqlite3.Connection,
    app_config: AppConfig,
    outcome: OnceRunOutcome,
    finished_at: datetime,
    *,
    reports_published_before: frozenset[str],
) -> list[str]:
    """The closing lines, in order, for the terminal. `reports_published_before`: the published report dates read
    before the run started (a report this run published is not among them)."""
    context = _SummaryContext(
        app_config=app_config,
        outcome=outcome,
        counts=count_results_since(connection, format_utc_timestamp(outcome.started_at)),
        finished_at=finished_at,
        command=f"paperwatch --home {shlex.quote(str(app_config.home_dir))}",
        reports_published_before=reports_published_before,
    )
    duration = describe_duration((finished_at - outcome.started_at).total_seconds())
    results = _describe_results(context)
    if outcome.interrupted:
        lines = [f"Stopped after {duration}. Finished before the stop: {results}."]
    else:
        lines = [f"Done in {duration}. {results[0].upper()}{results[1:]}."]
    lines += _report_lines(connection, context)
    attention = _attention_lines(connection, context)
    if attention:
        lines.append("Needs attention:")
        lines += [f"  - {line}" for line in attention]
    lines += [
        f"Next: `{context.command} run --dashboard` keeps this running every day, with the dashboard;",
        f"      `{context.command} status` shows where everything stands; logs are in {context.logs_dir}",
    ]
    return lines


def _describe_results(context: _SummaryContext) -> str:
    counts = context.counts
    readings = f"{counts.readings} read"
    if counts.readings_from_abstract_only:
        reason = (
            ": the PDF extractor is not set up"
            if not describe_extractor_readiness(context.app_config.extractor).ready
            else ""
        )
        readings += f" ({counts.readings_from_abstract_only} from the abstract only{reason})"
    return (
        f"{counts.papers_found:,} {'paper' if counts.papers_found == 1 else 'papers'} found, "
        f"{count_noun(counts.abstracts_rated, 'abstract')} rated, {readings}, "
        f"{count_noun(counts.comparisons, 'comparison')}, {counts.failed_jobs} failed"
    )


def _report_lines(connection: sqlite3.Connection, context: _SummaryContext) -> list[str]:
    report_settings = context.app_config.report
    report_date = local_date_at(context.finished_at, report_settings).isoformat()
    record = load_report_publication_record(connection, report_date)
    published_before = report_date in context.reports_published_before
    if record is not None and record.status == "published" and not published_before:
        return [f"Report: {record.output_path} ({describe_report_contents(record)})"]
    if record is not None and record.status == "published":
        held = find_readings_held_for_next_report(connection, report_settings, context.finished_at)
        return [
            (
                f"Report: today's report ({_describe_report(record, report_settings.timezone)}) was published "
                f"before this run and never changes: {record.output_path}"
            ),
            "  "
            + held.describe(
                report_settings.timezone, paper_notes_dir=context.app_config.paper_notes_dir, command=context.command
            ),
        ]
    publish_now = f"`{context.command} report --now` publishes it"
    if context.outcome.interrupted:
        unfinished = context.counts.unfinished_jobs
        return [
            (
                f"Not finished: {count_noun(unfinished, 'job')} still queued (the next run continues with them); "
                f"today's report was not published ({publish_now})"
            )
        ]
    return [f"Report: not published (see {context.logs_dir / 'report.log'}; {publish_now})"]


def describe_report_contents(record: ReportPublicationRecord) -> str:
    """'3 papers', '3 papers; 27 more read, listed under "Also read"', or, when none is ranked, '0 papers ranked;
    27 read, listed under "Also read"'."""
    ranked = count_noun(record.paper_count, "paper")
    if not record.also_read_count:
        return ranked
    if not record.paper_count:
        return f'{ranked} ranked; {record.also_read_count} read, listed under "Also read"'
    return f'{ranked}; {record.also_read_count} more read, listed under "Also read"'


def _describe_report(record: ReportPublicationRecord, timezone_name: str) -> str:
    cutoff = describe_moment_in_report_timezone(record.cutoff_at, timezone_name)
    return f"{record.report_date}, cutoff {cutoff}, {count_noun(record.paper_count, 'paper')}"


def _attention_lines(connection: sqlite3.Connection, context: _SummaryContext) -> list[str]:
    outcome, counts, command = context.outcome, context.counts, context.command
    lines: list[str] = []
    if outcome.collect_status not in (None, 0):
        lines.append(f"collect failed (status {outcome.collect_status}): see {context.logs_dir / 'collect.log'}")
    if counts.failed_jobs:
        by_component = ", ".join(
            f"{component}: {count}" for component, count in counts.failed_jobs_by_component.items()
        )
        lines.append(
            f"{count_noun(counts.failed_jobs, 'job')} failed ({by_component}): `{command} status jobs` shows why, "
            f"`{command} retry-failed` queues them again"
        )
    if outcome.gave_up_on_queue:
        lines.append(
            f"reading stopped after repeated failures; {count_noun(counts.unfinished_jobs, 'job')} still queued "
            f"(see {context.logs_dir / 'work.log'})"
        )
    moment = format_utc_timestamp(context.finished_at)
    paused_models = load_paused_service_names(connection, MODEL_SERVICE_NAME_PREFIX, moment)
    if paused_models or MODEL_COMPONENT in counts.failed_jobs_by_component:
        named = f" ({', '.join(paused_models)} paused after failed calls)" if paused_models else ""
        lines.append(f"the model did not answer{named}: `{command} doctor` checks the model server")
    for provider_name in load_paused_service_names(connection, PROVIDER_SERVICE_NAME_PREFIX, moment):
        lines.append(f"provider {provider_name} is paused after errors: `{command} status providers` shows until when")
    if counts.readings_from_abstract_only and not describe_extractor_readiness(context.app_config.extractor).ready:
        lines.append(
            f"the PDF extractor is not set up, so papers without an HTML version on arXiv are read from their "
            f"abstracts: `{command} status collection` says how to set it up"
        )
    if outcome.report_status not in (None, 0):
        lines.append(f"the report failed (status {outcome.report_status}): see {context.logs_dir / 'report.log'}")
    return lines
