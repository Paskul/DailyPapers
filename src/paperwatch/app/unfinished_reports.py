"""Reports that were started and never published: which one `paperwatch report` finishes first, and when it gives up.

A report chooses its papers when it starts. A crash, a full disk or a power cut after that moment leaves it unfinished,
and a newer report must not run first: it would choose the same papers again. So every `report` run finishes the older
unfinished reports before the one it was asked for, oldest first, each with the papers it had chosen.

A report that fails every time must not hold up the later ones for ever. Each failed try ends the run, and the usual
retry follows; after CATCH_UP_TRIES tries the report is set aside. The later reports then go on without it, and may list
its papers, because only a published report recommends. `report --date D` still tries it again.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable

from paperwatch.app.context import AppContext
from paperwatch.app.report_run import publish_daily_report
from paperwatch.core.clock import utc_now
from paperwatch.core.plurals import count_noun
from paperwatch.pipeline.reporting.report_schedule import resolve_report_timing
from paperwatch.storage.reports import UnfinishedReport, load_unfinished_reports

CATCH_UP_TRIES = 3  # runs that may fail on an older report before the later ones go on without it


def is_set_aside(report: UnfinishedReport) -> bool:
    return report.catch_up_tries >= CATCH_UP_TRIES


def describe_unfinished_report(report: UnfinishedReport) -> tuple[str, str]:
    """For the operator: which report it is, and how it gets finished (the command in `backticks`)."""
    description = _describe_start(report)
    if not is_set_aside(report):
        return description, "the next `paperwatch report` finishes it first"
    description += (
        f"; {count_noun(report.catch_up_tries, 'more try')} failed, so later reports go on without it and may list its "
        "papers"
    )
    return description, f"`paperwatch report --date {report.report_date}` tries it again"


def load_report_dates_to_finish(
    connection: sqlite3.Connection, is_writer_alive: Callable[[str | None], bool] | None = None
) -> frozenset[str]:
    """The dates that the next `report` run finishes: unfinished, not set aside, and not being written by a live
    process (`is_writer_alive`, as storage.reports.load_unfinished_reports takes it)."""
    return frozenset(
        report.report_date
        for report in load_unfinished_reports(connection, is_writer_alive)
        if not is_set_aside(report)
    )


def finish_older_reports(app: AppContext, report_date: str, say: Callable[[str], None]) -> None:
    """Finish every unfinished report dated before `report_date`, oldest first, and tell `say` what happens. A failure
    is raised: the run ends there, so that the usual retry tries again before the report of `report_date`."""
    for report in load_unfinished_reports(app.connection):
        if report.report_date >= report_date:
            continue
        if is_set_aside(report):
            say("; ".join(describe_unfinished_report(report)))
            continue
        say(f"{_describe_start(report)}; finishing it first (try {report.catch_up_tries + 1} of {CATCH_UP_TRIES})")
        timing = resolve_report_timing(app.config.report, utc_now(), report.report_date, publish_early=False)
        result = publish_daily_report(app, timing, catch_up=True)
        say(result.describe_publication(app.config.report.timezone))


def _describe_start(report: UnfinishedReport) -> str:
    return (
        f"the report for {report.report_date} was started and never published "
        f"({count_noun(report.paper_count, 'paper')})"
    )
