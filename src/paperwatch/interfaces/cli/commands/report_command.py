"""`paperwatch report [--date YYYY-MM-DD] [--early | --now]`: publish one coherent Markdown report per reporting date.

The publication stages (freeze, synthesize, render, publish) and how a rerun resumes are described in
paperwatch.app.report_run; which date and cutoff each option means, in paperwatch.pipeline.reporting.report_schedule.
This module resolves the report date from the arguments, runs the publication, and prints what it did. With --now,
when today's report is already published, it also says how many finished readings wait for the next report and how to
look at them now.
"""

from __future__ import annotations

import argparse
import shlex

from paperwatch.app.context import AppContext
from paperwatch.app.operator_requests import apply_operator_requests
from paperwatch.app.report_run import ReportRunResult, find_readings_held_for_next_report, publish_daily_report
from paperwatch.config import ReportSettings
from paperwatch.core.clock import utc_now
from paperwatch.core.errors import ConfigurationError
from paperwatch.core.plurals import count_noun
from paperwatch.pipeline.reporting.daily_report_rendering import describe_moment_in_report_timezone
from paperwatch.pipeline.reporting.report_schedule import resolve_report_timing


def run_report_command(app: AppContext, arguments: argparse.Namespace) -> int:
    publish_early = getattr(arguments, "publish_early", False)
    publish_now = getattr(arguments, "publish_now", False)
    if publish_early and publish_now:
        raise ConfigurationError("--early and --now cannot be combined: --now covers both sides of the cutoff")
    apply_operator_requests(app)  # dashboard requests take effect before the report freezes its snapshot
    moment = utc_now()
    timing = resolve_report_timing(
        app.config.report, moment, arguments.report_date, publish_early=publish_early, publish_now=publish_now
    )
    result = publish_daily_report(app, timing)
    if result.already_published:
        if result.restored_missing_file:
            print(f"restored missing report file {result.report_output_path}")
        print(
            f"report for {result.report_date} already published "
            f"({_describe_cutoff(result, app.config.report)}, {count_noun(result.published_paper_count, 'paper')}): "
            f"{result.report_output_path}"
        )
        if publish_now:  # reports never change once published: say where the newer readings are
            held = find_readings_held_for_next_report(app.connection, app.config.report, utc_now())
            print(
                held.describe(
                    app.config.report.timezone,
                    paper_notes_dir=app.config.paper_notes_dir,
                    command=f"paperwatch --home {shlex.quote(str(app.config.home_dir))}",
                )
            )
        return 0
    print(
        f"published report for {result.report_date} with {count_noun(result.published_paper_count, 'paper')} "
        f"(synthesis: {result.synthesis_status}; {_describe_cutoff(result, app.config.report)}): "
        f"{result.report_output_path}"
    )
    return 0


def _describe_cutoff(result: ReportRunResult, report_settings: ReportSettings) -> str:
    return f"cutoff {describe_moment_in_report_timezone(result.cutoff_at, report_settings.timezone)}"
