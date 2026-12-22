"""How long a scheduled command may run. `paperwatch run` and the systemd units stop a `collect` or `report` that runs
longer, and a run that should have ended this long ago counts as overdue (paperwatch.app.scheduler.due_runs)."""

from __future__ import annotations

from datetime import timedelta

from paperwatch.config import ReportSettings

COLLECT_TIME_LIMIT = timedelta(hours=2)
# What a report does besides the overview, whose writer has a deadline of its own: choose the papers, render, publish.
REPORT_TIME_BESIDES_THE_WRITER = timedelta(minutes=20)


def report_time_limit(report_settings: ReportSettings, report_count: int = 1) -> timedelta:
    """The limit of one `report` run that writes `report_count` reports (it finishes the ones that were left
    unfinished first). It never ends before a writer's own deadline ([report] writer_deadline_minutes)."""
    return report_count * timedelta(minutes=report_settings.writer_deadline_minutes) + REPORT_TIME_BESIDES_THE_WRITER
