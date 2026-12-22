"""One JSON-ready picture of paperwatch for the dashboard page: now, the plan until the next report, and history.

The timeline spans [now - history_hours, horizon], where the horizon is the end of the next report run, so the page shows yesterday evening, the night, and what is still to come on one axis.
Every timestamp is UTC in the stored format (2026-11-20T21:49:03Z); the page shows them in the report timezone.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta
from typing import Any

from paperwatch import __version__
from paperwatch.config import AppConfig
from paperwatch.core.clock import format_utc_timestamp
from paperwatch.interfaces.dashboard.activity_rows import load_activity_tree
from paperwatch.interfaces.dashboard.current_activity import describe_now
from paperwatch.interfaces.dashboard.daily_plan import describe_plan, next_report_cutoff_after
from paperwatch.interfaces.dashboard.recent_history import describe_history, latest_collect_run
from paperwatch.interfaces.dashboard.schedule_state import ScheduleState
from paperwatch.storage.dashboard_current_queries import load_running_job_ids
from paperwatch.storage.dashboard_report_queries import load_published_report_dates_from
from paperwatch.storage.database import read_schema_version
from paperwatch.topics.active_topics import load_active_topics

MINIMUM_HORIZON_AHEAD = timedelta(hours=6)
HORIZON_AFTER_CUTOFF = timedelta(hours=2)  # the report run's end


def build_dashboard_snapshot(
    connection: sqlite3.Connection,
    app_config: AppConfig,
    *,
    now: datetime,
    history_hours: float,
    schedule: ScheduleState,
) -> dict[str, Any]:
    window_start = now - timedelta(hours=history_hours)
    published_report_dates = load_published_report_dates_from(
        connection, now.astimezone(app_config.report_timezone).date().isoformat()
    )
    next_report_cutoff = next_report_cutoff_after(now, app_config, published_report_dates)
    horizon_end = max(next_report_cutoff + HORIZON_AFTER_CUTOFF, now + MINIMUM_HORIZON_AHEAD)
    activity = load_activity_tree(connection, window_start, process_run_dir=app_config.process_run_dir)

    running_job_ids = load_running_job_ids(connection, format_utc_timestamp(now))
    history = describe_history(
        connection, app_config, now=now, window_start=window_start, activity=activity, running_job_ids=running_job_ids
    )
    return {
        "meta": {
            "generated_at": format_utc_timestamp(now),
            "version": __version__,
            "home": str(app_config.home_dir),
            "timezone": app_config.report.timezone,
            "banner": app_config.display.banner,  # operator text from [display]; the page inserts it as text
            "schema_version": read_schema_version(connection),
            "window_start": format_utc_timestamp(window_start),
            "horizon_end": format_utc_timestamp(horizon_end),
            # keys only (untrusted text, inserted as text by the page): questions stay private
            "topics": [topic.topic_key for topic in load_active_topics(connection)],
        },
        "now": describe_now(
            connection,
            app_config,
            now=now,
            activity=activity,
            schedule=schedule,
            next_report_cutoff=next_report_cutoff,
            last_collect_run=latest_collect_run(connection, history["lanes"]["collect"]),
        ),
        "plan": describe_plan(
            connection,
            app_config,
            now=now,
            window_start=window_start,
            horizon_end=horizon_end,
            schedule=schedule,
            next_report_cutoff=next_report_cutoff,
            published_report_dates=published_report_dates,
        ),
        "history": history,
    }
