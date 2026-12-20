"""[report]: when the daily report is cut off, how many papers it recommends, and the writer's deadline."""

from __future__ import annotations

from dataclasses import dataclass, replace
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from paperwatch.config.loading import require_clock_time
from paperwatch.config.machine_timezone import detect_machine_timezone_name
from paperwatch.core.errors import ConfigurationError


@dataclass(frozen=True)
class ReportSettings:
    # An IANA name. Empty (the key left out): the machine's own time zone, resolved when the settings are loaded, so
    # every other module sees a real name.
    timezone: str = ""
    publish_time: str = "07:00"  # the cutoff: reviews completed later belong to the next report
    max_papers_per_report: int = 15
    # Only reviews whose best topic score reaches this reading priority (0-100) are recommended.
    minimum_reading_priority: int = 65
    # Obtaining the inference slot, the writer call, its one repair, and validation must all finish
    # within this many minutes of the start of the synthesis, or the report falls back to the saved summaries.
    writer_deadline_minutes: int = 30


def resolve_report_timezone(report_settings: ReportSettings) -> ReportSettings:
    """The settings with the machine's time zone filled in when none is configured."""
    if report_settings.timezone.strip():
        return report_settings
    return replace(report_settings, timezone=detect_machine_timezone_name())


def validate_report_settings(report_settings: ReportSettings) -> None:
    try:
        ZoneInfo(report_settings.timezone)
    except (ZoneInfoNotFoundError, ValueError):
        raise ConfigurationError(f"report.timezone '{report_settings.timezone}' is not a known IANA timezone")
    require_clock_time(report_settings.publish_time)
    if report_settings.max_papers_per_report <= 0:
        raise ConfigurationError("report.max_papers_per_report must be positive")
    if not 0 <= report_settings.minimum_reading_priority <= 100:
        raise ConfigurationError("report.minimum_reading_priority must be between 0 and 100")
    if report_settings.writer_deadline_minutes <= 0:
        raise ConfigurationError("report.writer_deadline_minutes must be positive")
