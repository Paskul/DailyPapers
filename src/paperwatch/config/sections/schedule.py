"""[schedule]: the local times at which `collect` runs."""

from __future__ import annotations

from dataclasses import dataclass

from paperwatch.config.loading import require_clock_time
from paperwatch.core.errors import ConfigurationError


@dataclass(frozen=True)
class ScheduleSettings:
    collect_times: tuple[str, ...] = ("00:30", "06:30", "12:30", "18:30")


def validate_schedule_settings(schedule_settings: ScheduleSettings) -> None:
    if not schedule_settings.collect_times:
        raise ConfigurationError(
            "schedule.collect_times must hold at least one time",
            operator_hint='write the times as "HH:MM", e.g. collect_times = ["06:30"]; a schedule with no time has '
            "no systemd timer that can be enabled",
        )
    for collect_time in schedule_settings.collect_times:
        require_clock_time(collect_time)
