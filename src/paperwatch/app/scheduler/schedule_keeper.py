"""Who keeps the daily schedule of a home: its systemd timers, `paperwatch run`, or nobody.

    timers   ./setup.sh installed the daily units, and their collect service names this home ([setup] daily_schedule);
    run      `paperwatch run` holds a row in the activity log from its start to its end, and the lock of its process
             token (paperwatch.storage.process_liveness): a row whose lock is gone belongs to a process that died;
    nobody   a new home, a demo home, and a home that its owner runs by hand or from cron with `run --once`.

Only a home that something keeps, or kept until it stopped, can be late: that is what `owner_counts_on_it` says. The newest of
`run` and `run --once` decides, so a `run --once` after `run` was stopped makes it a home that is run by hand again.
"""

from __future__ import annotations

import os
import shlex
import sqlite3
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from paperwatch.config import AppConfig
from paperwatch.config.unit_names import DAILY_COLLECT_SERVICE, DAILY_COLLECT_TIMER
from paperwatch.core.clock import format_utc_timestamp
from paperwatch.storage.process_liveness import is_process_token_alive
from paperwatch.storage.schedule_history import SchedulerRun, load_last_scheduler_run

SYSTEM_UNIT_DIR = Path("/etc/systemd/system")


class ScheduleKeeper(StrEnum):
    TIMERS = "daily"
    RUN = "run"
    NOBODY = "none"


@dataclass(frozen=True)
class ScheduleKeeping:
    """Who keeps the schedule now, and the last `paperwatch run` (None after a `run --once`, or without either)."""

    timer_unit_dir: Path | None  # where the timers of this home are installed
    daily_run: SchedulerRun | None
    daily_run_is_alive: bool

    @property
    def keeper(self) -> ScheduleKeeper:
        if self.timer_unit_dir is not None:
            return ScheduleKeeper.TIMERS
        return ScheduleKeeper.RUN if self.daily_run_is_alive else ScheduleKeeper.NOBODY

    @property
    def owner_counts_on_it(self) -> bool:
        """Whether the owner counts on the schedule, so that a missed collection or report must be told."""
        return self.timer_unit_dir is not None or self.daily_run is not None

    @property
    def lost_daily_run(self) -> SchedulerRun | None:
        """The last `paperwatch run`, when the schedule needs it and it ended without being stopped: it failed, was
        killed, or went off with the machine. One that was stopped is not lost: whoever stopped it knows."""
        if self.keeper != ScheduleKeeper.NOBODY or self.daily_run is None:
            return None
        was_stopped = self.daily_run.finished_at is not None and self.daily_run.failure is None
        return None if was_stopped else self.daily_run

    def describe(self) -> str:
        """For `paperwatch status`, e.g. 'kept by `paperwatch run` since 2026-11-29T08:00:00Z'."""
        if self.timer_unit_dir is not None:
            return "kept by the daily timers"
        if self.daily_run is None:
            return "neither `paperwatch run` nor the daily timers keep it"
        if self.daily_run_is_alive:
            return f"kept by `paperwatch run` since {format_utc_timestamp(self.daily_run.started_at)}"
        if self.daily_run.finished_at is not None:
            ended_at = format_utc_timestamp(self.daily_run.finished_at)
            return f"nothing runs on its own since `paperwatch run` ended at {ended_at}"
        return "nothing runs on its own: `paperwatch run` is gone"


def load_schedule_keeping(connection: sqlite3.Connection, app_config: AppConfig) -> ScheduleKeeping:
    """Reads the unit files and the activity log; asks systemd nothing."""
    last_run = load_last_scheduler_run(connection)
    daily_run = last_run if last_run is not None and not last_run.is_once else None
    return ScheduleKeeping(
        timer_unit_dir=find_timer_unit_dir(app_config.home_dir, daily_unit_dirs()),
        daily_run=daily_run,
        daily_run_is_alive=daily_run is not None
        and daily_run.finished_at is None
        and is_process_token_alive(app_config.process_run_dir, daily_run.process_token),
    )


def daily_unit_dirs() -> tuple[Path, ...]:
    """Where ./setup.sh installs the daily units: for the whole system, or for the user."""
    return (SYSTEM_UNIT_DIR, user_unit_dir())


def user_unit_dir() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "systemd" / "user"


def find_timer_unit_dir(home_dir: Path, unit_dirs: tuple[Path, ...]) -> Path | None:
    """The first directory with the daily timers of this home. Timers whose collect service names another home, or
    cannot be read, are not this home's."""
    for unit_dir in unit_dirs:
        if (unit_dir / DAILY_COLLECT_TIMER).is_file() and _home_named_by(unit_dir / DAILY_COLLECT_SERVICE) == home_dir:
            return unit_dir
    return None


def _home_named_by(service_path: Path) -> Path | None:
    """The `--home` of a unit's command line, or None."""
    try:
        unit_lines = service_path.read_text(encoding="utf-8").splitlines()
        for unit_line in unit_lines:
            if unit_line.startswith("ExecStart="):
                words = shlex.split(unit_line.removeprefix("ExecStart="))
                return Path(words[words.index("--home") + 1]).resolve()
    except (OSError, ValueError, IndexError):
        return None
    return None
