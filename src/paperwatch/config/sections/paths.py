"""[paths]: where the state and the output live, the fixed file names inside a home, and path resolution."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from paperwatch.core.errors import ConfigurationError

CONFIG_FILE_NAME = "config.toml"
TOPICS_FILE_NAME = "topics.toml"
DATABASE_FILE_NAME = "paperwatch.sqlite3"
INFERENCE_LOCK_FILE_NAME = "inference.lock"
REPORT_PUBLICATION_LOCK_FILE_NAME = "report-publication.lock"
PROCESS_RUN_DIR_NAME = "run"  # one lock file per live paperwatch process (paperwatch.storage.process_liveness)
LOGS_DIR_NAME = "logs"  # output of the commands `paperwatch run` starts
SCHEDULER_LOCK_FILE_NAME = "scheduler.lock"  # held by the one `paperwatch run` of a home


@dataclass(frozen=True)
class PathSettings:
    state_dir: str = "state"  # database + cache; keep outside any synced notes folder
    output_dir: str = "output"  # Markdown notes and daily reports; may point into a notes vault


def resolve_against_home(home_dir: Path, configured_path: str) -> Path:
    """`configured_path` itself if absolute (after ~ expansion), otherwise relative to the home directory."""
    candidate_path = Path(configured_path).expanduser()
    return candidate_path if candidate_path.is_absolute() else (home_dir / candidate_path)


def validate_path_settings(path_settings: PathSettings, home_dir: Path) -> None:
    """Both directories must be named, and they must be two places: the state directory holds the database and the
    run files, the output directory holds files the user reads, copies and may sync."""
    for setting_name in ("state_dir", "output_dir"):
        if not getattr(path_settings, setting_name).strip():
            raise ConfigurationError(f"paths.{setting_name} must name a directory, not be empty")
    state_path = Path(os.path.normpath(resolve_against_home(home_dir, path_settings.state_dir)))
    output_path = Path(os.path.normpath(resolve_against_home(home_dir, path_settings.output_dir)))
    if state_path == output_path or state_path in output_path.parents or output_path in state_path.parents:
        raise ConfigurationError(
            f"paths.state_dir ({state_path}) and paths.output_dir ({output_path}) must be separate directories, "
            "neither inside the other"
        )
