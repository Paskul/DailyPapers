"""The home directory of `paperwatch demo`: what it holds, how it is marked, and when it may be reused or removed.

A demo home is a normal paperwatch home whose settings select the offline stand-ins (the fake model backend and the
hashing embedder), name no provider credentials, and print a banner on everything the home writes. It carries a marker
file. A directory that exists, is not empty and carries no marker may be somebody's real home or project: it is refused,
never read, rewritten or deleted. An absent or empty directory is used, and a marked home is rebuilt from scratch on
each demo run. When the demo ends it removes only what it wrote, and the directory itself only if the run made it.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from paperwatch.config import CONFIG_FILE_NAME, AppConfig, load_app_config
from paperwatch.core.errors import DemoHomeRefused
from paperwatch.storage.database import initialize_database

DEMO_HOME_MARKER_FILE_NAME = "paperwatch-demo-home.txt"
DEMO_HOME_MARKER_TEXT = (
    "This directory was made by `paperwatch demo`. Everything in it is invented example data, and the next demo\n"
    "run that names this directory replaces it. Delete this file to protect the directory from the demo.\n"
)
DEMO_BANNER = "Demo data: invented papers, answered by an offline stand-in model. Nothing here is real research."
# What a demo run writes into its home, and so what removing a demo home deletes. Nothing else is touched.
DEMO_HOME_ENTRY_NAMES = ("state", "output", "local_sources", CONFIG_FILE_NAME, DEMO_HOME_MARKER_FILE_NAME)

DEMO_CONFIG_TEXT = f"""# Settings of a paperwatch demo home: the offline stand-ins for the model and the embedder, no providers.
[model]
backend = "fake"

[screening]
embedding_backend = "hashing"

# The report is cut off at the last minute of the day so that the reviews the demo has just written are in it
# (`paperwatch demo` publishes today's report early, with the cutoff at the current time).
[report]
timezone = "UTC"
publish_time = "23:59"
minimum_reading_priority = 50

[display]
banner = "{DEMO_BANNER}"
"""


def refuse_unless_demo_or_empty(home_dir: Path) -> None:
    """Raise DemoHomeRefused unless `home_dir` is absent, an empty directory, or a demo home (it carries the marker).

    Any other directory may hold somebody's files, and a demo run removes what it wrote when it ends, so such a
    directory is refused whole and never read, rewritten or deleted."""
    if not home_dir.exists() and not home_dir.is_symlink():
        return
    if not home_dir.is_dir():
        raise DemoHomeRefused(
            f"{home_dir} exists and is not a directory",
            operator_hint="name a directory that does not exist yet, or an empty one, with --home",
        )
    if (home_dir / DEMO_HOME_MARKER_FILE_NAME).is_file():
        return
    entry_names = sorted(entry.name for entry in home_dir.iterdir())
    if entry_names:
        shown = ", ".join(entry_names[:5]) + (", ..." if len(entry_names) > 5 else "")
        raise DemoHomeRefused(
            f"{home_dir} is not empty ({shown}) and is not the home of an earlier demo",
            operator_hint="run `paperwatch demo` without --home, or name a directory that does not exist yet or is "
            "empty; the demo deletes what it wrote when it ends, so it never uses a directory it did not create",
        )


def create_demo_home(home_dir: Path) -> AppConfig:
    """Make `home_dir` a fresh demo home with an empty database and return its settings. A marked home from an earlier
    demo run is emptied first; any other directory that is not empty is refused (refuse_unless_demo_or_empty)."""
    home_dir = home_dir.expanduser().resolve()
    refuse_unless_demo_or_empty(home_dir)
    remove_demo_home_contents(home_dir)
    home_dir.mkdir(parents=True, exist_ok=True)
    (home_dir / DEMO_HOME_MARKER_FILE_NAME).write_text(DEMO_HOME_MARKER_TEXT, encoding="utf-8")
    (home_dir / CONFIG_FILE_NAME).write_text(DEMO_CONFIG_TEXT, encoding="utf-8")
    app_config = load_app_config(home_dir)
    for directory_path in (
        app_config.state_dir,
        app_config.source_cache_dir,
        app_config.paper_notes_dir,
        app_config.daily_reports_dir,
        app_config.local_sources_dir,
    ):
        directory_path.mkdir(parents=True, exist_ok=True)
    initialize_database(app_config.database_path)
    return app_config


def remove_demo_home_contents(home_dir: Path, *, remove_directory: bool = True) -> None:
    """Delete what a demo run writes into `home_dir`, then (when `remove_directory`) the directory itself if nothing
    else is left in it. Does nothing to a directory without the marker."""
    if not (home_dir / DEMO_HOME_MARKER_FILE_NAME).is_file():
        return
    for entry_name in DEMO_HOME_ENTRY_NAMES:
        entry_path = home_dir / entry_name
        if entry_path.is_symlink() or entry_path.is_file():
            entry_path.unlink()
        elif entry_path.is_dir():
            shutil.rmtree(entry_path)
    if not remove_directory:
        return
    try:
        home_dir.rmdir()
    except OSError:
        pass  # something else lives there: leave the directory
