"""Back up a paperwatch home, and check that a backup restores.

"Back up SQLite with its online backup API and retain the config and output. Restore to a fresh directory once."

A backup is itself a complete paperwatch home, so restoring is copying it to a fresh directory and pointing --home at
it:
    <destination>/paperwatch-backup-<UTC time>/
        config.toml, topics.toml, seeds/   the settings (copied as they are)
        state/paperwatch.sqlite3           SQLite's online backup API: a consistent snapshot even while the worker
                                           and collector are writing (no need to stop them)
        state/cache/sources/<edition>/*.txt  the extracted text every full-text review cited; the raw downloads are
                                           replaceable and are left out
        output/                            notes, comparison notes, and daily reports
        BACKUP_MANIFEST.json               when, from where, schema version, row counts, integrity result
NOT included: credentials/ (provider keys are the collector's secret; keep them out of backups) and models/ (pinned
and reinstallable with deploy/install_embedding_model.sh).

The backup is written to a hidden partial directory and renamed when complete, so a crash never leaves something
that looks like a finished backup. It is private to whoever ran it (mode 0700): it holds your private topic
questions.

Links are never followed: another account may be able to create entries in the output directory (or the source
cache), and a link there must not copy a file it points at into the backup. Output, seeds and extracted texts are
copied by walking each directory through its descriptor (os.fwalk, so no directory on the way can be swapped for a
link) and opening each file with O_NOFOLLOW; a link, or anything that is not a regular file or a directory, is left
out and counted, and the backup's summary says how many. The restore check counts the same way: it reports links in
a restored home (a backup never holds one) and counts only regular files.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from paperwatch.config import CONFIG_FILE_NAME, TOPICS_FILE_NAME, AppConfig, load_app_config
from paperwatch.core.plurals import count_noun
from paperwatch.core.regular_files import LINK_REFUSED_ERRNOS
from paperwatch.storage.database_snapshot import copy_database_snapshot, describe_database, open_database_read_only
from paperwatch.storage.reports import load_published_report_dates
from paperwatch.storage.source_cache import EXTRACTED_TEXT_SUFFIX, SOURCE_FILES_SUBDIRECTORY

BACKUP_DIRECTORY_PREFIX = "paperwatch-backup-"
MANIFEST_FILE_NAME = "BACKUP_MANIFEST.json"
SEEDS_DIRECTORY_NAME = "seeds"


class BackupError(RuntimeError):
    pass


@dataclass(frozen=True)
class BackupResult:
    backup_dir: Path
    manifest: dict[str, Any]

    def describe(self) -> str:
        counts = self.manifest["row_counts"]
        return (
            f"backup written to {self.backup_dir}: schema v{self.manifest['schema_version']}, "
            f"{counts.get('papers', 0)} papers, {counts.get('reviews', 0)} reviews, "
            f"{counts.get('reports', 0)} reports, {count_noun(self.manifest['extracted_text_files'], 'extracted text file')}, "
            f"{count_noun(self.manifest['output_files'], 'output file')}; integrity {self.manifest['integrity_check']}"
            + (
                f"; {count_noun(left_out, 'link or special file', 'links or special files')} left out, not followed"
                if (left_out := self.manifest.get("links_left_out", 0))
                else ""
            )
        )


def create_backup(app_config: AppConfig, destination_dir: Path, *, moment: datetime) -> BackupResult:
    destination_dir = destination_dir.expanduser().resolve()
    home_dir = app_config.home_dir.resolve()
    if destination_dir == home_dir or home_dir in destination_dir.parents:
        raise BackupError(f"the backup destination {destination_dir} must be outside the paperwatch home")
    backup_name = f"{BACKUP_DIRECTORY_PREFIX}{moment:%Y%m%dT%H%M%SZ}"
    final_dir = destination_dir / backup_name
    if final_dir.exists():
        raise BackupError(f"{final_dir} already exists")
    partial_dir = destination_dir / f".partial-{backup_name}"
    destination_dir.mkdir(parents=True, exist_ok=True)
    if partial_dir.exists():
        shutil.rmtree(partial_dir)
    partial_dir.mkdir(mode=0o700)
    try:
        seeds_copy = _copy_settings(app_config, partial_dir)
        backup_database_path = partial_dir / "state" / app_config.database_path.name
        backup_database_path.parent.mkdir(mode=0o700)
        _snapshot_database(app_config.database_path, backup_database_path)
        texts_copy = _copy_extracted_texts(
            app_config.source_cache_dir, partial_dir / "state" / app_config.source_cache_dir.name
        )
        output_copy = _copy_output(app_config.output_dir, partial_dir / "output")
        manifest = {
            "created_at": f"{moment:%Y-%m-%dT%H:%M:%SZ}",
            "source_home": str(home_dir),
            "source_paths": {"state_dir": str(app_config.state_dir), "output_dir": str(app_config.output_dir)},
            "extracted_text_files": texts_copy.files,
            "output_files": output_copy.files,
            "links_left_out": seeds_copy.left_out + texts_copy.left_out + output_copy.left_out,
            **describe_database(backup_database_path).as_manifest_fields(),
        }
        if manifest["integrity_check"] != "ok":
            raise BackupError(f"the database snapshot failed its integrity check: {manifest['integrity_check']}")
        (partial_dir / MANIFEST_FILE_NAME).write_text(json.dumps(manifest, indent=1) + "\n")
        os.chmod(partial_dir / MANIFEST_FILE_NAME, 0o600)
        partial_dir.rename(final_dir)
    except BaseException:
        shutil.rmtree(partial_dir, ignore_errors=True)
        raise
    return BackupResult(final_dir, manifest)


@dataclass(frozen=True)
class RestoreCheck:
    problems: list[str]
    restored_home: Path

    @property
    def passed(self) -> bool:
        return not self.problems


def check_restored_home(restored_home: Path) -> RestoreCheck:
    """Load a copied backup as a paperwatch home and compare it with its manifest (read-only)."""
    problems: list[str] = []
    manifest_path = restored_home / MANIFEST_FILE_NAME
    if manifest_path.is_symlink() or not manifest_path.is_file():
        return RestoreCheck([f"{manifest_path} is missing: not a paperwatch backup"], restored_home)
    manifest = json.loads(manifest_path.read_text())
    try:
        app_config = load_app_config(restored_home)
    except Exception as load_error:  # noqa: BLE001  # any config problem means the restore is not usable as is
        return RestoreCheck([f"the restored config does not load: {load_error}"], restored_home)
    for path_name, restored_path in (("state_dir", app_config.state_dir), ("output_dir", app_config.output_dir)):
        if restored_home.resolve() not in restored_path.resolve().parents:
            problems.append(
                f"{path_name} points outside the restored home ({restored_path}); edit [paths] in "
                f"{restored_home / CONFIG_FILE_NAME} before using it"
            )
    restored_description = describe_database(app_config.database_path).as_manifest_fields()
    if restored_description["schema_version"] < 1:  # an earlier version could write such a backup and call it good
        problems.append(f"{app_config.database_path} holds no paperwatch database; use another backup")
        return RestoreCheck(problems, restored_home)
    for compared_key in ("schema_version", "row_counts", "integrity_check"):
        if restored_description[compared_key] != manifest[compared_key]:
            problems.append(
                f"{compared_key} differs: backup {manifest[compared_key]!r}, restored "
                f"{restored_description[compared_key]!r}"
            )
    restored_output = _count_tree(app_config.output_dir)
    if restored_output.files != manifest["output_files"]:
        problems.append(f"output files: backup {manifest['output_files']}, restored {restored_output.files}")
    restored_links = restored_output.left_out + _count_tree(restored_home / "state").left_out
    if restored_links:
        problems.append(
            f"the restored home holds {count_noun(restored_links, 'link or special file', 'links or special files')} (a backup holds none): "
            "copy the backup again without following or keeping links"
        )
    connection = open_database_read_only(app_config.database_path)
    try:
        for report_date in load_published_report_dates(connection):
            if not _is_regular_file(app_config.daily_reports_dir / f"{report_date}.md"):
                problems.append(f"the published report for {report_date} is missing")
    finally:
        connection.close()
    return RestoreCheck(problems, restored_home)


# --------------------------------------------------------------------------------------------------------------------
# Steps
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TreeCopy:
    files: int  # regular files copied (or counted)
    left_out: int  # links and other entries that are neither a regular file nor a directory


def _copy_settings(app_config: AppConfig, backup_dir: Path) -> TreeCopy:
    for settings_name in (CONFIG_FILE_NAME, TOPICS_FILE_NAME):
        shutil.copy2(app_config.home_dir / settings_name, backup_dir / settings_name)
    seeds_dir = app_config.home_dir / SEEDS_DIRECTORY_NAME
    if seeds_dir.is_dir() and not seeds_dir.is_symlink():
        return _copy_tree_without_links(seeds_dir, backup_dir / SEEDS_DIRECTORY_NAME)
    return TreeCopy(0, int(seeds_dir.is_symlink()))


def _snapshot_database(source_path: Path, backup_path: Path) -> None:
    """SQLite online backup API: a consistent copy while other processes keep writing."""
    copy_database_snapshot(source_path, backup_path)  # one self-contained file, no -wal next to it
    os.chmod(backup_path, 0o600)


def _copy_extracted_texts(source_cache_dir: Path, backup_cache_dir: Path) -> TreeCopy:
    """The extracted texts (sources/<edition>/*.txt); the raw downloads beside them are left out on purpose."""
    sources_dir = source_cache_dir / SOURCE_FILES_SUBDIRECTORY
    if not sources_dir.is_dir() or sources_dir.is_symlink():
        return TreeCopy(0, int(sources_dir.is_symlink()))
    return _copy_tree_without_links(
        sources_dir,
        backup_cache_dir / SOURCE_FILES_SUBDIRECTORY,
        wanted=lambda relative_parts: len(relative_parts) == 2 and relative_parts[1].endswith(EXTRACTED_TEXT_SUFFIX),
    )


def _copy_output(output_dir: Path, backup_output_dir: Path) -> TreeCopy:
    if output_dir.is_dir():
        return _copy_tree_without_links(output_dir, backup_output_dir)
    backup_output_dir.mkdir()
    return TreeCopy(0, 0)


def _copy_tree_without_links(
    source_dir: Path, destination_dir: Path, *, wanted: Callable[[tuple[str, ...]], bool] | None = None
) -> TreeCopy:
    """Copy the regular files and directories under `source_dir` (modes and modification times kept), never
    following a link (module docstring). `wanted(relative path parts)` picks the files to copy (default: all); a
    directory is created only when it receives a file, unless every file is wanted."""
    copied_count = 0
    left_out_count = 0
    if wanted is None:
        destination_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    for directory_path, directory_names, file_names, directory_descriptor in os.fwalk(
        source_dir, follow_symlinks=False
    ):
        relative_dir = Path(directory_path).relative_to(source_dir)
        target_dir = destination_dir / relative_dir
        for directory_name in list(directory_names):
            if stat.S_ISLNK(os.stat(directory_name, dir_fd=directory_descriptor, follow_symlinks=False).st_mode):
                directory_names.remove(directory_name)  # os.fwalk does not enter it; count it as left out
                left_out_count += 1
            elif wanted is None:
                (target_dir / directory_name).mkdir(mode=0o700, exist_ok=True)
        if wanted is None:
            os.chmod(target_dir, stat.S_IMODE(os.fstat(directory_descriptor).st_mode) | 0o700)
        for file_name in sorted(file_names):
            if wanted is not None and not wanted((*relative_dir.parts, file_name)):
                continue
            if _copy_file_without_links(directory_descriptor, file_name, target_dir / file_name):
                copied_count += 1
            else:
                left_out_count += 1
    return TreeCopy(copied_count, left_out_count)


def _copy_file_without_links(directory_descriptor: int, file_name: str, destination_path: Path) -> bool:
    """Copy one entry of an open directory if it is a regular file (opened with O_NOFOLLOW); False if it is not."""
    try:
        source_descriptor = os.open(
            file_name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=directory_descriptor
        )
    except OSError as open_error:
        if open_error.errno in LINK_REFUSED_ERRNOS:
            return False
        raise
    with os.fdopen(source_descriptor, "rb") as source_file:
        source_status = os.fstat(source_file.fileno())
        if not stat.S_ISREG(source_status.st_mode):
            return False
        destination_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        destination_descriptor = os.open(
            destination_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600
        )
        with os.fdopen(destination_descriptor, "wb") as destination_file:
            shutil.copyfileobj(source_file, destination_file)
            os.fchmod(destination_file.fileno(), stat.S_IMODE(source_status.st_mode))
        os.utime(destination_path, ns=(source_status.st_atime_ns, source_status.st_mtime_ns), follow_symlinks=False)
    return True


def _count_tree(directory: Path) -> TreeCopy:
    """Regular files under `directory`, and the links and special entries there, never following a link."""
    if not directory.is_dir() or directory.is_symlink():
        return TreeCopy(0, int(directory.is_symlink()))
    file_count = 0
    left_out_count = 0
    for _directory_path, directory_names, file_names, directory_descriptor in os.fwalk(
        directory, follow_symlinks=False
    ):
        for name in [*directory_names, *file_names]:
            mode = os.stat(name, dir_fd=directory_descriptor, follow_symlinks=False).st_mode
            if stat.S_ISREG(mode):
                file_count += 1
            elif not stat.S_ISDIR(mode):
                left_out_count += 1
    return TreeCopy(file_count, left_out_count)


def _is_regular_file(file_path: Path) -> bool:
    try:
        return stat.S_ISREG(os.lstat(file_path).st_mode)
    except OSError:
        return False
