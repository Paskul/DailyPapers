"""`paperwatch backup` copies nothing through a link: another account may be able to create entries in the output
directory or the source cache, and a link there must not carry the file it points at into the backup. The backup's
summary says how many links were left out, and the restore check reports links found in a restored home."""

from __future__ import annotations

import os
import shutil

from conftest import build_in_process_app

from paperwatch.app.backup import check_restored_home, create_backup
from paperwatch.core.clock import utc_now
from paperwatch.storage.source_cache import SOURCE_FILES_SUBDIRECTORY

SECRET_TEXT = "PRIVATE-KEY-OF-ANOTHER-ACCOUNT"


def test_links_in_the_output_seeds_and_cache_are_left_out_and_counted(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    outside = tmp_path / "outside"
    (outside / "folder").mkdir(parents=True)
    (outside / "secret.txt").write_text(SECRET_TEXT)
    (outside / "folder" / "inner.md").write_text(SECRET_TEXT)
    output_dir = app.config.output_dir
    (output_dir / "daily").mkdir(parents=True, exist_ok=True)
    (output_dir / "daily" / "kept.md").write_text("an own note")
    os.symlink(outside / "secret.txt", output_dir / "daily" / "linked.md")
    os.symlink(outside / "folder", output_dir / "linked-folder")
    seeds_dir = app.config.home_dir / "seeds"
    seeds_dir.mkdir(exist_ok=True)
    os.symlink(outside / "secret.txt", seeds_dir / "library.json")
    edition_dir = app.config.source_cache_dir / SOURCE_FILES_SUBDIRECTORY / "e_0123456789abcdef"
    edition_dir.mkdir(parents=True)
    os.symlink(outside / "secret.txt", edition_dir / "paper.txt")

    backup = create_backup(app.config, tmp_path / "backups", moment=utc_now())
    app.close()

    copied_bytes = [path.read_bytes() for path in backup.backup_dir.rglob("*") if path.is_file()]
    assert all(SECRET_TEXT.encode() not in content for content in copied_bytes)
    assert not [path for path in backup.backup_dir.rglob("*") if path.is_symlink()]
    assert (backup.backup_dir / "output" / "daily" / "kept.md").read_text() == "an own note"
    assert backup.manifest["links_left_out"] == 4
    assert "4 links or special files left out, not followed" in backup.describe()
    assert check_restored_home(_copy_of(backup.backup_dir, tmp_path / "fresh")).passed


def test_the_restore_check_reports_links_in_a_restored_home(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    backup = create_backup(app.config, tmp_path / "backups", moment=utc_now())
    app.close()
    restored_home = _copy_of(backup.backup_dir, tmp_path / "fresh")
    (tmp_path / "secret.md").write_text(SECRET_TEXT)
    os.symlink(tmp_path / "secret.md", restored_home / "output" / "planted.md")
    check = check_restored_home(restored_home)
    assert not check.passed
    assert any("1 link or special file" in problem for problem in check.problems)


def _copy_of(backup_dir, destination):
    shutil.copytree(backup_dir, destination, symlinks=True)
    return destination
