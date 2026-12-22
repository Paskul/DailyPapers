"""Copies of the database: a copy is of the right file whatever the home is called, and an empty one is never reported
as a backup."""

from __future__ import annotations

import json
import shutil
import sqlite3

import pytest
from conftest import build_in_process_app, open_test_database

from paperwatch.app.backup import MANIFEST_FILE_NAME, check_restored_home, create_backup
from paperwatch.core.clock import utc_now
from paperwatch.core.errors import DatabaseError
from paperwatch.storage.database_snapshot import copy_database_snapshot
from paperwatch.storage.schema import SCHEMA_VERSION


@pytest.mark.parametrize("home_name", ["home #1", "home?", "home%20"])
def test_a_backup_holds_the_database_of_a_home_with_any_name(tmp_path, home_name):
    app = build_in_process_app(tmp_path / home_name)
    backup = create_backup(app.config, tmp_path / "backups", moment=utc_now())
    topics = app.connection.execute("SELECT COUNT(*) FROM topics").fetchone()[0]
    app.close()

    assert backup.manifest["schema_version"] == SCHEMA_VERSION
    copy = sqlite3.connect(backup.backup_dir / "state" / "paperwatch.sqlite3")
    assert copy.execute("SELECT COUNT(*) FROM topics").fetchone()[0] == topics > 0
    copy.close()
    assert {path.name for path in tmp_path.iterdir()} == {home_name, "backups"}  # no file at a shortened path


def test_a_copy_without_the_paperwatch_schema_is_a_failure(tmp_path):
    (tmp_path / "empty.sqlite3").touch()
    with pytest.raises(DatabaseError, match="no paperwatch schema"):
        copy_database_snapshot(tmp_path / "empty.sqlite3", tmp_path / "copy.sqlite3")


def test_a_copy_that_cannot_be_written_is_a_failure_that_names_both_files(tmp_path):
    open_test_database(tmp_path / "paperwatch.sqlite3").close()
    (tmp_path / "copy.sqlite3").mkdir()  # SQLite cannot open it
    with pytest.raises(DatabaseError, match=r"cannot write .*copy.sqlite3, a copy of database .*paperwatch.sqlite3: "):
        copy_database_snapshot(tmp_path / "paperwatch.sqlite3", tmp_path / "copy.sqlite3")


def test_the_restore_check_refuses_an_empty_database_that_agrees_with_its_manifest(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    backup = create_backup(app.config, tmp_path / "backups", moment=utc_now())
    app.close()
    restored_home = shutil.copytree(backup.backup_dir, tmp_path / "fresh")
    database_path = restored_home / "state" / "paperwatch.sqlite3"
    database_path.unlink()
    sqlite3.connect(database_path).close()
    manifest_path = restored_home / MANIFEST_FILE_NAME
    manifest = json.loads(manifest_path.read_text())
    manifest_path.write_text(json.dumps({**manifest, "schema_version": 0, "row_counts": {}}))

    check = check_restored_home(restored_home)
    assert any("holds no paperwatch database" in problem for problem in check.problems)
