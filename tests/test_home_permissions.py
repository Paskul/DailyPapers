"""A new home is private: other accounts cannot read the research questions it holds, and `doctor` says when they
can, with the command that fixes it."""

from __future__ import annotations

import os
import sqlite3
import stat
from pathlib import Path

import pytest
from conftest import build_in_process_app

from paperwatch.interfaces.cli.commands.check_results import PASS, WARN
from paperwatch.interfaces.cli.commands.home_privacy_check import check_home_privacy
from paperwatch.interfaces.cli.commands.init_command import run_init_command

pytestmark = pytest.mark.skipif(os.name != "posix", reason="file modes are POSIX")


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


@pytest.fixture
def permissive_umask():
    previous_umask = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(previous_umask)


def test_init_creates_home_configuration_topics_and_database_without_group_or_world_access(tmp_path, permissive_umask):
    home_dir = tmp_path / "home"
    run_init_command(home_dir, None)
    assert _mode(home_dir) == 0o700
    assert _mode(home_dir / "config.toml") == 0o600
    assert _mode(home_dir / "topics.toml") == 0o600
    assert _mode(home_dir / "state") == 0o700
    database_path = home_dir / "state" / "paperwatch.sqlite3"
    assert _mode(database_path) == 0o600
    connection = sqlite3.connect(database_path)
    connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("CREATE TABLE probe (x)")
    for companion_suffix in ("-wal", "-shm"):
        companion_path = database_path.with_name(database_path.name + companion_suffix)
        assert _mode(companion_path) & 0o077 == 0, companion_suffix
    connection.close()


def test_init_keeps_an_existing_stricter_setting_of_the_user(tmp_path, permissive_umask):
    home_dir = tmp_path / "home"
    home_dir.mkdir(mode=0o700)
    (home_dir / "topics.toml").write_text("")
    os.chmod(home_dir / "topics.toml", 0o400)
    run_init_command(home_dir, None)
    assert _mode(home_dir / "topics.toml") == 0o400
    assert _mode(home_dir) == 0o700


def test_doctor_reports_a_home_other_accounts_can_read_with_the_command_that_fixes_it(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    try:
        assert check_home_privacy(app)[0].verdict == PASS
        os.chmod(app.config.home_dir, 0o755)  # noqa: S103  # the exposure the check must report
        os.chmod(app.config.home_dir / "topics.toml", 0o644)
        [result] = check_home_privacy(app)
        assert result.verdict == WARN
        assert "topics.toml" in result.detail and result.hint is not None
        assert result.hint.startswith("chmod go-rwx ") and str(app.config.home_dir) in result.hint
    finally:
        app.close()


def test_doctor_accepts_group_access_of_the_hardened_deployment_shared_state_group(tmp_path):
    import grp

    own_group_name = grp.getgrgid(os.getgid()).gr_name
    app = build_in_process_app(
        tmp_path / "home",
        config_replacements={
            'shared_state_group = "paperwatch-state"': f'shared_state_group = "{own_group_name}"',
        },
    )
    try:
        os.chmod(app.config.home_dir, 0o750)  # noqa: S103  # the hardened deployment's shared mode
        os.chmod(app.config.home_dir / "config.toml", 0o640)
        assert check_home_privacy(app)[0].verdict == PASS
    finally:
        app.close()
