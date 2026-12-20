"""The dashboard's operator token file is never read through a link and never written outside the state directory,
like every other state file (tests/test_no_following_links.py)."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from paperwatch.config.sections.dashboard import operator_token_path
from paperwatch.core.errors import ConfigurationError
from paperwatch.interfaces.dashboard.operator_token_file import (
    create_operator_token,
    end_every_session,
    read_operator_credentials,
)


@pytest.fixture
def state_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "home" / "state"
    directory.mkdir(parents=True)
    return directory


def test_a_token_file_that_is_a_link_is_not_read(tmp_path, state_dir):
    elsewhere = tmp_path / "elsewhere" / "state"
    elsewhere.mkdir(parents=True)
    real_token_path = operator_token_path(elsewhere)
    create_operator_token(real_token_path)  # a valid token file another account controls
    token_path = operator_token_path(state_dir)
    token_path.parent.mkdir()
    os.symlink(real_token_path, token_path)
    with pytest.raises(ConfigurationError, match="operator token file"):
        read_operator_credentials(token_path)


def test_a_new_token_replaces_a_link_and_leaves_its_target_alone(tmp_path, state_dir):
    victim = tmp_path / "victim.json"
    victim.write_text("the victim's own content\n")
    victim.chmod(0o600)
    token_path = operator_token_path(state_dir)
    token_path.parent.mkdir()
    os.symlink(victim, token_path)
    create_operator_token(token_path)
    assert victim.read_text() == "the victim's own content\n"
    assert stat.S_IMODE(victim.stat().st_mode) == 0o600
    assert not token_path.is_symlink() and read_operator_credentials(token_path) is not None


def test_the_token_is_never_written_where_a_link_in_place_of_its_directory_points(tmp_path, state_dir):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    os.symlink(elsewhere, state_dir / "dashboard")
    token_path = operator_token_path(state_dir)
    with pytest.raises(ConfigurationError, match="would be written outside"):
        create_operator_token(token_path)
    assert list(elsewhere.iterdir()) == []


def test_a_token_file_in_its_own_directory_is_written_read_and_renewed_as_before(state_dir):
    token_path = operator_token_path(state_dir)
    token = create_operator_token(token_path)
    credentials = read_operator_credentials(token_path)
    assert token and credentials is not None
    assert stat.S_IMODE(token_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(token_path.parent.stat().st_mode) == 0o700
    assert end_every_session(token_path)
    renewed = read_operator_credentials(token_path)
    assert renewed is not None and renewed.session_key != credentials.session_key
    assert renewed.token_sha256 == credentials.token_sha256
