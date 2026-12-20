"""The hosted model's api_key_file is read only when it is private to this account (a regular file it owns, no group
or world access), like the collector's credentials file; the refusal names the chmod, sends nothing, and `doctor`
reports the file before a call fails."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pytest
from fake_anthropic_server import FakeAnthropicServer
from test_anthropic_backend import DUMMY_API_KEY, build_backend, build_hosted_app, build_request

from paperwatch.core.errors import ConfigurationError
from paperwatch.interfaces.cli.commands.api_key_file_check import check_api_key_files
from paperwatch.interfaces.cli.commands.check_results import FAIL, PASS
from paperwatch.interfaces.cli.commands.doctor_command import run_doctor_command
from paperwatch.security.secret_file_check import require_private_secret_file


@pytest.fixture
def fake_server():
    with FakeAnthropicServer() as server:
        yield server


def write_key_file(directory: Path, mode: int) -> Path:
    key_file = directory / "anthropic.key"
    key_file.write_text(DUMMY_API_KEY + "\n", encoding="utf-8")
    key_file.chmod(mode)
    return key_file


@pytest.mark.parametrize("mode", [0o644, 0o640, 0o604, 0o660, 0o666])
def test_a_key_file_other_accounts_can_read_is_refused_with_the_chmod_and_nothing_is_sent(tmp_path, fake_server, mode):
    key_file = write_key_file(tmp_path, mode)
    with pytest.raises(ConfigurationError, match="accessible to other accounts") as refusal:
        build_backend(fake_server, key_file).complete(build_request())
    assert f"chmod 600 {key_file}" in (refusal.value.operator_hint or "")
    assert DUMMY_API_KEY not in str(refusal.value) and DUMMY_API_KEY not in (refusal.value.operator_hint or "")
    assert fake_server.received_message_requests == []


@pytest.mark.parametrize("mode", [0o600, 0o400])
def test_a_private_key_file_is_read(tmp_path, fake_server, mode):
    key_file = write_key_file(tmp_path, mode)
    build_backend(fake_server, key_file).complete(build_request())
    assert len(fake_server.received_message_requests) == 1


def test_a_key_path_that_is_not_a_regular_file_is_refused(tmp_path, fake_server):
    key_directory = tmp_path / "anthropic.key"
    key_directory.mkdir(mode=0o700)
    with pytest.raises(ConfigurationError, match="not a regular file"):
        build_backend(fake_server, key_directory).complete(build_request())
    assert fake_server.received_message_requests == []


def test_a_missing_key_file_is_refused_with_how_to_create_it(tmp_path, fake_server):
    with pytest.raises(ConfigurationError, match="does not exist") as refusal:
        build_backend(fake_server, tmp_path / "absent.key").complete(build_request())
    assert "chmod 600" in (refusal.value.operator_hint or "")


def test_a_key_file_owned_by_another_account_is_refused(tmp_path, monkeypatch):
    key_file = write_key_file(tmp_path, 0o600)
    monkeypatch.setattr(os, "geteuid", lambda: os.stat(key_file).st_uid + 1)
    with pytest.raises(ConfigurationError, match="belongs to another account"):
        require_private_secret_file(key_file, what="api_key_file", owner_account="the account that runs the worker")


def test_doctor_reports_the_key_file(tmp_path, fake_server, capsys):
    key_file = write_key_file(tmp_path, 0o644)
    app = build_hosted_app(tmp_path, fake_server, key_file)
    try:
        [open_result] = check_api_key_files(app)
        assert (open_result.component, open_result.verdict) == ("model:hosted", FAIL)
        assert "accessible to other accounts" in open_result.detail
        run_doctor_command(app, argparse.Namespace(live=False))
        output = capsys.readouterr().out
        assert "FAIL" in output and "API key file" in output and f"chmod 600 {key_file}" in output

        key_file.chmod(0o600)
        [private_result] = check_api_key_files(app)
        assert private_result.verdict == PASS
    finally:
        app.close()


def test_doctor_has_no_key_file_line_without_a_hosted_model(tmp_path):
    from conftest import build_in_process_app

    app = build_in_process_app(tmp_path / "home")
    try:
        assert check_api_key_files(app) == []
    finally:
        app.close()
