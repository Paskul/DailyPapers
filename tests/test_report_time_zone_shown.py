"""`status` (summary and `--all`) and `doctor` name the report time zone in use, once."""

from __future__ import annotations

import argparse

import pytest
from conftest import build_in_process_app

from paperwatch.interfaces.cli.commands.doctor_command import run_doctor_command
from paperwatch.interfaces.cli.commands.status_command import run_status_command


@pytest.fixture
def app(tmp_path):
    application = build_in_process_app(tmp_path / "home")
    yield application
    application.close()


@pytest.mark.parametrize("show_everything", [False, True])
def test_status_names_the_report_time_zone_once(app, capsys, show_everything):
    run_status_command(app, argparse.Namespace(show_everything=show_everything))
    output = capsys.readouterr().out
    assert output.count(f"Report time zone: {app.config.report.timezone}") == 1


def test_doctor_names_the_report_time_zone_once(app, capsys):
    run_doctor_command(app, argparse.Namespace(live=False))
    output = capsys.readouterr().out
    assert output.count(f"report time zone {app.config.report.timezone}") == 1
