"""A mistyped number ends in a usage message, never in a traceback; a port that cannot be served ends in a hint."""

from __future__ import annotations

import socket

import pytest

from paperwatch.config.dashboard_defaults import DEFAULT_LISTEN_ADDRESS
from paperwatch.interfaces.cli.main import build_argument_parser
from paperwatch.interfaces.dashboard.dashboard_server import DashboardPortUnavailable, create_dashboard_server


@pytest.mark.parametrize(
    "command_line",
    [
        ["dashboard", "--port", "70000"],
        ["dashboard", "--port", "-1"],
        ["dashboard", "--history-hours", "0"],
        ["dashboard", "--history-hours", "nan"],
        ["demo", "--port", "70000"],
        ["run", "--port", "99999"],
        ["capacity", "--hours", "0"],
        ["capacity", "--hours", "-5"],
        ["capacity", "--hours", "nan"],
        ["capacity", "--hours", "inf"],
        ["capacity", "--hours", "1e12"],
        ["work", "--concurrency", "0"],
        ["requests", "list", "--limit", "0"],
        ["feedback", "list", "--limit", "-1"],
        ["label-sample", "out.csv", "--size", "0"],
        ["topic", "priority", "key", "0"],
        ["topic", "priority", "key", "nan"],
        ["topic", "add", "key", "--priority", "-2"],
    ],
    ids=" ".join,
)
def test_a_number_out_of_range_is_refused_by_the_parser_with_a_usage_message(command_line, capsys):
    with pytest.raises(SystemExit) as parser_exit:
        build_argument_parser().parse_args(command_line)
    assert parser_exit.value.code == 2
    assert "error: argument" in capsys.readouterr().err


def test_ordinary_numbers_are_accepted():
    arguments = build_argument_parser().parse_args(["capacity", "--hours", "36.5"])
    assert arguments.window_hours == 36.5
    assert build_argument_parser().parse_args(["demo", "--port", "0"]).port == 0


def test_a_port_that_is_taken_is_a_configuration_error_with_a_hint_not_an_oserror(initialized_home):
    from paperwatch.config import load_app_config

    app_config = load_app_config(initialized_home.home_dir)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy_listener:
        busy_listener.bind((DEFAULT_LISTEN_ADDRESS, 0))
        busy_listener.listen()
        with pytest.raises(DashboardPortUnavailable) as failure:
            create_dashboard_server(
                app_config, listen_address=DEFAULT_LISTEN_ADDRESS, port=busy_listener.getsockname()[1]
            )
    assert failure.value.address_in_use and "--port" in (failure.value.operator_hint or "")


def test_a_port_outside_the_valid_range_is_a_configuration_error_not_an_overflow(initialized_home):
    from paperwatch.config import load_app_config

    with pytest.raises(DashboardPortUnavailable) as failure:
        create_dashboard_server(load_app_config(initialized_home.home_dir), port=70000)
    assert not failure.value.address_in_use


def test_applying_a_topics_file_that_does_not_exist_suggests_how_to_get_one_not_to_initialise_its_directory(
    initialized_home, tmp_path
):
    missing_file = tmp_path / "elsewhere" / "missing.toml"
    result = initialized_home.run_cli("topic", "apply", str(missing_file))
    assert result.exit_code != 0 and "does not exist" in result.stderr
    assert "topic export" in result.stderr and "init` first" not in result.stderr


def _every_help_text(parser):
    import argparse

    yield parser.format_help()
    for action in parser._actions:  # argparse offers no public way to list the subcommands
        if isinstance(action, argparse._SubParsersAction):
            for subparser in {id(p): p for p in action.choices.values()}.values():
                yield from _every_help_text(subparser)


def test_no_help_text_calls_the_dashboard_the_monitor_except_to_name_the_old_command():
    help_texts = list(_every_help_text(build_argument_parser()))
    allowed_phrases = (
        "paper monitor",
        "alias: monitor",
        "dashboard (monitor)",
    )  # the tool's tagline and the old command name
    offending_lines = []
    for help_text in help_texts:
        for line in help_text.splitlines():
            remaining = line.lower()
            for phrase in allowed_phrases:
                remaining = remaining.replace(phrase, "")
            if "monitor" in remaining:
                offending_lines.append(line.strip())
    assert offending_lines == [], offending_lines
