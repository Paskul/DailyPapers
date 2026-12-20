"""The README's command table must list exactly the commands the parser offers."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from paperwatch.interfaces.cli.main import build_argument_parser

README = Path(__file__).parent.parent / "README.md"
COMMAND_CELL = re.compile(r"^\| `([a-z-]+)[ `]")
# Old names the parser still accepts so that existing scripts keep working; the README mentions them in a sentence.
ALIASES = {"monitor"}


def _parser_commands() -> set[str]:
    parser = build_argument_parser()
    subparsers = next(action for action in parser._actions if isinstance(action, argparse._SubParsersAction))
    return set(subparsers.choices) - ALIASES


def _readme_commands() -> set[str]:
    text = README.read_text()
    table = text[text.index("\n## Commands\n") : text.index("\n## Configuration\n")]
    commands = set()
    for line in table.splitlines():
        if match := COMMAND_CELL.match(line):
            commands.add(match.group(1))
        # Rows that name two commands, such as `feedback PAPER VERDICT` / `feedback list`.
        commands.update(re.findall(r"/ `([a-z-]+)[ `]", line))
    return commands


def test_the_readme_command_table_lists_every_command_and_no_other() -> None:
    assert _readme_commands() == _parser_commands()


def test_the_aliases_are_still_accepted_and_mentioned() -> None:
    parser = build_argument_parser()
    subparsers = next(action for action in parser._actions if isinstance(action, argparse._SubParsersAction))
    for alias in ALIASES:
        assert alias in subparsers.choices
        assert f"`{alias}`" in README.read_text()
