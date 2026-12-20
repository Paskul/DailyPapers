"""Command-line options that are defined next to their commands rather than in paperwatch.interfaces.cli.main.

The CLI builds its whole argument parser on every start, including for `paperwatch --help`, so this module imports
nothing heavy: the command modules themselves (and numpy, jsonschema, httpx behind them) are imported only when their
command runs (paperwatch.interfaces.cli.main.load_command_runner).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from paperwatch.config.dashboard_defaults import DEFAULT_HISTORY_HOURS, DEFAULT_LISTEN_ADDRESS, DEFAULT_PORT
from paperwatch.core.errors import ModelOutputInvalid
from paperwatch.interfaces.cli.commands.numeric_options import (
    hours_window,
    port_number,
    positive_number,
    positive_whole_number,
)

# `access-check --component`: the service account the check runs as.
COMPONENT_COLLECTOR = "collector"
COMPONENT_WORKER = "worker"

# `retry-failed` requeues failures of the model's answers unless told otherwise.
DEFAULT_RETRY_COMPONENT = ModelOutputInvalid.failed_component  # "model-output"


# `status SECTION ...`: the parts of the full status, in the order they are printed.
STATUS_SECTION_NAMES = (
    "topics",
    "papers",
    "jobs",
    "queue",
    "screening",
    "reading",
    "models",
    "collection",
    "providers",
    "report",
)


def add_status_arguments(status_parser: argparse.ArgumentParser) -> None:
    status_parser.add_argument(
        "sections",
        nargs="*",
        metavar="SECTION",
        choices=(*STATUS_SECTION_NAMES, "all"),
        help="print only these parts of the full status: " + ", ".join(STATUS_SECTION_NAMES) + ", or all",
    )
    status_parser.add_argument(
        "--all", dest="show_everything", action="store_true", help="print every line of every section"
    )


def add_retry_failed_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--component",
        dest="components",
        action="append",
        metavar="COMPONENT",
        help=f"requeue failed jobs whose last failure came from this component (repeatable; "
        f"default: {DEFAULT_RETRY_COMPONENT})",
    )
    parser.add_argument(
        "--job",
        dest="job_ids",
        action="append",
        metavar="JOB_ID",
        help="requeue this failed job, whatever its component (repeatable)",
    )
    parser.add_argument("--dry-run", action="store_true", help="list the jobs, change nothing")


DASHBOARD_ACTIONS = ("serve", "token", "sign-out-everywhere", "token-off")


def add_dashboard_arguments(dashboard_parser: argparse.ArgumentParser) -> None:
    """`paperwatch dashboard [ACTION]` (interfaces.cli.commands.dashboard_command)."""
    dashboard_parser.add_argument(
        "dashboard_action",
        nargs="?",
        choices=DASHBOARD_ACTIONS,
        default="serve",
        metavar="ACTION",
        help="serve (default): run the web page; token: print a new operator token for signing in to make changes "
        "(ends every session); sign-out-everywhere: end every signed-in session; token-off: turn token sign-in off",
    )
    dashboard_parser.add_argument("--port", type=port_number, default=DEFAULT_PORT, help=f"default {DEFAULT_PORT}")
    dashboard_parser.add_argument(
        "--listen-address",
        default=DEFAULT_LISTEN_ADDRESS,
        help="127.0.0.1 (default), ::1, or this machine's Tailscale address",
    )
    dashboard_parser.add_argument(
        "--allow-host",
        dest="extra_host_names",
        action="append",
        default=[],
        metavar="NAME",
        help="another host name the page may be opened under, e.g. the machine's Tailscale MagicDNS name (repeatable)",
    )
    dashboard_parser.add_argument(
        "--history-hours",
        type=hours_window,
        default=DEFAULT_HISTORY_HOURS,
        help=f"default history window (default {DEFAULT_HISTORY_HOURS:g}; the page can change it)",
    )
    dashboard_parser.add_argument(
        "--json", dest="print_json", action="store_true", help="print one snapshot as JSON and exit (no server)"
    )


def add_requests_arguments(requests_parser: argparse.ArgumentParser) -> None:
    """`paperwatch requests list|apply` (interfaces.cli.commands.requests_command)."""
    actions = requests_parser.add_subparsers(dest="requests_action", required=True, metavar="ACTION")
    list_parser = actions.add_parser("list", help="the latest requests made from the dashboard, with their outcome")
    list_parser.add_argument("--status", choices=("pending", "applied", "rejected", "failed"), default=None)
    list_parser.add_argument(
        "--limit", type=positive_whole_number, default=20, help="how many (default 20, at most 500)"
    )
    actions.add_parser("apply", help="apply the pending requests now (the scheduler and the worker also do this)")


def add_topic_arguments(topic_parser: argparse.ArgumentParser) -> None:
    """`paperwatch topic ...`: the lifecycle of research topics (paperwatch.interfaces.cli.commands.topic_command)."""
    actions = topic_parser.add_subparsers(dest="topic_action", required=True, metavar="ACTION")
    list_parser = actions.add_parser("list", help="topics with their status, revision and priority")
    list_parser.add_argument("--all", dest="include_archived", action="store_true", help="include archived topics")
    show_parser = actions.add_parser("show", help="one topic: question, phrases, inputs and its revisions")
    show_parser.add_argument("topic_key", metavar="KEY")
    add_parser = actions.add_parser("add", help="add an active topic")
    add_parser.add_argument("topic_key", metavar="KEY", help="short name: lower-case letters, digits, '-' and '_'")
    _add_topic_definition_arguments(add_parser)
    edit_parser = actions.add_parser("edit", help="change a topic (adds a revision; given lists replace the old ones)")
    edit_parser.add_argument("topic_key", metavar="KEY")
    _add_topic_definition_arguments(edit_parser, for_edit=True)
    for action_name, action_help in (
        ("pause", "stop searching, screening and reporting for a topic; its data stays"),
        ("resume", "make a paused topic active again"),
        ("archive", "keep a topic as history only; its key becomes free"),
    ):
        status_parser = actions.add_parser(action_name, help=action_help)
        status_parser.add_argument("topic_key", metavar="KEY")
        status_parser.add_argument("--note", default="", help="why (stored with the revision)")
    replace_parser = actions.add_parser(
        "replace", help="archive a topic and start a new one in its place, with none of the old topic's results"
    )
    replace_parser.add_argument("topic_key", metavar="KEY")
    replace_parser.add_argument("--new-key", help="the new topic's key (default: the same key)")
    _add_topic_definition_arguments(replace_parser)
    priority_parser = actions.add_parser("priority", help="relative share of reading slots and search budget")
    priority_parser.add_argument("topic_key", metavar="KEY")
    priority_parser.add_argument("priority", type=positive_number, metavar="N", help="greater than 0; the default is 1")
    expire_parser = actions.add_parser("expire", help="pause the topic automatically after a date")
    expire_parser.add_argument("topic_key", metavar="KEY")
    expire_parser.add_argument("expires_on", metavar="DATE", help="YYYY-MM-DD, or `none` to remove the date")
    phrase_parser = actions.add_parser("phrase", help="public search phrases: add, approve, reject, retire")
    phrase_parser.add_argument("phrase_action", choices=("add", "approve", "reject", "retire"))
    phrase_parser.add_argument("topic_key", metavar="KEY")
    phrase_parser.add_argument("phrase", metavar="PHRASE", help="the phrase as it may be sent to arXiv and OpenAlex")
    example_parser = actions.add_parser(
        "example", help="PRIVATE example papers of a topic (its seeds): add or remove an arXiv id or DOI"
    )
    example_parser.add_argument("example_action", choices=("add", "remove"))
    example_parser.add_argument("topic_key", metavar="KEY")
    example_parser.add_argument("identifier", metavar="ID", help="arxiv:2401.01234 or doi:10.1234/abc")
    apply_parser = actions.add_parser("apply", help="add and edit topics to match a topics file (all or nothing)")
    apply_parser.add_argument("topics_file", type=Path, metavar="FILE")
    apply_parser.add_argument("--prune", action="store_true", help="also archive active topics the file omits")
    export_parser = actions.add_parser("export", help="write the active and paused topics in the topics file format")
    export_parser.add_argument("output_file", type=Path, nargs="?", metavar="FILE", help="default: print them")


def _add_topic_definition_arguments(parser: argparse.ArgumentParser, *, for_edit: bool = False) -> None:
    list_note = " (repeatable; replaces the topic's list)" if for_edit else " (repeatable)"
    parser.add_argument(
        "--question",
        help="PRIVATE: the question papers are judged against; never sent to a paper provider (a model reads it, "
        "a hosted one only if a role is routed to it)",
    )
    if not for_edit:
        parser.add_argument(
            "--phrase", dest="phrases", action="append", default=[], help="public search phrase" + list_note
        )
    parser.add_argument(
        "--category", dest="arxiv_categories", action="append", help="arXiv category such as cs.RO" + list_note
    )
    parser.add_argument(
        "--zotero-collection", dest="zotero_collections", action="append", help="Zotero collection key" + list_note
    )
    parser.add_argument("--csl-json-file", dest="csl_json_files", action="append", help="CSL JSON export" + list_note)
    if for_edit:
        parser.add_argument(
            "--clear",
            dest="cleared_fields",
            action="append",
            default=[],
            choices=("categories", "zotero-collections", "csl-json-files"),
            help="empty one list (repeatable)",
        )
    else:
        parser.add_argument(
            "--example",
            dest="examples",
            action="append",
            default=[],
            metavar="ID",
            help="PRIVATE example paper, arxiv:<id> or doi:<doi>; a seed once its text is known (repeatable)",
        )
        parser.add_argument("--priority", type=positive_number, default=1.0, help="relative share (default 1)")
        parser.add_argument("--expires", dest="expires_on", help="YYYY-MM-DD: pause the topic after this date")
    parser.add_argument("--note", default="", help="why (stored with the revision)")


def add_run_arguments(run_parser: argparse.ArgumentParser) -> None:
    run_parser.add_argument(
        "--once",
        action="store_true",
        help="collect once, read every job that is due, publish today's report, then exit (a first try, or cron)",
    )
    run_parser.add_argument("--dashboard", action="store_true", help="also keep the dashboard running")
    run_parser.add_argument("--port", type=port_number, default=None, help="the dashboard's port (with --dashboard)")
    run_parser.add_argument(
        "--listen-address", default=None, help="the dashboard's address (with --dashboard): loopback or Tailscale"
    )
    run_parser.add_argument(
        "--allow-host",
        dest="extra_host_names",
        action="append",
        default=[],
        metavar="NAME",
        help="another host name the dashboard may be opened under (with --dashboard; repeatable)",
    )


def add_embedder_arguments(parser: argparse.ArgumentParser) -> None:
    embedder_actions = parser.add_subparsers(dest="embedder_action", required=True, metavar="ACTION")
    for action_name, action_help in (
        ("install", "download the pinned screening model and verify its sha256 hashes (safe to rerun)"),
        ("status", "show which model files are present and verified (no network)"),
    ):
        action_parser = embedder_actions.add_parser(action_name, help=action_help)
        action_parser.add_argument(
            "--model",
            dest="model_name",
            metavar="NAME",
            help="a pinned model of the registry (default: screening.embedding_model)",
        )


def add_demo_arguments(demo_parser: argparse.ArgumentParser) -> None:
    demo_parser.add_argument(
        "--home",
        dest="demo_home",
        type=Path,
        metavar="DIR",
        help="where to make the demo home (default: a new temporary directory). A directory that does not exist, "
        "is empty or is the home of an earlier demo (--keep); any other directory is refused, because the demo "
        "deletes what it wrote when it ends",
    )
    demo_parser.add_argument(
        "--port",
        type=port_number,
        help=f"port of the page (default {DEFAULT_PORT}, or a free one when that is taken; 0 picks a free one)",
    )
    demo_parser.add_argument(
        "--keep", action="store_true", help="leave the demo home in place when the demo ends, to look at its files"
    )
    demo_parser.add_argument(
        "--no-dashboard",
        action="store_true",
        help="stop after the report and the summary instead of serving the page until Ctrl+C",
    )
