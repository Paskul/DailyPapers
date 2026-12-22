"""Command-line entry point: paperwatch [--home DIR] {init, doctor, collect, work, reread, retry-failed, report,
status, topic, feedback, explain, requests, access-check, capacity, backup, label-sample, screening-calibration, evaluate,
dashboard (alias: monitor), run, demo}.

Every failure is printed as `paperwatch: FAILED [<component>] <message>` with a component-specific exit code
(see paperwatch.core.errors), so the operator and systemd logs show which part broke.

Each command's module is imported only when that command runs (load_command_runner), so `paperwatch --help` and
the light commands do not load numpy, jsonschema, and httpx. The module is imported before the egress policy is
armed, as when every command was imported at start-up.

Before a command runs, its process arms one egress policy (paperwatch.security.egress_guard): only `collect` may
reach paper providers and only `embedder` may reach a model's source; every other command may reach only the local
model server; `init`, `retry-failed`, `capacity`, `backup`, `label-sample`, `screening-calibration`, `evaluate ranking`,
`topic`, `feedback`, `explain`, and `requests` may reach nothing; `dashboard`
connects nowhere (it only serves its page) and may start only `systemctl` for read-only state queries; `demo` connects
nowhere either (it only serves its own page, on this machine) and starts only `systemctl`; `run` connects
nowhere and may start only this Python, which runs each scheduled command in its own process under its own policy.
"""

from __future__ import annotations

import argparse
import importlib
import logging
import os
import sqlite3
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from paperwatch import __version__
from paperwatch.app.model_endpoint_policy import paper_provider_hosts
from paperwatch.config import AppConfig, load_app_config
from paperwatch.core.errors import PaperwatchError
from paperwatch.interfaces.cli.commands.command_arguments import (
    COMPONENT_COLLECTOR,
    COMPONENT_WORKER,
    add_dashboard_arguments,
    add_demo_arguments,
    add_embedder_arguments,
    add_requests_arguments,
    add_retry_failed_arguments,
    add_run_arguments,
    add_status_arguments,
    add_topic_arguments,
)
from paperwatch.interfaces.cli.commands.evaluate_arguments import EVALUATE_TARGET_READING, add_evaluate_arguments
from paperwatch.interfaces.cli.commands.numeric_options import hours_window, positive_whole_number, whole_number
from paperwatch.interfaces.cli.commands.ranking_arguments import add_explain_arguments, add_feedback_arguments
from paperwatch.models.embedding_model_registry import PINNED_EMBEDDING_MODELS
from paperwatch.providers.provider_rules import load_provider_access_rules
from paperwatch.security.egress_guard import (
    EgressPolicy,
    arm_egress_policy,
    build_collector_policy,
    build_dashboard_policy,
    build_demo_policy,
    build_embedder_install_policy,
    build_model_policy,
    build_no_network_policy,
    build_scheduler_policy,
)
from paperwatch.security.log_redaction import describe_failure_for_operator, install_service_log_redaction
from paperwatch.security.terminal_text import escaping_standard_streams
from paperwatch.storage.database_failures import database_failure

if TYPE_CHECKING:
    from paperwatch.app.context import AppContext

HOME_ENVIRONMENT_VARIABLE = "PAPERWATCH_HOME"

CommandRunner = Callable[["AppContext", argparse.Namespace], int]
# Where each command's code lives: imported only when the command runs (`init`, `dashboard`, `run`, `demo` are handled apart).
COMMAND_RUNNER_LOCATIONS: dict[str, tuple[str, str]] = {
    "doctor": ("paperwatch.interfaces.cli.commands.doctor_command", "run_doctor_command"),
    "collect": ("paperwatch.interfaces.cli.commands.collect_command", "run_collect_command"),
    "work": ("paperwatch.interfaces.cli.commands.work_command", "run_work_command"),
    "reread": ("paperwatch.interfaces.cli.commands.reread_command", "run_reread_command"),
    "retry-failed": ("paperwatch.interfaces.cli.commands.retry_failed_command", "run_retry_failed_command"),
    "embedder": ("paperwatch.interfaces.cli.commands.embedder_command", "run_embedder_command"),
    "report": ("paperwatch.interfaces.cli.commands.report_command", "run_report_command"),
    "status": ("paperwatch.interfaces.cli.commands.status_command", "run_status_command"),
    "access-check": ("paperwatch.interfaces.cli.commands.access_check_command", "run_access_check_command"),
    "capacity": ("paperwatch.interfaces.cli.commands.capacity_command", "run_capacity_command"),
    "backup": ("paperwatch.interfaces.cli.commands.backup_command", "run_backup_command"),
    "label-sample": ("paperwatch.interfaces.cli.commands.label_sample_command", "run_label_sample_command"),
    "topic": ("paperwatch.interfaces.cli.commands.topic_command", "run_topic_command"),
    "feedback": ("paperwatch.interfaces.cli.commands.feedback_command", "run_feedback_command"),
    "explain": ("paperwatch.interfaces.cli.commands.explain_command", "run_explain_command"),
    "requests": ("paperwatch.interfaces.cli.commands.requests_command", "run_requests_command"),
    "screening-calibration": (
        "paperwatch.interfaces.cli.commands.screening_calibration_command",
        "run_screening_calibration_command",
    ),
    "evaluate": ("paperwatch.interfaces.cli.commands.evaluate_command", "run_evaluate_command"),
}
COLLECTOR_COMMAND_NAME = "collect"
EMBEDDER_COMMAND_NAME = "embedder"  # the only command that reaches a model source, and only for the pinned files
# Local files and the database only:
NO_NETWORK_COMMAND_NAMES = frozenset(
    {
        "retry-failed",
        "capacity",
        "backup",
        "label-sample",
        "screening-calibration",
        "topic",
        "feedback",
        "explain",
        "evaluate",  # `evaluate ranking`; `evaluate reading` calls the model (egress_policy_name)
        "requests",
    }
)
UNGUARDED_COMMAND_NAMES = frozenset({"access-check"})  # must try forbidden connections to prove the OS blocks them


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="paperwatch", description="Local daily paper monitor.")
    parser.add_argument("--version", action="version", version=f"paperwatch {__version__}")
    parser.add_argument(
        "--home",
        type=Path,
        default=Path(os.environ.get(HOME_ENVIRONMENT_VARIABLE, ".")),
        help=f"directory holding config.toml, topics.toml, state/ and output/ "
        f"(default: ${HOME_ENVIRONMENT_VARIABLE} or the current directory)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="log progress details to stderr")
    subcommands = parser.add_subparsers(dest="command_name", required=True, metavar="COMMAND")

    subcommands.add_parser("init", help="create config files, directories and the database (idempotent)")
    doctor_parser = subcommands.add_parser("doctor", help="check config, database and every configured model")
    doctor_parser.add_argument(
        "--live",
        action="store_true",
        help="also send the short test request to hosted models (billed); local models always get it",
    )
    collect_parser = subcommands.add_parser(
        "collect", help="collect current and older papers, acquire source text, and queue reviews"
    )
    collect_parser.add_argument(
        "--fixture",
        dest="fixture_paths",
        type=Path,
        action="append",
        metavar="FILE",
        help="import recorded papers from a JSON file instead of the live arXiv / OpenAlex searches (repeatable)",
    )
    collect_parser.add_argument(
        "--skip-searches",
        action="store_true",
        help="no arXiv / OpenAlex searches: promote from the ratings that exist, and fetch the full text of the papers "
        "chosen",
    )
    collect_parser.add_argument(
        "--await-ratings",
        action="store_true",
        help="with abstract triage: keep the slots of a topic whose new papers wait for a rating open for a later "
        "`collect --skip-searches` (what `paperwatch run` does); ignored with --skip-searches",
    )
    work_parser = subcommands.add_parser("work", help="run queued jobs (loops until stopped)")
    work_parser.add_argument("--once", action="store_true", help="run at most one job, then exit")
    work_parser.add_argument(
        "--concurrency",
        type=positive_whole_number,
        metavar="N",
        help="run up to N jobs at once, each still bounded by its models' inference slots "
        "(default: [worker] concurrency)",
    )
    work_parser.add_argument(
        "--now", action="store_true", help="send every model call directly: nothing waits for a batch"
    )
    reread_parser = subcommands.add_parser("reread", help="queue a fresh reading of one paper (operator request)")
    reread_parser.add_argument("paper_id", metavar="PAPER_ID", help="internal paper id, e.g. p_3f9a1c0b7d2e4a51")
    reread_parser.add_argument("--reason", help="why the paper should be read again (stored with the job)")
    retry_parser = subcommands.add_parser(
        "retry-failed", help="put failed jobs back in the queue with fresh attempts (keeps their saved reading stages)"
    )
    add_retry_failed_arguments(retry_parser)
    report_parser = subcommands.add_parser("report", help="publish the daily Markdown report")
    report_parser.add_argument(
        "--date",
        dest="report_date",
        metavar="YYYY-MM-DD",
        help="reporting date (default: the latest date whose cutoff has passed)",
    )
    report_parser.add_argument(
        "--early",
        dest="publish_early",
        action="store_true",
        help="publish today's report now, before its scheduled cutoff (the cutoff becomes "
        "the current time; the opening says so)",
    )
    report_parser.add_argument(
        "--now",
        dest="publish_now",
        action="store_true",
        help="publish today's report with the current time as its cutoff, before or after the scheduled one, "
        "unless today's report is already published (what `run --once` does)",
    )
    add_embedder_arguments(subcommands.add_parser("embedder", help="install or check the pinned screening model"))
    add_status_arguments(
        subcommands.add_parser(
            "status",
            help="a short summary of what is running, today's results and what needs attention (--all: everything)",
        )
    )
    add_topic_arguments(subcommands.add_parser("topic", help="list, add, change, pause, replace and archive topics"))
    add_feedback_arguments(
        subcommands.add_parser("feedback", help="mark a paper relevant, not relevant, or a seed; or list verdicts")
    )
    add_explain_arguments(subcommands.add_parser("explain", help="why a paper ranks where it does and was promoted"))
    access_check_parser = subcommands.add_parser(
        "access-check", help="verify accounts, permissions, egress rules and the extractor sandbox"
    )
    access_check_parser.add_argument(
        "--component",
        required=True,
        choices=(COMPONENT_COLLECTOR, COMPONENT_WORKER),
        help="which service account this is run as",
    )
    access_check_parser.add_argument(
        "--skip-network-probes", action="store_true", help="do not attempt the test connections"
    )
    access_check_parser.add_argument(
        "--public-probe-address",
        dest="public_probe_addresses",
        action="append",
        metavar="IP",
        help="public IP of the probe host, resolved by the caller; the "
        "worker must not be able to connect to it directly (repeatable)",
    )
    capacity_parser = subcommands.add_parser(
        "capacity", help="measured model time per role and per review, and the daily capacity estimate"
    )
    capacity_parser.add_argument(
        "--hours", dest="window_hours", type=hours_window, default=24.0, help="how far back to measure (default 24)"
    )
    backup_parser = subcommands.add_parser(
        "backup",
        help="back up the home (SQLite online backup, settings, extracted text, output), or check a restored backup",
    )
    backup_parser.add_argument(
        "destination_dir",
        type=Path,
        nargs="?",
        metavar="DESTINATION",
        help="directory that receives paperwatch-backup-<UTC time>/ (outside the home)",
    )
    backup_parser.add_argument(
        "--check-restore",
        dest="check_restore_dir",
        type=Path,
        metavar="BACKUP_DIR",
        help="check a backup copied to a fresh directory against its manifest",
    )
    label_parser = subcommands.add_parser(
        "label-sample", help="write a shuffled sample of candidates, without scores, for hand labels"
    )
    label_parser.add_argument("output_path", type=Path, metavar="OUTPUT.csv", help="new CSV file (never overwritten)")
    label_parser.add_argument(
        "--size", dest="sample_size", type=positive_whole_number, default=40, help="at least 40 (default 40)"
    )
    label_parser.add_argument(
        "--seed",
        dest="sample_seed",
        type=whole_number,
        default=20261121,
        help="the draw is reproducible for a given seed",
    )
    subcommands.add_parser(
        "screening-calibration",
        help="how a raw screening-score floor would have changed which papers were read, and the floor it recommends",
    )
    add_evaluate_arguments(
        subcommands.add_parser("evaluate", help="measure the ranker (offline), or compare two ways of reading papers")
    )
    add_dashboard_arguments(
        subcommands.add_parser(
            "dashboard",
            aliases=["monitor"],
            help="serve the dashboard: what paperwatch is doing, has found and plans to do; operator sign-in "
            "(`dashboard token`)",
        )
    )
    add_requests_arguments(
        subcommands.add_parser("requests", help="list or apply the requests made from the dashboard page")
    )
    add_demo_arguments(
        subcommands.add_parser(
            "demo", help="show the whole pipeline on invented papers in about a minute, offline (no setup needed)"
        )
    )
    run_parser = subcommands.add_parser(
        "run", help="keep the daily schedule running: collect, work, report (and the dashboard) as child processes"
    )
    add_run_arguments(run_parser)
    return parser


def egress_policy_name(arguments: argparse.Namespace) -> str:
    """The name a command's egress policy is chosen by: the command's own, except that `evaluate reading` calls the
    model while `evaluate ranking` may reach nothing."""
    if arguments.command_name == "evaluate" and arguments.evaluate_target == EVALUATE_TARGET_READING:
        return "evaluate reading"
    return str(arguments.command_name)


def select_egress_policy_for_command(command_name: str, app_config: AppConfig) -> EgressPolicy | None:
    """The one egress policy a command's process runs under (None: unguarded, access-check only)."""
    if command_name in UNGUARDED_COMMAND_NAMES:
        return None
    if command_name in NO_NETWORK_COMMAND_NAMES:
        return build_no_network_policy(command_name)
    if command_name == COLLECTOR_COMMAND_NAME:
        return build_collector_policy(
            load_provider_access_rules().all_permitted_hosts(), app_config.extractor.container_runtime
        )
    if command_name == EMBEDDER_COMMAND_NAME:
        return build_embedder_install_policy(
            (host for pinned_model in PINNED_EMBEDDING_MODELS.values() for host in pinned_model.allowed_download_hosts),
            (
                suffix
                for pinned_model in PINNED_EMBEDDING_MODELS.values()
                for suffix in pinned_model.allowed_download_host_suffixes
            ),
        )
    return build_model_policy(
        (model_settings.resolved_base_url for model_settings in app_config.models_by_name.values()),
        component_label=command_name,
        refused_hosts=paper_provider_hosts(),
        allowed_executables=(app_config.extractor.container_runtime,) if command_name == "doctor" else (),
    )


def load_command_runner(command_name: str) -> CommandRunner:
    """Import the command's module now and return its runner (see COMMAND_RUNNER_LOCATIONS)."""
    module_name, function_name = COMMAND_RUNNER_LOCATIONS[command_name]
    command_runner: CommandRunner = getattr(importlib.import_module(module_name), function_name)
    return command_runner


def arm_egress_policy_for_command(command_name: str, app_config: AppConfig) -> None:
    """Defence in depth behind nftables: limit what this process may resolve, connect to, and launch."""
    selected_policy = select_egress_policy_for_command(command_name, app_config)
    if selected_policy is not None:
        arm_egress_policy(selected_policy)


def main(argv: list[str] | None = None) -> int:
    with escaping_standard_streams():  # nothing printed out of data can drive the terminal (security/terminal_text)
        return _run_command_line(argv)


def _run_command_line(argv: list[str] | None) -> int:
    arguments = build_argument_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if arguments.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    install_service_log_redaction()  # No keys, signed URLs, or paper text in service logs
    try:
        if arguments.command_name == "init":
            from paperwatch.interfaces.cli.commands.init_command import run_init_command

            arm_egress_policy(build_no_network_policy("init"))
            return run_init_command(arguments.home, arguments)
        if arguments.command_name == "demo":
            from paperwatch.interfaces.cli.commands.demo_command import run_demo_command

            arm_egress_policy(build_demo_policy())
            return run_demo_command(arguments)
        if arguments.command_name in ("dashboard", "monitor"):
            # It never opens the main database for writing or insists on the current schema version, so it also
            # watches a deployment that runs an older version. Its only write is the request inbox.
            from paperwatch.interfaces.cli.commands.dashboard_command import run_dashboard_command

            if arguments.command_name == "monitor":
                print("paperwatch: `monitor` is now `dashboard`; the old name keeps working for now", file=sys.stderr)
            app_config = load_app_config(arguments.home)
            arm_egress_policy(build_dashboard_policy())
            return run_dashboard_command(app_config, arguments)
        if arguments.command_name == "run":
            from paperwatch.interfaces.cli.commands.run_command import run_scheduler_command

            app_config = load_app_config(arguments.home)
            arm_egress_policy(build_scheduler_policy(sys.executable))
            return run_scheduler_command(app_config, arguments)
        from paperwatch.app.context import AppContext

        command_runner = load_command_runner(arguments.command_name)
        app = AppContext.load(arguments.home)
        try:
            arm_egress_policy_for_command(egress_policy_name(arguments), app.config)
            return command_runner(app, arguments)
        except sqlite3.OperationalError as sqlite_error:
            if getattr(sqlite_error, "sqlite_errorcode", sqlite3.SQLITE_ERROR) == sqlite3.SQLITE_ERROR:
                raise  # a mistake in a statement: only the traceback helps
            raise database_failure(app.config.database_path, "use", sqlite_error) from sqlite_error
        finally:
            app.close()
    except PaperwatchError as failure:
        print(describe_failure_for_operator(failure), file=sys.stderr)
        return failure.process_exit_code
    except KeyboardInterrupt:
        return 130
