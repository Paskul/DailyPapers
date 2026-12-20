"""`paperwatch demo [--home DIR] [--port N] [--keep] [--no-dashboard]`: the whole pipeline in about a minute, offline.

    paperwatch demo                  # make a demo home, load 72 invented papers, rank, read, report, then show the page
    paperwatch demo --keep           # ... and leave the home (its report and notes) in place afterwards
    paperwatch --home DIR demo       # the same as `paperwatch demo --home DIR`

The demo needs no model server, no model download, no container and no network: the model is the offline stand-in, the
embedder hashes words, and the process runs under an egress policy that allows nothing except serving its own page on
127.0.0.1. Every file and page it writes carries a banner that says the data is invented. It uses only a directory that
does not exist, is empty or is an earlier demo's home, and removes only what it wrote. The stages are in paperwatch.app.demo_run, the home in paperwatch.app.demo_home.
"""

from __future__ import annotations

import argparse
import os
import tempfile
import time
from pathlib import Path

from paperwatch.app.demo_home import (
    DEMO_BANNER,
    create_demo_home,
    refuse_unless_demo_or_empty,
    remove_demo_home_contents,
)
from paperwatch.app.demo_run import DemoOutcome, run_demo_pipeline
from paperwatch.config import AppConfig
from paperwatch.config.dashboard_defaults import DEFAULT_HISTORY_HOURS, DEFAULT_LISTEN_ADDRESS, DEFAULT_PORT
from paperwatch.core.errors import ConfigurationError
from paperwatch.core.plurals import count_noun
from paperwatch.interfaces.cli.commands.stop_signals import end_like_ctrl_c_on_sigterm
from paperwatch.interfaces.dashboard.dashboard_server import (
    DashboardPortUnavailable,
    SnapshotProvider,
    create_dashboard_server,
)

TEMPORARY_HOME_PREFIX = "paperwatch-demo-"
HOME_ENVIRONMENT_VARIABLE = "PAPERWATCH_HOME"  # the general --home's default (interfaces.cli.main)


def run_demo_command(arguments: argparse.Namespace) -> int:
    started_at = time.monotonic()
    requested_home = requested_demo_home(arguments)
    if requested_home is None:
        home_dir = Path(tempfile.mkdtemp(prefix=TEMPORARY_HOME_PREFIX)).resolve()
        directory_is_ours = True
    else:
        directory_is_ours = not requested_home.exists()  # an existing empty or marked directory stays when we leave
        home_dir = requested_home
        refuse_unless_demo_or_empty(home_dir)  # before anything is printed or written
    print(f"paperwatch demo: {DEMO_BANNER}")
    print("It needs no model server, no download, no container and makes no network request.\n")
    keep_home = arguments.keep
    end_like_ctrl_c_on_sigterm()  # `kill` ends the demo as cleanly as Ctrl+C does
    try:
        app_config = create_demo_home(home_dir)
        print(f"Demo home: {home_dir}\n")
        outcome = run_demo_pipeline(app_config, print)
        print(_describe_results(app_config, outcome, seconds=time.monotonic() - started_at, keep_home=keep_home))
        if not arguments.no_dashboard:
            _serve_page_until_interrupted(app_config, arguments.port)
    except KeyboardInterrupt:
        print()
    finally:
        if keep_home:
            print(f"Kept the demo home {home_dir}. Run the demo with --home {home_dir} again to replace it.")
        else:
            remove_demo_home_contents(home_dir, remove_directory=directory_is_ours)
    return 0


def requested_demo_home(arguments: argparse.Namespace) -> Path | None:
    """The demo home the command line names: `demo --home DIR`, or the general `paperwatch --home DIR demo` (an
    explicitly given general home is never ignored). None for a new temporary home. Refuses two different homes."""
    demo_home = arguments.demo_home.expanduser().resolve() if arguments.demo_home is not None else None
    general_home: Path | None = getattr(arguments, "home", None)
    default_home = Path(os.environ.get(HOME_ENVIRONMENT_VARIABLE, "."))
    if general_home is None or general_home == default_home:  # not given (it cannot be told apart from its default)
        return demo_home
    general_home = general_home.expanduser().resolve()
    if demo_home is not None and demo_home != general_home:
        raise ConfigurationError(
            f"two different demo homes were given: --home {general_home} and demo --home {demo_home}",
            operator_hint="give the demo home once, e.g. `paperwatch demo --home DIR`",
        )
    return general_home


def _describe_results(app_config: AppConfig, outcome: DemoOutcome, *, seconds: float, keep_home: bool) -> str:
    lines = [
        "",
        f"Done in {seconds:.1f} s. What it wrote:",
        f"  report  {outcome.report_path}  ({count_noun(outcome.published_paper_count, 'paper')})",
        f"  notes   {app_config.paper_notes_dir}  ({count_noun(outcome.paper_note_count, 'note')}, one per paper read)",
        "",
        "How well the ranker found the papers the corpus marks as highly relevant (top ten of each topic):",
    ]
    lines += [
        f"  {summary.topic_key}: {summary.found_in_top_ten_count} of {summary.relevant_paper_count} in the top ten"
        for summary in outcome.ranking_summaries
    ]
    lines.append(
        "\nThe demo ranks with a word-hashing stand-in, not the embedding model of a real home, so these figures "
        "understate the tool; docs/RANKING.md has the figures measured with the real model."
    )
    if not keep_home:
        lines.append("\nThe home is deleted when the demo ends; run it with --keep to look at the files afterwards.")
    return "\n".join(lines)


def _serve_page_until_interrupted(app_config: AppConfig, requested_port: int | None) -> None:
    snapshot_provider = SnapshotProvider(app_config, default_history_hours=DEFAULT_HISTORY_HOURS)
    try:
        server = create_dashboard_server(
            app_config,
            listen_address=DEFAULT_LISTEN_ADDRESS,
            port=DEFAULT_PORT if requested_port is None else requested_port,
            snapshot_provider=snapshot_provider,
        )
    except DashboardPortUnavailable as bind_failure:
        if requested_port is not None or not bind_failure.address_in_use:
            raise
        server = create_dashboard_server(
            app_config, listen_address=DEFAULT_LISTEN_ADDRESS, port=0, snapshot_provider=snapshot_provider
        )
    print(f"\nThe page: http://{server.server_name}:{server.server_port}/   (Ctrl+C ends the demo)", flush=True)
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        server.server_close()
