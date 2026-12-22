"""`paperwatch collect`: run one collection (paperwatch.app.collect_run) and print its report.

The collector is the only component allowed to contact paper providers (its process arms the collector egress
policy), and it does so only through paperwatch.providers.provider_gateway.ProviderGateway's fixed operations.
`--fixture FILE` replaces the live searches with recorded records (a replay, which contacts no provider);
`--skip-searches` skips them, and still fetches the full text of the papers it promotes. If the embedding model is
unavailable, every other stage still runs and the command ends with the screening failure (exit code 12) so the
problem is visible. `--await-ratings` (what `paperwatch run` passes to the collect that searches) keeps the reading
slots of a topic whose new papers wait for abstract ratings open for the follow-up collect without searches; by hand,
without it, a collect promotes from the ratings that exist.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable

from paperwatch.app.collect_run import run_collection
from paperwatch.app.context import AppContext
from paperwatch.app.operator_requests import apply_operator_requests
from paperwatch.providers.provider_gateway import ProviderGateway
from paperwatch.security.log_redaction import describe_failure_for_operator


def print_line_now(line: str) -> None:
    """Each line leaves at once, even into a pipe (a log or the journal), so its arrival time is when it happened."""
    print(line, flush=True)


def run_collect_command(
    app: AppContext, arguments: argparse.Namespace, *, build_gateway: Callable[[], ProviderGateway] | None = None
) -> int:
    """`build_gateway` lets tests inject a gateway with a recorded transport; production uses the collector's."""
    apply_operator_requests(app)  # dashboard requests (topic and phrase changes) take effect before this run
    fixture_paths = getattr(arguments, "fixture_paths", None) or []
    run_live_searches = not fixture_paths and not getattr(arguments, "skip_searches", False)
    run_mode = "fixture" if fixture_paths else ("live" if run_live_searches else "skip_searches")
    screening_failure = run_collection(
        app,
        fixture_paths=fixture_paths,
        run_live_searches=run_live_searches,
        fetch_source_texts=not fixture_paths,
        run_mode=run_mode,
        report_line=print_line_now,
        build_gateway=build_gateway,
        await_ratings=getattr(arguments, "await_ratings", False),
    )
    if screening_failure is not None:
        print(describe_failure_for_operator(screening_failure), file=sys.stderr)
        return screening_failure.process_exit_code
    return 0
