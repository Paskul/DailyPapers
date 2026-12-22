"""`paperwatch evaluate reading OUTPUT.md [--papers N]`: read papers in one call and section by section, and write the
two readings side by side for a person to judge.

It calls the configured models, so it runs under the model egress policy, unlike `evaluate ranking` (interfaces/cli/main.py).
It can take hours: every finished paper is saved at once, Ctrl+C stops it, and the same command continues.
(paperwatch.app.reading_evaluation, paperwatch.pipeline.evaluation.reading_comparison)
"""

from __future__ import annotations

import argparse
import functools
import sys

from paperwatch.app.context import AppContext
from paperwatch.app.reading_evaluation import compare_readings
from paperwatch.core.plurals import count_noun
from paperwatch.core.worker_stop import WorkerStopRequested
from paperwatch.interfaces.cli.commands.stop_signals import end_model_waits_on_stop_signals


def run_evaluate_reading_command(app: AppContext, arguments: argparse.Namespace) -> int:
    announce = functools.partial(print, flush=True)
    announce("reading papers both ways; this can take hours. Ctrl+C stops it, and the same command continues")
    end_model_waits_on_stop_signals()
    try:
        files = compare_readings(app, arguments.output_path, arguments.paper_count, announce)
    except WorkerStopRequested:
        print("stopped; the finished papers are saved, and the same command continues", file=sys.stderr, flush=True)
        return 130
    pair_count = sum(paper.failure is None for paper in files.papers)
    announce(
        f"{count_noun(pair_count, 'paper')} to judge in {files.output_path}; the cost, the key and the setting are at its "
        f"end. {files.readings_path.name} beside it lets a larger --papers continue; delete it when you are done"
    )
    return 0
