"""The options of `paperwatch evaluate`. Imports nothing heavy, so the parser stays cheap (see command_arguments)."""

from __future__ import annotations

import argparse
from pathlib import Path

DEFAULT_CUTOFFS = (10, 30)  # the same as paperwatch.pipeline.evaluation.ranking_metrics.DEFAULT_CUTOFFS
DEFAULT_FOLD_COUNT = 4
EVALUATE_TARGET_RANKING = "ranking"
EVALUATE_TARGET_READING = "reading"
DEFAULT_COMPARED_PAPERS = 10


def _positive_whole_number(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
    if value <= 0:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _fold_count(text: str) -> int:
    value = _positive_whole_number(text)
    if value < 2:
        raise argparse.ArgumentTypeError("a held-out run needs at least 2 folds")
    return value


def add_evaluate_arguments(evaluate_parser: argparse.ArgumentParser) -> None:
    targets = evaluate_parser.add_subparsers(dest="evaluate_target", required=True, metavar="WHAT")
    reading_parser = targets.add_parser(
        EVALUATE_TARGET_READING,
        help="read papers in one call and section by section, for you to judge (calls the model, takes hours)",
    )
    reading_parser.add_argument(
        "output_path",
        type=Path,
        metavar="OUTPUT.md",
        help="the Markdown file for the pairs; give the same file again to continue a stopped comparison",
    )
    reading_parser.add_argument(
        "--papers",
        dest="paper_count",
        type=_positive_whole_number,
        default=DEFAULT_COMPARED_PAPERS,
        metavar="N",
        help="how many papers to compare, the last read first (default %(default)s)",
    )
    ranking_parser = targets.add_parser(
        EVALUATE_TARGET_RANKING,
        help="score the ranker against labels: a graded corpus (default), your own grades, or held-out seeds",
    )
    labels = ranking_parser.add_mutually_exclusive_group()
    labels.add_argument(
        "--corpus",
        dest="corpus_path",
        type=Path,
        metavar="FILE",
        help="a graded corpus file (default: the corpus that ships with paperwatch)",
    )
    labels.add_argument(
        "--labels",
        dest="labels_path",
        type=Path,
        metavar="FILE.csv",
        help="your own yes/no grades: the sheet of `paperwatch label-sample` with would_read filled in. They only "
        "measure the ranking, they never train it",
    )
    labels.add_argument(
        "--held-out-seeds",
        action="store_true",
        help="hide some seed papers of each topic of this database and measure where they rank; also compares the "
        "screening order of the papers that were read with the assessor's ratings. Reads the database, changes nothing",
    )
    ranking_parser.add_argument(
        "--fusion",
        dest="fusion_modes",
        action="append",
        metavar="NAME",
        help="measure only this fusion mode in the fusion rows (repeatable; default: every mode the ranker offers)",
    )
    ranking_parser.add_argument(
        "--oracle-triage",
        action="store_true",
        help="add a row for abstract triage with a perfect rater (the grades as ratings): the ceiling triage can reach",
    )
    ranking_parser.add_argument(
        "--k",
        dest="cutoffs",
        type=_positive_whole_number,
        action="append",
        metavar="N",
        help=f"a cutoff for recall@k and nDCG@k (repeatable; default: {', '.join(map(str, DEFAULT_CUTOFFS))})",
    )
    ranking_parser.add_argument(
        "--folds",
        type=_fold_count,
        default=DEFAULT_FOLD_COUNT,
        help=f"with --held-out-seeds: how many folds the seeds of a topic are split into (default {DEFAULT_FOLD_COUNT})",
    )
    ranking_parser.add_argument(
        "--json", dest="json_output", action="store_true", help="print the full result as JSON instead of the tables"
    )
    ranking_parser.add_argument(
        "--no-record",
        action="store_true",
        help="do not store this run in the database (by default each run is stored, for the change against the next)",
    )
