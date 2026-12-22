"""`paperwatch evaluate ranking`: score the ranker against labels, and keep the run to compare with the next.
(`paperwatch evaluate reading` is in evaluate_reading_command.)

Runs under the no-network egress policy and needs no model server. By default it measures the graded corpus that ships
with paperwatch; with `--labels` it measures a person's own grades (a filled-in sheet of `label-sample`), with
`--held-out-seeds` this database's own seeds and the assessor's ratings. The database is only read, except that each
run is appended to its stored runs unless `--no-record` is given.
(paperwatch.app.ranking_evaluation, paperwatch.pipeline.evaluation.ranking_benchmark)
"""

from __future__ import annotations

import argparse
import json
import sys

from paperwatch.app.context import AppContext
from paperwatch.app.ranking_evaluation import (
    LABEL_SOURCE_ASSESSOR_RATINGS,
    LABEL_SOURCE_HELD_OUT_SEEDS,
    PreviousRun,
    RankingEvaluationOptions,
    evaluate_graded_corpus,
    evaluate_held_out_seeds,
    evaluate_operator_grades,
    load_previous_run,
    record_ranking_result,
)
from paperwatch.core.errors import ConfigurationError
from paperwatch.core.graded_corpus import load_graded_corpus
from paperwatch.interfaces.cli.commands.evaluate_arguments import DEFAULT_CUTOFFS, EVALUATE_TARGET_READING
from paperwatch.interfaces.cli.commands.evaluate_reading_command import run_evaluate_reading_command
from paperwatch.pipeline.evaluation.label_sheet import read_label_sheet
from paperwatch.pipeline.evaluation.operator_grades import OperatorGrades, format_operator_grades
from paperwatch.pipeline.evaluation.ranking_benchmark import BenchmarkResult
from paperwatch.pipeline.evaluation.ranking_report import format_ranking_report


def run_evaluate_command(app: AppContext, arguments: argparse.Namespace) -> int:
    if arguments.evaluate_target == EVALUATE_TARGET_READING:
        return run_evaluate_reading_command(app, arguments)
    options = RankingEvaluationOptions(
        cutoffs=tuple(sorted(set(arguments.cutoffs or DEFAULT_CUTOFFS))),
        fusion_modes=tuple(arguments.fusion_modes or ()),
        fold_count=arguments.folds,
        oracle_triage=arguments.oracle_triage,
    )
    grades: OperatorGrades | None = None
    missing_sources: set[str] = set()
    if arguments.labels_path is not None:
        if arguments.oracle_triage:
            raise ConfigurationError(
                "--oracle-triage cannot be used with --labels",
                operator_hint="a perfect rater needs grades from 0 to 4; a label sheet holds only yes and no",
            )
        grades, grades_result = evaluate_operator_grades(
            app.connection,
            app.config.screening,
            read_label_sheet(arguments.labels_path),
            options,
            with_triage_labels=app.config.triage.enabled,
        )
        results = [] if grades_result is None else [grades_result]
    elif arguments.held_out_seeds:
        results = evaluate_held_out_seeds(
            app.connection,
            app.config.screening,
            app.config.embedding_model_dir,
            app.config.report.minimum_reading_priority,
            options,
        )
        missing_sources = {LABEL_SOURCE_HELD_OUT_SEEDS, LABEL_SOURCE_ASSESSOR_RATINGS} - {
            result.label_source for result in results
        }
    else:
        results = [
            evaluate_graded_corpus(
                app.config.screening,
                app.config.embedding_model_dir,
                options,
                corpus=load_graded_corpus(arguments.corpus_path),
            )
        ]
    previous_runs = [load_previous_run(app.connection, result) for result in results]
    if not arguments.no_record:
        for result in results:
            record_ranking_result(app.connection, result)
    if arguments.json_output:
        json.dump(
            {
                "results": [
                    {**result.to_json_dict(), "previous_run": _previous_run_json(previous_run)}
                    for result, previous_run in zip(results, previous_runs)
                ],
                "not_measured": sorted(missing_sources),
                **({} if grades is None else {"grades": grades.to_json_dict()}),
            },
            sys.stdout,
            indent=2,
            sort_keys=True,
        )
        sys.stdout.write("\n")
        return 0
    if grades is not None:
        print("\n".join([*format_operator_grades(grades), ""]))
        if not results:
            print("Not measured: it takes a topic with a paper you would read and one you would not.")
    for result, previous_run in zip(results, previous_runs):
        for line in _report_lines(result, previous_run):
            print(line)
        print()
    for label_source in sorted(missing_sources):
        print(f"Not measured: {label_source}: this database has too few labelled papers (see `paperwatch topic show`).")
    if not arguments.no_record and results:
        print("Each run is stored; the next run on the same labels and embedder prints its change against this one.")
    return 0


def _report_lines(result: BenchmarkResult, previous_run: PreviousRun | None) -> list[str]:
    return format_ranking_report(
        result,
        previous_run_at=None if previous_run is None else previous_run.run_at,
        previous_same_settings=previous_run is not None
        and previous_run.settings_fingerprint == result.settings_fingerprint,
        previous_mean_metrics=None if previous_run is None else previous_run.mean_metrics_by_configuration,
    )


def _previous_run_json(previous_run: PreviousRun | None) -> dict[str, object] | None:
    if previous_run is None:
        return None
    return {
        "run_at": previous_run.run_at,
        "settings_fingerprint": previous_run.settings_fingerprint,
        "mean_metrics": previous_run.mean_metrics_by_configuration,
    }
