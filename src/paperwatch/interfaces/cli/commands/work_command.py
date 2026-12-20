"""`paperwatch work [--once] [--concurrency N] [--now]`: claim due jobs and run them, each a bounded unit of work.

`--concurrency N` (default `[worker] concurrency`) runs up to N jobs at once in the loop; `--once` runs one job.
`--now` sends every model call directly, so nothing started by this run waits for a hosted model's batch.

The worker itself lives in paperwatch.app.worker: the job handlers (job_handlers), one cycle of claim, handle, and
commit (work_cycle), and the long-running loop with its stop handling (loop). This module runs one cycle or the loop
and prints each cycle's report.
"""

from __future__ import annotations

import argparse
import sys

from paperwatch.app.context import AppContext
from paperwatch.app.operator_requests import apply_operator_requests
from paperwatch.app.worker.batch_steps import run_batch_steps
from paperwatch.app.worker.loop import run_worker_loop
from paperwatch.app.worker.work_cycle import WorkCycleOutcome, WorkCycleReport, run_single_work_cycle
from paperwatch.config.sections.worker import MAXIMUM_WORKER_CONCURRENCY
from paperwatch.core.errors import ConfigurationError
from paperwatch.security.log_redaction import describe_failure_for_operator, redact_service_log_text

EXIT_CODE_BY_OUTCOME = {
    WorkCycleOutcome.NO_JOB_DUE: 0,
    WorkCycleOutcome.JOB_COMPLETED: 0,
    WorkCycleOutcome.LEASE_LOST: 0,
    WorkCycleOutcome.STOPPED: 0,
    WorkCycleOutcome.JOB_WAITING_FOR_BATCH: 0,
}


def run_work_command(app: AppContext, arguments: argparse.Namespace) -> int:
    concurrency = arguments.concurrency if arguments.concurrency is not None else app.config.worker.concurrency
    if not 1 <= concurrency <= MAXIMUM_WORKER_CONCURRENCY:
        raise ConfigurationError(f"--concurrency must be between 1 and {MAXIMUM_WORKER_CONCURRENCY}")
    app.sends_model_calls_directly = bool(getattr(arguments, "now", False))
    apply_operator_requests(app)  # dashboard requests (e.g. read a paper next) take effect before the first job
    if arguments.once:
        # An operator ran this by hand, so probe a paused model server immediately instead of waiting.
        cycle_report = run_single_work_cycle(app, probe_paused_model_now=True)
        _print_cycle_report(cycle_report)
        batch_report = run_batch_steps(app, queue_is_idle=True)  # submit what waits, store what has ended
        if batch_report is not None and batch_report.did_something:
            print(f"work: {batch_report.describe()}", flush=True)
        if cycle_report.outcome in EXIT_CODE_BY_OUTCOME:
            return EXIT_CODE_BY_OUTCOME[cycle_report.outcome]
        return cycle_report.failure.process_exit_code if cycle_report.failure else 1
    return _run_worker_loop(app, concurrency)


def _run_worker_loop(app: AppContext, concurrency: int) -> int:
    run_worker_loop(app, on_started=_print_worker_started, on_cycle_report=_print_cycle_report, concurrency=concurrency)
    print("paperwatch worker stopped", flush=True)
    return 0


def _print_worker_started() -> None:
    print("paperwatch worker started; Ctrl+C or SIGTERM stops it (the current job goes back to the queue)", flush=True)


def _print_cycle_report(cycle_report: WorkCycleReport) -> None:
    if cycle_report.failure is not None:
        print(
            describe_failure_for_operator(
                cycle_report.failure, message_override=cycle_report.message, full_text_is_stored=True
            ),
            file=sys.stderr,
            flush=True,
        )
    else:
        print(f"work: {redact_service_log_text(cycle_report.message)}", flush=True)
