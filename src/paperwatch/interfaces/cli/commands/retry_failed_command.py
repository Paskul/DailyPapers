"""`paperwatch retry-failed [--component C] [--job JOB_ID] [--dry-run]`: give failed jobs a fresh set of attempts.

A failed job ends for good, with its reason kept. When the cause is fixed on the host side (for example by the
host-side corrections of roles/answer_salvage.py), this operator command puts such jobs back in the queue. The job is the SAME logical job: it keeps its input, its priority, and its saved reading stages, so a long
paper continues with its first missing section instead of starting over. This differs from `reread`, which starts a
new reading generation and reads the paper from the beginning.

By default only jobs whose last failure came from the model's answers ("model-output") are requeued. `--component`
picks other components (repeatable), and `--job` picks individual jobs whatever their component. `--dry-run` lists
the jobs without changing them.
"""

from __future__ import annotations

import argparse
import sqlite3

from paperwatch.app.context import AppContext
from paperwatch.core.errors import ConfigurationError
from paperwatch.core.plurals import count_noun
from paperwatch.interfaces.cli.commands.command_arguments import DEFAULT_RETRY_COMPONENT
from paperwatch.storage.database import write_transaction
from paperwatch.storage.retry_failed_jobs import (
    JobSummary,
    load_failed_jobs_of_components,
    load_jobs_by_id,
    requeue_failed_job,
)


def run_retry_failed_command(app: AppContext, arguments: argparse.Namespace) -> int:
    failed_jobs = select_failed_jobs(
        app.connection, components=tuple(arguments.components or ()), job_ids=tuple(arguments.job_ids or ())
    )
    if not failed_jobs:
        print("no failed job matches; nothing to requeue")
        return 0
    for failed_job in failed_jobs:
        print(
            f"{'would requeue' if arguments.dry_run else 'requeue'} {failed_job.job_id} ({failed_job.kind}"
            f"{', paper ' + failed_job.paper_id if failed_job.paper_id else ''}; failed in "
            f"[{failed_job.last_error_component}] after {count_noun(failed_job.attempts, 'attempt')})"
        )
    if arguments.dry_run:
        print(f"{count_noun(len(failed_jobs), 'job')} would be requeued (dry run: nothing changed)")
        return 0
    with write_transaction(app.connection):
        requeued_count = sum(requeue_failed_job(app.connection, failed_job) for failed_job in failed_jobs)
    print(
        f"{count_noun(requeued_count, 'job')} back in the queue with a fresh set of attempts; saved reading stages are reused. "
        "The worker picks them up in priority order."
    )
    return 0


def select_failed_jobs(
    connection: sqlite3.Connection, *, components: tuple[str, ...], job_ids: tuple[str, ...]
) -> list[JobSummary]:
    if job_ids:
        selected_jobs = load_jobs_by_id(connection, job_ids)
        not_failed = sorted(set(job_ids) - {job.job_id for job in selected_jobs if job.status == "failed"})
        if not_failed:
            raise ConfigurationError(
                f"not a failed job: {', '.join(not_failed)}", operator_hint="`paperwatch status` lists failed jobs"
            )
        return selected_jobs
    return load_failed_jobs_of_components(connection, components or (DEFAULT_RETRY_COMPONENT,))
