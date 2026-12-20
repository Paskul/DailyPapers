"""`retry-failed` requeues failed jobs and keeps their saved stages."""

from __future__ import annotations

import argparse
import json

from test_model_contract import _load_app_with_one_queued_paper

from paperwatch.app.worker.work_cycle import WorkCycleOutcome, run_single_work_cycle
from paperwatch.interfaces.cli.commands.retry_failed_command import run_retry_failed_command
from paperwatch.models.fake_client import FakeModelClient
from paperwatch.roles.fake_answers import build_fake_model_client


def test_retry_failed_requeues_model_output_failures_only(tmp_path, capsys):
    app = _load_app_with_one_queued_paper(
        tmp_path, build_fake_model_client({"reviewer": json.dumps({"wrong": "shape"})})
    )
    try:
        assert (
            run_single_work_cycle(app, probe_paused_model_now=False).outcome == WorkCycleOutcome.JOB_FAILED_PERMANENTLY
        )
        arguments = argparse.Namespace(components=None, job_ids=None, dry_run=True)
        assert run_retry_failed_command(app, arguments) == 0
        assert "would requeue" in capsys.readouterr().out
        assert app.connection.execute("SELECT status FROM jobs").fetchone()[0] == "failed"

        assert (
            run_retry_failed_command(app, argparse.Namespace(components=["database"], job_ids=None, dry_run=False)) == 0
        )
        assert app.connection.execute("SELECT status FROM jobs").fetchone()[0] == "failed"

        assert run_retry_failed_command(app, argparse.Namespace(components=None, job_ids=None, dry_run=False)) == 0
        [job_row] = app.connection.execute("SELECT status, attempts, last_error FROM jobs").fetchall()
        assert (job_row["status"], job_row["attempts"]) == ("queued", 0)
        assert job_row["last_error"].startswith("requeued by the operator after: [model-output]")
        assert app.connection.execute("SELECT status FROM papers").fetchone()[0] == "queued"
        fake_model_client = app.model_backend
        assert isinstance(fake_model_client, FakeModelClient)
        fake_model_client._canned_final_answers_by_role.pop("reviewer")
        assert run_single_work_cycle(app, probe_paused_model_now=False).outcome == WorkCycleOutcome.JOB_COMPLETED
    finally:
        app.close()
