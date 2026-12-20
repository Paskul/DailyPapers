"""SIGTERM aborts a model call and puts the job back without using an attempt (worker_stop.py)."""

from __future__ import annotations

import signal
import time

import pytest
from conftest import RECORDED_PAPER_FIXTURE, PaperwatchHome
from test_model_contract import _load_app_with_one_queued_paper

from paperwatch.app.context import FAKE_MODEL_DELAY_ENVIRONMENT_VARIABLE
from paperwatch.app.worker.work_cycle import WorkCycleOutcome, run_single_work_cycle
from paperwatch.core.worker_stop import (
    WorkerStopRequested,
    interruptible_model_wait,
    request_worker_stop,
    reset_worker_stop_request,
)
from paperwatch.roles.fake_answers import build_fake_model_client


def test_a_stop_request_during_a_model_call_puts_the_job_back_without_using_an_attempt(tmp_path):
    def stop_while_the_model_is_thinking(_request):
        request_worker_stop()  # what the SIGTERM handler does; we are inside the interruptible wait
        raise AssertionError("not reached")

    reset_worker_stop_request()
    app = _load_app_with_one_queued_paper(
        tmp_path, build_fake_model_client({"reviewer": stop_while_the_model_is_thinking})
    )
    try:
        cycle_report = run_single_work_cycle(app, probe_paused_model_now=False)
        assert cycle_report.outcome == WorkCycleOutcome.STOPPED
        [job_row] = app.connection.execute("SELECT status, attempts, lease_token FROM jobs").fetchall()
        assert (job_row["status"], job_row["attempts"], job_row["lease_token"]) == ("queued", 0, None)
        assert app.connection.execute("SELECT status FROM papers").fetchone()[0] == "queued"
        assert app.connection.execute("SELECT COUNT(*) FROM model_calls").fetchone()[0] == 0
        # Later calls refuse to start until the worker exits.
        with pytest.raises(WorkerStopRequested), interruptible_model_wait():
            pass
    finally:
        reset_worker_stop_request()
        app.close()


def test_sigterm_stops_a_real_worker_within_seconds_during_a_long_model_call(initialized_home: PaperwatchHome):
    initialized_home.use_fake_model()
    initialized_home.add_example_topic()
    assert initialized_home.run_cli("collect", "--fixture", str(RECORDED_PAPER_FIXTURE)).exit_code == 0
    worker = initialized_home.start_cli("work", environment_overrides={FAKE_MODEL_DELAY_ENVIRONMENT_VARIABLE: "120"})
    deadline = time.monotonic() + 30
    while initialized_home.query("SELECT status FROM jobs")[0]["status"] != "running":
        assert time.monotonic() < deadline, "the worker never claimed the job"
        time.sleep(0.1)
    time.sleep(1.0)  # inside the (120 s) model call
    stop_sent_at = time.monotonic()
    worker.send_signal(signal.SIGTERM)
    exit_code = worker.wait(timeout=20)
    assert exit_code == 0 and time.monotonic() - stop_sent_at < 10
    [job_row] = initialized_home.query("SELECT status, attempts, lease_token FROM jobs")
    assert (job_row["status"], job_row["attempts"], job_row["lease_token"]) == ("queued", 0, None)
    assert worker.stdout is not None
    assert "back in the queue without using an attempt" in worker.stdout.read()
