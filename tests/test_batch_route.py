"""The whole batch route against the fake Anthropic API: the real SDK's Message Batches calls, submission, polling,
results, crashes around the submission, the spend limit, and the worker loop."""

from __future__ import annotations

import dataclasses
import json
import threading
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from conftest import build_in_process_app
from fake_anthropic_server import FakeAnthropicServer
from test_batch_parking import WAITING_TEST_ROLE, cutoff_far_from_now
from test_concurrent_work import enqueue_test_jobs, run_loop_until

from paperwatch.app.worker import batch_steps, job_handlers
from paperwatch.app.worker.batch_steps import RECONCILE_AFTER, run_batch_steps
from paperwatch.app.worker.job_handlers import JobHandlerResult
from paperwatch.app.worker.work_cycle import WorkCycleOutcome, run_single_work_cycle
from paperwatch.core.clock import utc_now
from paperwatch.models import anthropic_backend
from paperwatch.models.anthropic_backend import AnthropicBackend
from paperwatch.models.batch_interface import BATCH_PRICE_FACTOR
from paperwatch.roles.base import run_role_with_one_repair
from paperwatch.storage.batch_requests import summarize_batch_work
from paperwatch.storage.database import connect_database

DUMMY_API_KEY = "sk-ant-test-dummy-key-0000"
MODEL_ID = "claude-sonnet-5-5"
TEST_JOB_KIND = "test_tally"
ANSWER = {"answer": "monitoring"}
SONNET_PRICE = (2.0, 10.0, 0.10, 2.50)  # input, output, cache read, cache write per million tokens
FAKE_USAGE_COST = (120 * 2.0 + 40 * 10.0 + 30 * 0.10 + 10 * 2.50) / 1_000_000  # the fake server's usage, full price


@pytest.fixture
def fake_server():
    with FakeAnthropicServer(choose_final_answer=lambda request_body: json.dumps(ANSWER)) as server:
        yield server


@pytest.fixture(autouse=True)
def no_sdk_retries(monkeypatch):
    def build_without_retries(*arguments: Any, **keyword_arguments: Any) -> AnthropicBackend:
        return AnthropicBackend(*arguments, **{**keyword_arguments, "sdk_max_retries": 0})

    monkeypatch.setattr(anthropic_backend, "AnthropicBackend", build_without_retries)


def batch_app(tmp_path: Path, fake_server, *, daily_limit: float = 5.0, refusal_fallback: str = "default"):
    key_file = tmp_path / "anthropic.key"
    key_file.write_text(DUMMY_API_KEY + "\n", encoding="utf-8")
    key_file.chmod(0o600)  # the backend reads only a key file private to this account
    hosted_table = (
        f'[models.hosted]\nbackend = "anthropic"\nmodel = "{MODEL_ID}"\nbase_url = "{fake_server.base_url}"\n'
        f'api_key_file = "{key_file}"\nrefusal_fallback = "{refusal_fallback}"\nbatch = true\n\n'
        "[privacy]\nallow_hosted_models = true"
    )
    return build_in_process_app(
        tmp_path / "home",
        use_configured_model_backend=True,
        config_replacements={
            "[privacy]\nallow_hosted_models = false": hosted_table,
            "[spend]\ndaily_limit_usd = 0.0\nmonthly_limit_usd = 0.0": (
                f"[spend]\ndaily_limit_usd = {daily_limit}\nmonthly_limit_usd = 50.0"
            ),
            'reasoning_effort = "low"\nmodel = "default"\nbatch = "auto"': (
                'reasoning_effort = "low"\nmodel = "hosted"\nbatch = "auto"'  # [roles.phrase_suggester]
            ),
            "retry_delay_seconds = 600": "retry_delay_seconds = 0",
            **cutoff_far_from_now(),
        },
    )


@pytest.fixture
def waiting_jobs(monkeypatch):
    """Jobs of a test kind whose handler makes one call of the waiting test role and records the answer."""
    answers: dict[str, Any] = {}

    def handle(app, claimed_job) -> JobHandlerResult:
        result = run_role_with_one_repair(
            role_definition=WAITING_TEST_ROLE,
            role_input={"job": claimed_job.input_payload["number"]},
            model_call_settings=app.model_call_settings,
            model_registry=app.model_registry,
            connection=app.connection,
            job_id=claimed_job.job_id,
        )
        answers[claimed_job.job_id] = result.validated_output
        return JobHandlerResult(lambda connection: None, "answered")

    monkeypatch.setitem(job_handlers.JOB_HANDLERS_BY_KIND, TEST_JOB_KIND, handle)
    return answers


def run_until_idle(app) -> list[WorkCycleOutcome]:
    outcomes: list[WorkCycleOutcome] = []
    while (outcome := run_single_work_cycle(app, probe_paused_model_now=True).outcome) != WorkCycleOutcome.NO_JOB_DUE:
        outcomes.append(outcome)
        assert len(outcomes) < 100
    return outcomes


def steps(app, *, minutes_later: float = 0.0):
    return run_batch_steps(app, queue_is_idle=True, now=lambda: utc_now() + timedelta(minutes=minutes_later))


def job_statuses(app) -> dict[str, int]:
    return dict(app.connection.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status").fetchall())


def test_parked_jobs_are_submitted_as_one_batch_answered_at_half_price_and_finished(
    tmp_path, fake_server, waiting_jobs
):
    app = batch_app(tmp_path, fake_server)
    job_ids = enqueue_test_jobs(app, 3)
    assert run_until_idle(app) == [WorkCycleOutcome.JOB_WAITING_FOR_BATCH] * 3
    assert job_statuses(app) == {"waiting_for_batch": 3}
    assert fake_server.received_message_requests == []  # nothing was sent directly

    report = steps(app)
    assert report is not None and report.submitted_batches == 1 and report.submitted_requests == 3
    [creation] = fake_server.received_batch_creations
    params = creation["requests"][0]["params"]
    # The direct call's body, without the refusal fallback the batch interface does not accept.
    assert set(params) == {"model", "max_tokens", "system", "messages", "output_config"}
    assert "tools" not in params and params["model"] == MODEL_ID
    assert all(len(request["custom_id"]) <= 64 for request in creation["requests"])

    report = steps(app, minutes_later=10)  # the poll interval has passed
    assert report is not None and (report.ended_batches, report.stored_results, report.released_jobs) == (1, 3, 3)
    assert run_until_idle(app) == [WorkCycleOutcome.JOB_COMPLETED] * 3
    assert sorted(waiting_jobs) == sorted(job_ids) and all(answer == ANSWER for answer in waiting_jobs.values())
    costs = [row[0] for row in app.connection.execute("SELECT cost_usd FROM model_calls")]
    assert costs == pytest.approx([FAKE_USAGE_COST * BATCH_PRICE_FACTOR] * 3)
    assert fake_server.received_message_requests == []


def test_a_batch_answer_that_did_not_finish_is_stored_and_asked_for_once_more(tmp_path, fake_server, waiting_jobs):
    fake_server.batch_outcome_for = lambda params: (
        "succeeded" if "REPAIR REQUEST" in params["messages"][0]["content"] else "stop:schema_enforcement_failed"
    )
    app = batch_app(tmp_path, fake_server)
    enqueue_test_jobs(app, 1)
    run_until_idle(app)
    steps(app)
    report = steps(app, minutes_later=10)
    assert report is not None and report.stored_results == 1
    assert run_until_idle(app) == [WorkCycleOutcome.JOB_WAITING_FOR_BATCH]  # the repair is a batch request too
    steps(app, minutes_later=20)
    steps(app, minutes_later=30)
    assert run_until_idle(app) == [WorkCycleOutcome.JOB_COMPLETED]
    rows = app.connection.execute("SELECT outcome, cost_usd FROM model_calls ORDER BY rowid").fetchall()
    assert rows[-1]["outcome"] == "ok"
    assert {row["outcome"] for row in rows[:-1]} == {"invalid_output"}
    # The unfinished result and the repair are each billed once; reading the stored result again costs nothing.
    assert sum(row["cost_usd"] for row in rows) == pytest.approx(2 * FAKE_USAGE_COST * BATCH_PRICE_FACTOR)


def test_a_batch_is_polled_no_more_often_than_the_interval(tmp_path, fake_server, waiting_jobs):
    fake_server.hold_batches_open = True
    app = batch_app(tmp_path, fake_server)
    enqueue_test_jobs(app, 1)
    run_until_idle(app)
    steps(app)
    retrievals = lambda: sum(1 for path in fake_server.received_batch_paths if path.count("/") == 4)
    steps(app, minutes_later=1)
    assert retrievals() == 0  # within the 300 s interval
    steps(app, minutes_later=6)
    assert retrievals() == 1
    fake_server.end_open_batches()
    report = steps(app, minutes_later=12)
    assert report is not None and report.released_jobs == 1


def test_mixed_results_finish_retry_and_resend_directly(tmp_path, fake_server, waiting_jobs):
    outcomes_by_job = {"0": "succeeded", "1": "errored", "2": "refusal", "3": "canceled"}
    fake_server.batch_outcome_for = lambda params: outcomes_by_job[
        str(json.loads(params["messages"][0]["content"])["job"])
    ]
    app = batch_app(tmp_path, fake_server)
    enqueue_test_jobs(app, 4)
    run_until_idle(app)
    steps(app)
    steps(app, minutes_later=10)
    outcomes = run_until_idle(app)
    # 0 succeeded; 2 was refused in the batch and answered directly (with the fallback); 1 errored and 3 was
    # canceled: failed calls that retry at once (retry delay 0). The errored one's retry is sent directly; the
    # canceled one waits for a new batch.
    assert sorted(outcomes) == sorted(
        [WorkCycleOutcome.JOB_COMPLETED] * 3
        + [WorkCycleOutcome.JOB_RETRY_SCHEDULED] * 2
        + [WorkCycleOutcome.JOB_WAITING_FOR_BATCH]
    )
    direct_jobs = sorted(
        json.loads(body["messages"][0]["content"])["job"] for body in fake_server.received_message_requests
    )
    assert direct_jobs == [1, 2]
    assert all(body["fallbacks"] == "default" for body in fake_server.received_message_requests)
    rows = app.connection.execute("SELECT outcome, cost_usd FROM model_calls ORDER BY rowid").fetchall()
    outcomes_logged = sorted(row["outcome"] for row in rows)
    assert outcomes_logged == sorted(["ok", "batch_errored", "ok", "refused", "ok", "batch_canceled"])
    failed_costs = [row["cost_usd"] for row in rows if row["outcome"].startswith("batch_")]
    assert failed_costs == [None, None]  # errored and canceled requests are not billed

    fake_server.batch_outcome_for = lambda params: "succeeded"
    steps(app, minutes_later=20)
    steps(app, minutes_later=30)
    assert run_until_idle(app) == [WorkCycleOutcome.JOB_COMPLETED]
    assert job_statuses(app) == {"done": 4}
    sequences = app.connection.execute("SELECT sequence_number FROM batch_requests ORDER BY sequence_number")
    assert [row[0] for row in sequences] == [1, 1, 1, 1, 2]  # only the canceled call got a new batch request


def test_an_expired_batch_counts_as_a_failed_call(tmp_path, fake_server, waiting_jobs):
    fake_server.hold_batches_open = True
    app = batch_app(tmp_path, fake_server)
    enqueue_test_jobs(app, 2)
    run_until_idle(app)
    steps(app)
    fake_server.expire_open_batches()
    report = steps(app, minutes_later=10)
    assert report is not None and report.released_jobs == 2
    assert sorted(run_until_idle(app)) == sorted(
        [WorkCycleOutcome.JOB_RETRY_SCHEDULED] * 2 + [WorkCycleOutcome.JOB_COMPLETED] * 2
    )
    assert len(fake_server.received_message_requests) == 2  # the retries were sent directly
    assert app.connection.execute("SELECT COUNT(*) FROM batch_requests").fetchone()[0] == 2
    outcomes = sorted(row[0] for row in app.connection.execute("SELECT outcome FROM model_calls"))
    assert outcomes == ["batch_expired", "batch_expired", "ok", "ok"]


def test_a_crash_before_the_batch_was_created_resubmits_after_reconciling(tmp_path, fake_server, waiting_jobs):
    fake_server.scripted_batch_create_outcomes = ["drop_before_create"]
    app = batch_app(tmp_path, fake_server)
    enqueue_test_jobs(app, 2)
    run_until_idle(app)
    report = steps(app)
    assert report is not None and report.problems and fake_server.batches == {}
    assert [batch.status for batch in summarize_batch_work(app.connection).open_batches] == ["submitting"]
    steps(app, minutes_later=1)  # too early to reconcile: nothing is submitted twice
    assert fake_server.received_batch_creations == []

    report = steps(app, minutes_later=RECONCILE_AFTER.total_seconds() / 60 + 1)
    assert report is not None and report.submitted_batches == 1  # abandoned, then submitted again
    assert len(fake_server.batches) == 1
    steps(app, minutes_later=30)
    assert run_until_idle(app) == [WorkCycleOutcome.JOB_COMPLETED] * 2


def test_a_crash_after_the_batch_was_created_adopts_it_instead_of_submitting_twice(tmp_path, fake_server, waiting_jobs):
    fake_server.scripted_batch_create_outcomes = ["drop_after_create"]
    app = batch_app(tmp_path, fake_server)
    enqueue_test_jobs(app, 2)
    run_until_idle(app)
    steps(app)
    assert len(fake_server.batches) == 1  # created, but its id never reached paperwatch
    report = steps(app, minutes_later=RECONCILE_AFTER.total_seconds() / 60 + 1)
    assert report is not None and report.submitted_batches == 0
    assert len(fake_server.received_batch_creations) == 1  # adopted, not submitted again
    steps(app, minutes_later=30)
    assert run_until_idle(app) == [WorkCycleOutcome.JOB_COMPLETED] * 2
    assert len(fake_server.received_batch_creations) == 1


def test_a_crash_after_recording_the_intent_is_reconciled_on_restart(tmp_path, fake_server, waiting_jobs, monkeypatch):
    app = batch_app(tmp_path, fake_server)
    enqueue_test_jobs(app, 1)
    run_until_idle(app)

    def crash(*arguments: Any) -> None:
        raise SystemExit("the worker died right after the batch was created")

    monkeypatch.setattr(batch_steps, "record_submission_created", crash)
    with pytest.raises(SystemExit):
        steps(app)
    monkeypatch.undo()
    app.connection.rollback() if app.connection.in_transaction else None
    report = steps(app, minutes_later=RECONCILE_AFTER.total_seconds() / 60 + 1)
    assert report is not None and report.submitted_batches == 0
    assert len(fake_server.received_batch_creations) == 1


def test_two_threads_running_the_steps_at_once_submit_once(tmp_path, fake_server, waiting_jobs, monkeypatch):
    app = batch_app(tmp_path, fake_server)
    enqueue_test_jobs(app, 2)
    run_until_idle(app)
    inside_submission = threading.Event()
    release_submission = threading.Event()
    real_submit = AnthropicBackend.submit_batch

    def slow_submit(self, requests):
        inside_submission.set()
        assert release_submission.wait(20)
        return real_submit(self, requests)

    def steps_on_own_connection() -> None:
        thread_app = dataclasses.replace(app, connection=connect_database(app.config.database_path))
        try:
            steps(thread_app)
        finally:
            thread_app.connection.close()

    monkeypatch.setattr(AnthropicBackend, "submit_batch", slow_submit)
    first = threading.Thread(target=steps_on_own_connection)
    first.start()
    assert inside_submission.wait(20)
    assert steps(app) is None  # the other thread holds the steps
    release_submission.set()
    first.join(20)
    assert len(fake_server.received_batch_creations) == 1


def test_batches_are_submitted_only_within_the_spend_limit(tmp_path, fake_server, waiting_jobs):
    # Each request is estimated at its prompt plus 4096 output tokens at $10 per million, halved: about $0.02.
    app = batch_app(tmp_path, fake_server, daily_limit=0.05)
    enqueue_test_jobs(app, 4)
    run_until_idle(app)
    report = steps(app)
    assert report is not None and report.submitted_requests == 2 and report.requests_held_by_spend_limit == 2
    estimated = app.connection.execute(
        "SELECT SUM(estimated_max_cost_usd) FROM batch_requests WHERE status = 'submitted'"
    ).fetchone()[0]
    assert estimated <= 0.05
    # The results arrive at their real (much lower) cost, which leaves room for the rest at once.
    report = steps(app, minutes_later=10)
    assert report is not None and report.stored_results == 2 and report.submitted_requests == 2
    steps(app, minutes_later=30)
    run_until_idle(app)
    assert job_statuses(app) == {"done": 4}
    total_cost = app.connection.execute("SELECT SUM(cost_usd) FROM model_calls").fetchone()[0]
    assert total_cost <= 0.05


def test_the_worker_loop_submits_polls_and_finishes_parked_jobs(tmp_path, fake_server, waiting_jobs, monkeypatch):
    app = batch_app(tmp_path, fake_server)
    app.config = dataclasses.replace(
        app.config,
        batch=dataclasses.replace(app.config.batch, poll_interval_seconds=10, gather_seconds=7200),
        worker=dataclasses.replace(app.config.worker, idle_poll_seconds=1),
    )
    # Every poll is due at once; requests are gathered until no job is due.
    monkeypatch.setattr(batch_steps, "utc_now", lambda: utc_now() + timedelta(hours=1))
    enqueue_test_jobs(app, 3)
    reports = run_loop_until(
        app, 1, lambda reports: sum(r.outcome == WorkCycleOutcome.JOB_COMPLETED for r in reports) == 3
    )
    assert job_statuses(app) == {"done": 3}
    assert len(fake_server.received_batch_creations) == 1
    assert [r.outcome for r in reports].count(WorkCycleOutcome.JOB_WAITING_FOR_BATCH) == 3


def test_a_batch_the_provider_no_longer_has_fails_its_requests_instead_of_polling_forever(
    tmp_path, fake_server, waiting_jobs
):
    fake_server.hold_batches_open = True
    app = batch_app(tmp_path, fake_server)
    enqueue_test_jobs(app, 1)
    run_until_idle(app)
    steps(app)
    fake_server.batches.clear()  # past the provider's retention
    report = steps(app, minutes_later=10)
    assert report is not None and report.ended_batches == 1 and report.released_jobs == 1
    assert run_until_idle(app) == [WorkCycleOutcome.JOB_RETRY_SCHEDULED, WorkCycleOutcome.JOB_COMPLETED]
    assert len(fake_server.received_message_requests) == 1


def test_a_direct_retry_the_api_rejects_fails_the_job_through_the_normal_path(tmp_path, fake_server, waiting_jobs):
    fake_server.batch_outcome_for = lambda params: "errored"
    fake_server.scripted_outcomes = ["400", "400", "400"]
    app = batch_app(tmp_path, fake_server)
    enqueue_test_jobs(app, 1)
    run_until_idle(app)
    steps(app)
    steps(app, minutes_later=10)
    outcomes = run_until_idle(app)
    # The batch failure used the first attempt; the direct retries are rejected at once until the attempts run out.
    assert outcomes == [WorkCycleOutcome.JOB_RETRY_SCHEDULED] * 2 + [WorkCycleOutcome.JOB_FAILED_PERMANENTLY]
    assert len(fake_server.received_message_requests) == 2
    assert app.connection.execute("SELECT COUNT(*) FROM batch_requests").fetchone()[0] == 1
    last_error = app.connection.execute("SELECT last_error FROM jobs").fetchone()[0]
    assert "rejected" in last_error and "400" in last_error
    outcomes_logged = [row[0] for row in app.connection.execute("SELECT outcome FROM model_calls ORDER BY rowid")]
    assert outcomes_logged == ["batch_errored", "rejected", "rejected"]
