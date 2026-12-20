"""No job stays parked once its model no longer uses the batch route: requests never sent are discarded and their
jobs make the calls directly, while a batch already sent is still collected and its results are used."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

from test_batch_parking import DirectlyAnsweredBatchBackend, batch_model_app, cycle
from test_concurrent_work import HOSTED_PRICE
from test_evidence_reading import add_paper

from paperwatch.app.worker.batch_steps import run_batch_steps
from paperwatch.app.worker.work_cycle import WorkCycleOutcome
from paperwatch.config import ModelSettings
from paperwatch.models.batch_interface import BATCH_PRICE_FACTOR, ProviderBatch, ProviderBatchResult
from paperwatch.models.registry import ModelRegistry, RegisteredModel
from paperwatch.storage.batch_requests import (
    record_submission_created,
    record_submission_intent,
    select_pending_requests,
)


class ProviderThatFinishedTheBatch(DirectlyAnsweredBatchBackend):
    """The provider ended the submitted batch: every request is answered by the fake at the batch price."""

    submitted_requests: list[tuple[str, str]]

    def retrieve_batch(self, provider_batch_id):
        now = datetime.now(UTC)
        return ProviderBatch(provider_batch_id, "ended", now, now + timedelta(days=1), len(self.submitted_requests))

    def fetch_batch_results(self, provider_batch_id):
        for request_id, request_json in self.submitted_requests:
            response = self.fake.complete(self.requests_by_body[request_json])
            cost = HOSTED_PRICE.cost_usd(response.usage) * BATCH_PRICE_FACTOR
            stored = {"text": response.final_answer_text, "stop": "complete", "input": 1000, "output": 500}
            yield ProviderBatchResult(request_id, "succeeded", json.dumps({**stored, "cost": cost}), None, cost)


def turn_the_batch_route_off(app, backend) -> None:
    app.model_registry = ModelRegistry(
        {"default": RegisteredModel("default", ModelSettings(backend="fake", batch=False), backend)}, {}
    )


def test_parked_jobs_go_back_to_the_queue_and_call_directly_once_no_model_uses_the_batch_route(tmp_path):
    app, backend = batch_model_app(tmp_path / "home")
    add_paper(app, "2611.00010v1", "Short paper (synthetic)")
    assert cycle(app) == WorkCycleOutcome.JOB_WAITING_FOR_BATCH
    turn_the_batch_route_off(app, backend)

    report = run_batch_steps(app, queue_is_idle=True)
    assert report is not None and report.released_jobs == 1
    assert app.connection.execute("SELECT COUNT(*) FROM batch_requests").fetchone()[0] == 0  # never sent: discarded
    assert cycle(app) == WorkCycleOutcome.JOB_COMPLETED
    assert backend.direct_calls > 0
    assert run_batch_steps(app, queue_is_idle=True) is None  # nothing waits for a batch any more


def test_a_batch_already_sent_is_still_collected_after_the_batch_route_is_turned_off(tmp_path):
    app, _ = batch_model_app(tmp_path / "home")
    backend = ProviderThatFinishedTheBatch(app.model_registry.default_model.backend.fake)
    app.model_registry = ModelRegistry(
        {"default": RegisteredModel("default", ModelSettings(backend="fake", batch=True), backend)}, {}
    )
    add_paper(app, "2611.00011v1", "Short paper (synthetic)")
    assert cycle(app) == WorkCycleOutcome.JOB_WAITING_FOR_BATCH
    pending = select_pending_requests(app.connection, "default", max_requests=100, max_total_characters=10**9)
    backend.submitted_requests = [(request.request_id, request.request_json) for request in pending]
    submission_id = record_submission_intent(app.connection, "default", [request.request_id for request in pending])
    record_submission_created(
        app.connection, submission_id, "msgbatch_sent", datetime.now(UTC) - timedelta(hours=1), datetime.now(UTC)
    )
    turn_the_batch_route_off(app, backend)

    report = run_batch_steps(app, queue_is_idle=True)
    assert report is not None and report.ended_batches == 1 and report.released_jobs == 1
    assert cycle(app) == WorkCycleOutcome.JOB_COMPLETED
    batch_answered_calls = app.connection.execute(
        "SELECT COUNT(*) FROM model_calls WHERE batch_request_id IS NOT NULL AND outcome = 'ok'"
    ).fetchone()[0]
    assert batch_answered_calls == len(pending) >= 1  # the sent requests' results were used, not called again


def test_a_batch_of_a_model_that_is_no_longer_configured_is_given_up_and_counted_as_possibly_paid(tmp_path):
    app, backend = batch_model_app(tmp_path / "home")
    add_paper(app, "2611.00012v1", "Short paper (synthetic)")
    assert cycle(app) == WorkCycleOutcome.JOB_WAITING_FOR_BATCH
    pending = select_pending_requests(app.connection, "default", max_requests=100, max_total_characters=10**9)
    submission_id = record_submission_intent(app.connection, "default", [request.request_id for request in pending])
    record_submission_created(app.connection, submission_id, "msgbatch_lost", datetime.now(UTC), datetime.now(UTC))
    app.model_registry = ModelRegistry(
        {"default": RegisteredModel("default", ModelSettings(backend="fake"), backend.fake)}, {}
    )  # the batch-capable model was replaced by one without a batch interface

    report = run_batch_steps(app, queue_is_idle=True)
    assert report is not None and report.released_jobs == 0 and not report.problems  # it may come back: wait
    app.connection.execute("UPDATE model_batches SET intended_at = '2000-01-01T00:00:00Z'")
    report = run_batch_steps(app, queue_is_idle=True)
    assert report is not None and report.released_jobs == 1
    assert "cannot be collected" in report.problems[0]
    batch_row = app.connection.execute("SELECT status, possibly_paid_usd FROM model_batches").fetchone()
    assert batch_row["status"] == "abandoned" and batch_row["possibly_paid_usd"] > 0
    assert cycle(app) == WorkCycleOutcome.JOB_COMPLETED
