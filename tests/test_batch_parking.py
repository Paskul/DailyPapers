"""Parking a job whose calls wait for a batch, and resuming it with the stored results (inserted directly here; the
submitter and poller against the fake API are tested in test_batch_route.py)."""

from __future__ import annotations

import dataclasses
import json
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from conftest import build_in_process_app
from test_concurrent_work import GENEROUS_SPEND_LIMITS, HOSTED_PRICE, fake_with_slots
from test_evidence_reading import SMALL_READING_LIMITS, add_paper, drain, synthetic_full_text

from paperwatch.app.worker.work_cycle import WorkCycleOutcome, run_single_work_cycle
from paperwatch.config import BATCH_NEVER, ModelSettings
from paperwatch.core.batch_wait import JobWaitsForBatch
from paperwatch.core.errors import ModelBatchRequestFailed
from paperwatch.models.batch_interface import BATCH_PRICE_FACTOR
from paperwatch.models.registry import ModelRegistry, RegisteredModel
from paperwatch.models.types import CallCost, StopReason, StructuredResponse, TokenUsage
from paperwatch.roles.base import RoleDefinition, run_role_with_one_repair
from paperwatch.roles.batch_route import BatchCallSettings, call_may_wait_for_batch, next_report_cutoff_after
from paperwatch.storage.batch_requests import (
    BatchRequestStatus,
    BatchResultToStore,
    add_pending_batch_request,
    first_batch_request_created_at,
    record_submission_created,
    record_submission_intent,
    release_jobs_with_answered_batch_requests,
    select_pending_requests,
    store_submission_results,
)
from paperwatch.storage.promotions import promote_paper_directly_and_queue_review

BATCH_USAGE = TokenUsage(input_tokens=1000, output_tokens=500)


def cutoff_far_from_now() -> dict[str, str]:
    """A report cut-off about 12 hours away, so the deadline rule lets every call wait whenever the test runs."""
    far_moment = datetime.now(ZoneInfo("America/New_York")) + timedelta(hours=12)
    return {'publish_time = "07:00"': f'publish_time = "{far_moment:%H:%M}"'}


READ_IN_SECTIONS = {
    **SMALL_READING_LIMITS,
    **GENEROUS_SPEND_LIMITS,
    "single_pass_max_characters = 0": "single_pass_max_characters = 1500",
}


class DirectlyAnsweredBatchBackend:
    """A hosted fake with a batch interface whose results a test stores itself. `complete` is the direct call."""

    def __init__(self, fake, *, refuse_direct_calls: bool = False) -> None:
        self.fake = fake
        self.refuse_direct_calls = refuse_direct_calls
        self.requests_by_body: dict[str, object] = {}
        self.direct_calls = 0

    def describe(self):
        return self.fake.describe()

    def capabilities(self):
        return self.fake.capabilities()

    def check_health(self) -> None:
        return None

    def diagnose(self):
        return []

    def complete(self, request):
        self.direct_calls += 1
        if self.refuse_direct_calls:
            return StructuredResponse("", "", StopReason.REFUSAL, BATCH_USAGE, "fake", "test", 0.0, "cyber")
        return self.fake.complete(request)

    def batch_request_body(self, request):
        body = {"system": request.system_prompt, "user": request.user_message, "max_tokens": request.max_output_tokens}
        self.requests_by_body[json.dumps(body, ensure_ascii=False, sort_keys=True)] = request
        return body

    def response_from_batch_result(self, result_json):
        stored = json.loads(result_json)
        return StructuredResponse(
            final_answer_text=stored["text"],
            reasoning_text="",
            stop=StopReason(stored["stop"]),
            usage=TokenUsage(stored["input"], stored["output"]),
            model_identity="fake-batch",
            backend_build="test",
            duration_seconds=0.0,
            refusal_category=stored.get("category"),
            cost=CallCost(stored["cost"]),
        )

    def submit_batch(self, requests):
        raise NotImplementedError

    def retrieve_batch(self, provider_batch_id):
        raise NotImplementedError

    def fetch_batch_results(self, provider_batch_id):
        raise NotImplementedError

    def list_batches_created_since(self, moment):
        raise NotImplementedError


def batch_model_app(tmp_path, *, refuse_direct_calls=False, answers=None, config_replacements=READ_IN_SECTIONS):
    app = build_in_process_app(tmp_path, config_replacements={**config_replacements, **cutoff_far_from_now()})
    backend = DirectlyAnsweredBatchBackend(
        fake_with_slots(1, hosted=True, answers=answers or {"phrase_suggester": VALID_ANSWER}, usage=BATCH_USAGE),
        refuse_direct_calls=refuse_direct_calls,
    )
    app.model_registry = ModelRegistry(
        {"default": RegisteredModel("default", ModelSettings(backend="fake", batch=True), backend)}, {}
    )
    return app, backend


def answer_waiting_requests(app, backend, outcome_for=lambda request: "succeeded") -> int:
    """Play the provider: submit every pending request, answer it with the fake, and store the results."""
    pending = select_pending_requests(app.connection, "default", max_requests=1000, max_total_characters=10**9)
    submission_id = record_submission_intent(app.connection, "default", [request.request_id for request in pending])
    now = datetime.now(UTC)
    record_submission_created(app.connection, submission_id, f"msgbatch_{submission_id}", now, now + timedelta(days=1))
    results = []
    for request in pending:
        structured_request = backend.requests_by_body[request.request_json]
        outcome = outcome_for(structured_request)
        if outcome in ("errored", "expired"):
            results.append(BatchResultToStore(request.request_id, BatchRequestStatus(outcome), None, outcome, None))
            continue
        response = backend.fake.complete(structured_request)
        cost = HOSTED_PRICE.cost_usd(response.usage) * BATCH_PRICE_FACTOR
        stored = {
            "text": "" if outcome == "refusal" else response.final_answer_text,
            "stop": "refusal" if outcome == "refusal" else "complete",
            "category": "cyber" if outcome == "refusal" else None,
            "input": response.usage.input_tokens,
            "output": response.usage.output_tokens,
            "cost": cost,
        }
        results.append(
            BatchResultToStore(request.request_id, BatchRequestStatus.SUCCEEDED, json.dumps(stored), None, cost)
        )
    store_submission_results(app.connection, submission_id, results, missing_reason="no result")
    release_jobs_with_answered_batch_requests(app.connection)
    return len(pending)


def cycle(app) -> WorkCycleOutcome:
    return run_single_work_cycle(app, probe_paused_model_now=True).outcome


def review_stage_results(app) -> list[str]:
    return sorted(row[0] for row in app.connection.execute("SELECT result_json FROM review_stage_results"))


def test_a_reading_waits_for_each_batch_and_ends_exactly_like_the_direct_reading(tmp_path):
    direct_app = build_in_process_app(
        tmp_path / "direct", config_replacements=READ_IN_SECTIONS, model_client=fake_with_slots(1, hosted=True)
    )
    add_paper(direct_app, "2611.00009v1", "Long paper (synthetic)", extracted_text=synthetic_full_text())
    assert cycle(direct_app) == WorkCycleOutcome.JOB_COMPLETED

    app, backend = batch_model_app(tmp_path / "batch")
    paper_id = add_paper(app, "2611.00009v1", "Long paper (synthetic)", extracted_text=synthetic_full_text())
    assert cycle(app) == WorkCycleOutcome.JOB_WAITING_FOR_BATCH
    job_row = app.connection.execute("SELECT status, attempts, lease_token FROM jobs").fetchone()
    assert tuple(job_row) == ("waiting_for_batch", 0, None)
    assert app.connection.execute("SELECT status FROM papers WHERE paper_id = ?", (paper_id,)).fetchone()[0] == "queued"
    assert cycle(app) == WorkCycleOutcome.NO_JOB_DUE  # a parked job is not due

    answered_per_stage = []
    while (answered := answer_waiting_requests(app, backend)) > 0:
        answered_per_stage.append(answered)
        outcome = cycle(app)
        if outcome == WorkCycleOutcome.JOB_COMPLETED:
            break
        assert outcome == WorkCycleOutcome.JOB_WAITING_FOR_BATCH
    assert answered_per_stage[0] >= 3  # every section waited in the first batch
    assert answered_per_stage[1:] == [1, 1]  # then the synthesis, then the topic assessment
    assert backend.direct_calls == 0
    assert review_stage_results(app) == review_stage_results(direct_app)

    calls = app.connection.execute("SELECT role_name, outcome, cost_usd, batch_request_id FROM model_calls").fetchall()
    batch_price = HOSTED_PRICE.cost_usd(BATCH_USAGE) * BATCH_PRICE_FACTOR
    assert calls and all(call["outcome"] == "ok" and call["batch_request_id"] for call in calls)
    assert all(call["cost_usd"] == pytest.approx(batch_price) for call in calls)
    assert app.connection.execute("SELECT COUNT(*) FROM batch_requests WHERE consumed_at IS NULL").fetchone()[0] == 0


WAITING_TEST_ROLE = RoleDefinition(
    role_name="phrase_suggester",  # its limits; the definition is this test's own
    prompt_version="batch-test-1",
    system_prompt="Answer with one word.",
    output_schema={
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": False,
    },
    render_user_message=lambda role_input: json.dumps(role_input, sort_keys=True),
    calls_can_wait=True,
)
VALID_ANSWER = json.dumps({"answer": "monitoring"})


def run_waiting_role(app, *, model_call_settings=None, job_id="job_phrases"):
    """The role call as a job's handler makes it; a wait parks the job as the worker would."""
    try:
        return run_role_with_one_repair(
            role_definition=WAITING_TEST_ROLE,
            role_input={"question": "one word for watching deployed models"},
            model_call_settings=model_call_settings or app.model_call_settings,
            model_registry=app.model_registry,
            connection=app.connection,
            job_id=job_id,
        )
    except JobWaitsForBatch:
        app.connection.execute("UPDATE jobs SET status = 'waiting_for_batch' WHERE job_id = ?", (job_id,))
        raise


def insert_job(app, job_id="job_phrases") -> None:
    app.connection.execute(
        """INSERT INTO jobs (job_id, job_key, kind, input_version, priority, within_class_order_primary,
               within_class_order_secondary, status, max_attempts, due_at, created_at, updated_at)
           VALUES (?, ?, 'suggest_phrases', '1', 3, 0, 0, 'waiting_for_batch', 3, '2026-01-01T00:00:00Z',
                   '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')""",
        (job_id, job_id),
    )


def test_an_invalid_batch_answer_is_repaired_through_a_batch_of_its_own(tmp_path):
    app, backend = batch_model_app(
        tmp_path, answers={"phrase_suggester": ["not json", VALID_ANSWER]}, config_replacements=GENEROUS_SPEND_LIMITS
    )
    insert_job(app)
    with pytest.raises(JobWaitsForBatch):
        run_waiting_role(app)
    assert answer_waiting_requests(app, backend) == 1
    with pytest.raises(JobWaitsForBatch):  # the first answer is invalid: the repair waits for a batch too
        run_waiting_role(app)
    assert answer_waiting_requests(app, backend) == 1
    result = run_waiting_role(app)
    assert result.validated_output == {"answer": "monitoring"}
    outcomes = [row[0] for row in app.connection.execute("SELECT outcome FROM model_calls ORDER BY rowid")]
    assert outcomes == ["invalid_output", "invalid_output", "ok"]  # the stored first answer is checked again
    assert backend.direct_calls == 0


def test_an_errored_batch_request_is_a_failed_call_and_its_retry_is_sent_directly(tmp_path):
    app, backend = batch_model_app(tmp_path, config_replacements=GENEROUS_SPEND_LIMITS)
    insert_job(app)
    with pytest.raises(JobWaitsForBatch):
        run_waiting_role(app)
    answer_waiting_requests(app, backend, outcome_for=lambda request: "errored")
    with pytest.raises(ModelBatchRequestFailed):
        run_waiting_role(app)
    assert run_waiting_role(app).validated_output == {"answer": "monitoring"}  # the retry, sent directly
    assert backend.direct_calls == 1
    assert app.connection.execute("SELECT COUNT(*) FROM batch_requests").fetchone()[0] == 1  # no new request
    outcomes = [
        tuple(row) for row in app.connection.execute("SELECT outcome, cost_usd FROM model_calls ORDER BY rowid")
    ]
    assert outcomes[0] == ("batch_errored", None) and outcomes[1][0] == "ok"


def test_a_refused_batch_answer_is_sent_again_directly_and_only_that_answer_decides(tmp_path):
    app, backend = batch_model_app(tmp_path, config_replacements=GENEROUS_SPEND_LIMITS)
    insert_job(app)
    with pytest.raises(JobWaitsForBatch):
        run_waiting_role(app)
    answer_waiting_requests(app, backend, outcome_for=lambda request: "refusal")
    result = run_waiting_role(app)
    assert result.validated_output and backend.direct_calls == 1
    outcomes = [row[0] for row in app.connection.execute("SELECT outcome FROM model_calls ORDER BY rowid")]
    assert outcomes == ["refused", "ok"]


def test_a_batch_refusal_whose_direct_resend_is_refused_too_fails_the_job_once(tmp_path):
    app, backend = batch_model_app(tmp_path, refuse_direct_calls=True)
    add_paper(app, "2611.00010v1", "Refused paper (synthetic)", extracted_text=synthetic_full_text())
    assert cycle(app) == WorkCycleOutcome.JOB_WAITING_FOR_BATCH
    answer_waiting_requests(app, backend, outcome_for=lambda request: "refusal")
    report = run_single_work_cycle(app, probe_paused_model_now=True)
    assert report.outcome == WorkCycleOutcome.JOB_FAILED_PERMANENTLY
    assert "declined by the model (cyber)" in report.message


def test_a_role_set_to_never_and_work_now_send_directly(tmp_path):
    app, backend = batch_model_app(tmp_path, config_replacements=GENEROUS_SPEND_LIMITS)
    insert_job(app)
    settings = app.model_call_settings
    never_limits = dict(settings.role_limits)
    never_limits["phrase_suggester"] = dataclasses.replace(never_limits["phrase_suggester"], batch=BATCH_NEVER)
    run_waiting_role(app, model_call_settings=dataclasses.replace(settings, role_limits=never_limits))
    assert backend.direct_calls == 1

    assert settings.batch_calls is not None
    directly = dataclasses.replace(settings, batch_calls=dataclasses.replace(settings.batch_calls, allowed=False))
    run_waiting_role(app, model_call_settings=directly)
    assert backend.direct_calls == 2
    assert app.connection.execute("SELECT COUNT(*) FROM batch_requests").fetchone()[0] == 0


def test_the_deadline_rule_sends_a_call_directly_when_a_typical_batch_would_miss_the_cutoff():
    cutoff = next_report_cutoff_after(datetime(2026, 12, 18, 5, 0, tzinfo=UTC), "07:00", "UTC")
    assert cutoff == datetime(2026, 12, 18, 7, 0, tzinfo=UTC)
    assert next_report_cutoff_after(cutoff, "07:00", "UTC") == cutoff + timedelta(days=1)
    hour = timedelta(hours=1)
    assert call_may_wait_for_batch(datetime(2026, 12, 18, 5, 59, tzinfo=UTC), cutoff, hour)
    assert call_may_wait_for_batch(datetime(2026, 12, 18, 6, 0, tzinfo=UTC), cutoff, hour)
    assert not call_may_wait_for_batch(datetime(2026, 12, 18, 6, 1, tzinfo=UTC), cutoff, hour)
    # In the report timezone: 07:00 in Berlin is 06:00 UTC in winter.
    berlin_cutoff = next_report_cutoff_after(datetime(2026, 12, 18, 5, 0, tzinfo=UTC), "07:00", "Europe/Berlin")
    assert berlin_cutoff == datetime(2026, 12, 18, 6, 0, tzinfo=UTC)


def test_close_to_the_cutoff_a_reading_is_sent_directly(tmp_path, monkeypatch):
    app, backend = batch_model_app(tmp_path)
    from paperwatch.roles import batch_route

    monkeypatch.setattr(batch_route, "call_may_wait_for_batch", lambda now, cutoff, duration: False)
    add_paper(app, "2611.00011v1", "Late paper (synthetic)", extracted_text=synthetic_full_text())
    assert cycle(app) == WorkCycleOutcome.JOB_COMPLETED
    assert backend.direct_calls > 0
    assert app.connection.execute("SELECT COUNT(*) FROM batch_requests").fetchone()[0] == 0


def test_batch_call_settings_come_from_the_batch_and_report_sections(tmp_path):
    app = build_in_process_app(tmp_path)
    batch_calls = app.model_call_settings.batch_calls
    assert isinstance(batch_calls, BatchCallSettings)
    assert batch_calls.typical_duration == timedelta(minutes=app.config.batch.typical_duration_minutes)
    assert batch_calls.report_publish_time == app.config.report.publish_time


def test_a_job_that_waited_for_a_batch_compares_only_with_readings_from_before_its_first_request(tmp_path):
    # Otherwise a reading finished during the wait changes the assessor's request, and the answer paid for is lost.
    app = build_in_process_app(tmp_path / "home", config_replacements=SMALL_READING_LIMITS)
    first_paper_id = add_paper(app, "2611.00005v1", "First paper (synthetic)", queue_now=False)
    add_paper(app, "2611.00006v1", "Second paper (synthetic)")
    [second_job_id] = [row[0] for row in app.connection.execute("SELECT job_id FROM jobs")]
    with app.connection:
        add_pending_batch_request(
            app.connection,
            job_id=second_job_id,
            model_name="local",
            role_name="section_reader",
            request_json="{}",
            sequence_number=1,
            estimated_max_cost_usd=0.0,
        )
        app.connection.execute("UPDATE batch_requests SET status = 'succeeded', created_at = '2000-01-01T00:00:00Z'")
    assert promote_paper_directly_and_queue_review(app.connection, first_paper_id, max_attempts=3)
    app.connection.execute("UPDATE jobs SET due_at = '2100-01-01T00:00:00Z' WHERE job_id = ?", (second_job_id,))
    drain(app)  # the first paper is read
    app.connection.execute("UPDATE jobs SET due_at = '2000-01-01T00:00:00Z' WHERE job_id = ?", (second_job_id,))
    drain(app)
    assessor_inputs = [request.role_input for request in app.model_backend.requests_for_role("topic_assessor")]
    assert len(assessor_inputs) == 2
    assert assessor_inputs[1]["topics"][0]["review_anchors"] == []  # the first reading came after the request
    assert first_batch_request_created_at(app.connection, second_job_id) == "2000-01-01T00:00:00Z"
    app.close()
