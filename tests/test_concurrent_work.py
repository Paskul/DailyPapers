"""Several jobs at once: claims stay atomic, no job is lost or done twice, a model never runs more jobs than it has
inference slots, a stop request returns running jobs to the queue uncharged, the spend limit is overshot by at most
the calls in flight, and a reading's sections read side by side give exactly the sequential result.

Concurrency is forced with barriers and events, never with sleeps: every test fails rather than hangs (each wait
has a timeout) if the expected overlap does not happen.
"""

from __future__ import annotations

import dataclasses
import json
import threading

import pytest
from conftest import build_in_process_app
from test_evidence_reading import SMALL_READING_LIMITS, add_paper, synthetic_full_text

from paperwatch.app.context import extracted_text_settings, reading_capacity
from paperwatch.app.worker import job_handlers
from paperwatch.app.worker.job_admission import JobAdmission
from paperwatch.app.worker.job_handlers import JobHandlerResult
from paperwatch.app.worker.loop import run_worker_loop
from paperwatch.app.worker.work_cycle import WorkCycleOutcome
from paperwatch.config import ModelSettings
from paperwatch.core.errors import SpendLimitReached
from paperwatch.core.worker_stop import request_worker_stop, reset_worker_stop_request
from paperwatch.models.fake_client import FAKE_CAPABILITIES
from paperwatch.models.registry import ModelRegistry, RegisteredModel
from paperwatch.models.types import ModelPrice, TokenUsage
from paperwatch.pipeline.reading.reading_pipeline import read_paper
from paperwatch.pipeline.reading.review_packet import build_review_packet
from paperwatch.roles.base import run_role_once
from paperwatch.roles.fake_answers import build_fake_model_client, build_fake_section_notes
from paperwatch.roles.healthcheck import HEALTHCHECK_EXPECTED_FINAL_ANSWER, HEALTHCHECK_ROLE
from paperwatch.storage.database import connect_database
from paperwatch.storage.dispatch_order import dispatch_order_for_older_paper
from paperwatch.storage.jobs import claim_next_due_job, enqueue_job_if_absent
from paperwatch.storage.reading_queue import select_reading_input

TEST_JOB_KIND = "test_tally"
WAIT_SECONDS = 20  # every barrier and event wait: a test fails instead of hanging
HOSTED_PRICE = ModelPrice(2.0, 10.0, 0.1, 2.5)
NO_USAGE = TokenUsage(0, 0)
# Hosted fakes cost nothing per call unless a test sets a usage, but a hosted call needs a spend limit above zero.
GENEROUS_SPEND_LIMITS = {
    "daily_limit_usd = 0.0": "daily_limit_usd = 100.0",
    "monthly_limit_usd = 0.0": "monthly_limit_usd = 100.0",
}


def fake_with_slots(slot_count: int, *, hosted: bool = False, answers=None, usage=NO_USAGE):
    """A fake model with `slot_count` inference slots. Only a hosted model has more than one slot file."""
    return build_fake_model_client(
        {HEALTHCHECK_ROLE.role_name: HEALTHCHECK_EXPECTED_FINAL_ANSWER, **(answers or {})},
        capabilities=dataclasses.replace(
            FAKE_CAPABILITIES,
            max_concurrent_requests=slot_count,
            hosted=hosted,
            price=HOSTED_PRICE if hosted else None,
        ),
        usage_per_call=usage,
    )


def single_model_registry(backend) -> ModelRegistry:
    return ModelRegistry({"default": RegisteredModel("default", ModelSettings(backend="fake"), backend)}, {})


def enqueue_test_jobs(app, count: int) -> list[str]:
    for number in range(count):
        enqueue_job_if_absent(
            app.connection,
            job_key=f"{TEST_JOB_KIND}:{number:03d}",
            kind=TEST_JOB_KIND,
            paper_id=None,
            input_version="1",
            input_payload={"number": number},
            dispatch_order=dispatch_order_for_older_paper(50.0),
            max_attempts=3,
        )
    return [row[0] for row in app.connection.execute("SELECT job_id FROM jobs WHERE kind = ?", (TEST_JOB_KIND,))]


def run_loop_until(app, concurrency: int, is_finished) -> list:
    """Run the real worker loop; stop it from the report callback once `is_finished(reports)` holds."""
    reports = []

    def on_cycle_report(report) -> None:
        reports.append(report)
        if is_finished(reports):
            request_worker_stop()

    run_worker_loop(app, on_started=lambda: None, on_cycle_report=on_cycle_report, concurrency=concurrency)
    reset_worker_stop_request()
    return reports


# --------------------------------------------------------------------------------------------------------------------
# Claims, lost and doubled jobs
# --------------------------------------------------------------------------------------------------------------------


def test_simultaneous_claims_from_separate_connections_never_take_the_same_job(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    enqueue_test_jobs(app, 4)
    claimer_count = 8
    start_together = threading.Barrier(claimer_count, timeout=WAIT_SECONDS)
    claimed: list[str | None] = []
    claimed_lock = threading.Lock()

    def claim_once() -> None:
        connection = connect_database(app.config.database_path)
        try:
            start_together.wait()
            job = claim_next_due_job(connection, lease_duration_seconds=60)
            with claimed_lock:
                claimed.append(job.job_id if job else None)
        finally:
            connection.close()

    claimers = [threading.Thread(target=claim_once) for _ in range(claimer_count)]
    for claimer in claimers:
        claimer.start()
    for claimer in claimers:
        claimer.join(WAIT_SECONDS)
    taken = [job_id for job_id in claimed if job_id is not None]
    assert len(claimed) == claimer_count
    assert len(taken) == len(set(taken)) == 4
    app.close()


def test_job_threads_finish_a_queue_without_a_lost_or_doubled_job_or_a_locked_database(tmp_path, monkeypatch, caplog):
    app = build_in_process_app(tmp_path / "home")
    thread_count = 4
    app.model_registry = single_model_registry(fake_with_slots(thread_count, hosted=True))
    app.connection.execute("CREATE TABLE test_tally (job_id TEXT PRIMARY KEY)")  # a second commit would fail here
    job_ids = enqueue_test_jobs(app, 40)
    failing_job_number = 7
    handled: list[str] = []
    handled_lock = threading.Lock()
    first_jobs_overlap = threading.Barrier(thread_count, timeout=WAIT_SECONDS)
    running_now = 0
    most_running_at_once = 0

    def handle_test_job(_app, claimed_job) -> JobHandlerResult:
        nonlocal running_now, most_running_at_once
        with handled_lock:
            handled.append(claimed_job.job_id)
            running_now += 1
            most_running_at_once = max(most_running_at_once, running_now)
            first_round = len(handled) <= thread_count
        try:
            if first_round:
                first_jobs_overlap.wait()  # the first four jobs are certainly running at the same time
            if claimed_job.input_payload["number"] == failing_job_number:
                raise RuntimeError("a bug in one job")
        finally:
            with handled_lock:
                running_now -= 1

        def tally(connection) -> None:
            connection.execute("INSERT INTO test_tally VALUES (?)", (claimed_job.job_id,))

        return JobHandlerResult(tally, "tallied")

    monkeypatch.setitem(job_handlers.JOB_HANDLERS_BY_KIND, TEST_JOB_KIND, handle_test_job)
    reports = run_loop_until(app, thread_count, lambda reports: len(reports) == 40)

    outcomes = [report.outcome for report in reports]
    assert outcomes.count(WorkCycleOutcome.JOB_COMPLETED) == 39
    assert outcomes.count(WorkCycleOutcome.JOB_RETRY_SCHEDULED) == 1  # the failing job alone
    assert sorted(handled) == sorted(job_ids)  # every job ran exactly once
    assert most_running_at_once == thread_count
    tallied = {row[0] for row in app.connection.execute("SELECT job_id FROM test_tally")}
    statuses = dict(app.connection.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status").fetchall())
    assert len(tallied) == 39 and statuses == {"done": 39, "queued": 1}
    assert not [record for record in caplog.records if "locked" in record.getMessage()]
    app.close()


# --------------------------------------------------------------------------------------------------------------------
# Admission by inference slots
# --------------------------------------------------------------------------------------------------------------------


def test_a_job_kind_is_claimed_only_while_every_model_it_uses_has_a_free_slot():
    local_model = RegisteredModel("default", ModelSettings(), fake_with_slots(1))
    hosted_model = RegisteredModel("hosted", ModelSettings(), fake_with_slots(2, hosted=True))
    registry = ModelRegistry({"default": local_model, "hosted": hosted_model}, {"reader": "hosted"})
    admission = JobAdmission(registry, {"local_kind": ("writer",), "hosted_kind": ("reader",), "both": ("reader",)})
    assert admission.useful_job_thread_count == 3
    seen_exclusions = []

    def claim(kind: str):
        from paperwatch.storage.jobs import ClaimedJob

        def claim_among(excluded_kinds):
            seen_exclusions.append(excluded_kinds)
            return None if kind in excluded_kinds else ClaimedJob(kind, kind, kind, None, "1", {}, 1, 3, "token")

        return admission.claim(claim_among)

    first_hosted = claim("hosted_kind")
    assert first_hosted is not None and claim("both") is not None  # two slots on the hosted model
    assert claim("hosted_kind") is None and seen_exclusions[-1] == frozenset({"hosted_kind", "both"})
    local_job = claim("local_kind")
    assert local_job is not None and claim("local_kind") is None  # one slot on the local model
    admission.finish(first_hosted)
    assert claim("hosted_kind") is not None
    admission.finish(local_job)
    assert admission.running_job_count_on("default") == 0 and admission.running_job_count_on("hosted") == 2


def test_with_every_role_on_one_local_model_the_worker_runs_one_job_at_a_time(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    assert JobAdmission(app.model_registry).useful_job_thread_count == 1
    app.close()


# --------------------------------------------------------------------------------------------------------------------
# Stopping
# --------------------------------------------------------------------------------------------------------------------


def test_a_stop_lets_running_jobs_finish_their_call_and_returns_them_to_the_queue_uncharged(tmp_path, monkeypatch):
    app = build_in_process_app(tmp_path / "home", config_replacements=GENEROUS_SPEND_LIMITS)
    calls_in_flight = threading.Barrier(3, timeout=WAIT_SECONDS)  # two calls and the test
    let_calls_finish = threading.Event()

    def answer_after_the_stop(_request) -> str:
        calls_in_flight.wait()
        assert let_calls_finish.wait(WAIT_SECONDS)
        return HEALTHCHECK_EXPECTED_FINAL_ANSWER

    backend = fake_with_slots(2, hosted=True, answers={HEALTHCHECK_ROLE.role_name: answer_after_the_stop})
    app.model_registry = single_model_registry(backend)
    app.connection.execute("UPDATE jobs SET status = 'done'")  # nothing else in the queue
    enqueue_test_jobs(app, 2)

    def handle_with_two_calls(job_app, claimed_job) -> JobHandlerResult:
        for _ in range(2):
            run_role_once(
                role_definition=HEALTHCHECK_ROLE,
                role_input={},
                model_call_settings=job_app.model_call_settings,
                model_registry=job_app.model_registry,
                connection=job_app.connection,
                job_id=claimed_job.job_id,
            )
        return JobHandlerResult(lambda connection: None, "two calls")

    def stop_while_both_calls_run() -> None:
        calls_in_flight.wait()
        request_worker_stop()
        let_calls_finish.set()

    monkeypatch.setitem(job_handlers.JOB_HANDLERS_BY_KIND, TEST_JOB_KIND, handle_with_two_calls)
    stopper = threading.Thread(target=stop_while_both_calls_run)
    stopper.start()
    reports = run_loop_until(app, 2, lambda reports: False)
    stopper.join(WAIT_SECONDS)

    assert [report.outcome for report in reports] == [WorkCycleOutcome.STOPPED] * 2
    jobs = app.connection.execute("SELECT status, attempts FROM jobs WHERE kind = ?", (TEST_JOB_KIND,)).fetchall()
    assert [tuple(job) for job in jobs] == [("queued", 0), ("queued", 0)]
    assert len(backend.received_requests) == 2  # the running calls finished; the second calls never started
    assert app.connection.execute("SELECT COUNT(*) FROM model_calls WHERE outcome = 'ok'").fetchone()[0] == 2
    app.close()


# --------------------------------------------------------------------------------------------------------------------
# Spend limit
# --------------------------------------------------------------------------------------------------------------------


def test_concurrent_hosted_calls_overshoot_the_spend_limit_by_at_most_the_calls_in_flight(tmp_path):
    app = build_in_process_app(
        tmp_path / "home",
        config_replacements={
            "daily_limit_usd = 0.0": "daily_limit_usd = 1.0",
            "monthly_limit_usd = 0.0": "monthly_limit_usd = 50.0",
        },
    )
    slot_count = 3
    all_calls_in_flight = threading.Barrier(slot_count, timeout=WAIT_SECONDS)

    def answer_once_all_have_started(_request) -> str:
        all_calls_in_flight.wait()  # every call passed the spend check before any cost was recorded
        return HEALTHCHECK_EXPECTED_FINAL_ANSWER

    # 100k input tokens at $2 and 50k output at $10 per MTok: $0.70 per call.
    backend = fake_with_slots(
        slot_count,
        hosted=True,
        answers={HEALTHCHECK_ROLE.role_name: answer_once_all_have_started},
        usage=TokenUsage(input_tokens=100_000, output_tokens=50_000),
    )
    app.model_registry = single_model_registry(backend)
    failures: list[BaseException] = []

    def call() -> None:
        connection = connect_database(app.config.database_path)
        try:
            run_role_once(
                role_definition=HEALTHCHECK_ROLE,
                role_input={},
                model_call_settings=app.model_call_settings,
                model_registry=app.model_registry,
                connection=connection,
            )
        except BaseException as failure:  # noqa: BLE001  # reported by the assertion below
            failures.append(failure)
        finally:
            connection.close()

    callers = [threading.Thread(target=call) for _ in range(slot_count)]
    for caller in callers:
        caller.start()
    for caller in callers:
        caller.join(WAIT_SECONDS)
    assert failures == []
    spent = app.connection.execute("SELECT SUM(cost_usd) FROM model_calls").fetchone()[0]
    overshoot = spent - 1.0
    assert 0 < overshoot <= slot_count * 0.70 + 1e-9  # the bound: the cost of the calls that were in flight
    with pytest.raises(SpendLimitReached):  # and no call starts once the recorded total reached the limit
        call_on_main_connection = run_role_once
        call_on_main_connection(
            role_definition=HEALTHCHECK_ROLE,
            role_input={},
            model_call_settings=app.model_call_settings,
            model_registry=app.model_registry,
            connection=app.connection,
        )
    assert len(backend.received_requests) == slot_count
    app.close()


# --------------------------------------------------------------------------------------------------------------------
# Sections of one reading side by side
# --------------------------------------------------------------------------------------------------------------------


def _read_once(app, backend, paper_id):
    app.model_registry = single_model_registry(backend)
    reading_input = select_reading_input(app.connection, paper_id)
    assert reading_input is not None
    packet = build_review_packet(
        app.connection,
        extracted_text_settings(app.config),
        paper_id,
        reading_input,
        reading_capacity(app.config, app.model_registry),
    )
    reading = read_paper(
        app,
        packet,
        topics=app.load_active_topics(),
        reading_settings=app.config.reading,
        screening_settings=app.config.screening,
        job_id=None,
    )
    stage_results = dict(
        app.connection.execute("SELECT stage_key, result_json FROM review_stage_results ORDER BY stage_key").fetchall()
    )
    return packet, reading, stage_results


def test_sections_read_side_by_side_give_exactly_the_sequential_reading(tmp_path):
    app = build_in_process_app(
        tmp_path / "home",
        config_replacements={
            **SMALL_READING_LIMITS,
            **GENEROUS_SPEND_LIMITS,
            "single_pass_max_characters = 0": "single_pass_max_characters = 1500",  # read in sections
        },
    )
    paper_id = add_paper(
        app, "2611.00009v1", "Long paper (synthetic)", extracted_text=synthetic_full_text(), queue_now=False
    )

    sequential_backend = fake_with_slots(1, hosted=True)
    packet, sequential_reading, sequential_stages = _read_once(app, sequential_backend, paper_id)
    section_count = len(packet.reading_plan.sections_to_read)
    assert section_count >= 3
    app.connection.execute("DELETE FROM review_stage_results")

    all_sections_started = threading.Barrier(section_count, timeout=WAIT_SECONDS)
    finished = {number: threading.Event() for number in range(1, 100)}
    finish_order: list[int] = []

    def answer_last_section_first(request) -> str:
        position = [section.section_number for section in packet.reading_plan.sections_to_read].index(
            request.role_input["reading_section"]["section_number"]
        )
        all_sections_started.wait()  # every section call is in flight at once
        if position + 1 < section_count:
            assert finished[position + 2].wait(WAIT_SECONDS)  # wait for the section after this one
        finish_order.append(position + 1)
        finished[position + 1].set()
        return json.dumps(build_fake_section_notes(request.role_input))

    concurrent_backend = fake_with_slots(
        section_count, hosted=True, answers={"section_reader": answer_last_section_first}
    )
    _packet, concurrent_reading, concurrent_stages = _read_once(app, concurrent_backend, paper_id)

    assert finish_order == list(range(section_count, 0, -1))  # the answers arrived in reverse order
    assert concurrent_stages == sequential_stages  # byte for byte, synthesis included
    assert json.dumps(concurrent_reading.review_content) == json.dumps(sequential_reading.review_content)
    assert concurrent_reading.reading_record == sequential_reading.reading_record
    [sequential_review_request] = sequential_backend.requests_for_role("reviewer")
    [concurrent_review_request] = concurrent_backend.requests_for_role("reviewer")
    assert concurrent_review_request.user_message == sequential_review_request.user_message
    app.close()
