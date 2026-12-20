"""The storage of the batch route: request ids, parked jobs, submissions, results, and what they add to the spend."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta

from conftest import build_in_process_app

from paperwatch.core.clock import utc_now
from paperwatch.storage.batch_requests import (
    BatchRequestStatus,
    BatchResultToStore,
    BatchSubmissionStatus,
    abandon_submission,
    add_pending_batch_request,
    build_batch_request_id,
    discard_pending_requests_of_jobs_not_waiting,
    find_latest_batch_request,
    list_submissions,
    load_batch_request,
    record_submission_created,
    record_submission_intent,
    release_jobs_with_answered_batch_requests,
    request_body_sha256,
    select_pending_requests,
    store_submission_results,
    sum_estimated_cost_of_unanswered_requests,
    summarize_batch_work,
)
from paperwatch.storage.dispatch_order import dispatch_order_for_older_paper
from paperwatch.storage.jobs import claim_next_due_job, enqueue_job_if_absent, park_job_waiting_for_batch
from paperwatch.storage.model_calls import sum_hosted_cost_usd

CUSTOM_ID_RULE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")  # the batch interface's rule for custom_id


def parked_job(app, key: str = "test:1") -> str:
    enqueue_job_if_absent(
        app.connection,
        job_key=key,
        kind="test_batch_job",
        paper_id=None,
        input_version="1",
        input_payload={},
        dispatch_order=dispatch_order_for_older_paper(50.0),
        max_attempts=3,
    )
    claimed_job = claim_next_due_job(app.connection, lease_duration_seconds=300)
    assert claimed_job is not None
    assert park_job_waiting_for_batch(app.connection, claimed_job)
    return claimed_job.job_id


def add_request(app, job_id: str, body: str = '{"messages": []}', sequence: int = 1, cost: float = 0.25) -> str:
    return add_pending_batch_request(
        app.connection,
        job_id=job_id,
        model_name="default",
        role_name="section_reader",
        request_json=body,
        sequence_number=sequence,
        estimated_max_cost_usd=cost,
    )


def stored_status(app, request_id: str) -> BatchRequestStatus:
    stored = load_batch_request(app.connection, request_id)
    assert stored is not None
    return stored.status


def succeeded(request_id: str, cost: float = 0.1) -> BatchResultToStore:
    return BatchResultToStore(request_id, BatchRequestStatus.SUCCEEDED, '{"content": []}', None, cost)


def test_a_request_id_is_stable_distinct_and_a_valid_custom_id():
    body_hash = request_body_sha256('{"a": 1}')
    first = build_batch_request_id("job_1", "default", body_hash, 1)
    assert first == build_batch_request_id("job_1", "default", body_hash, 1)
    assert CUSTOM_ID_RULE.match(first)
    others = {
        build_batch_request_id("job_2", "default", body_hash, 1),
        build_batch_request_id("job_1", "other", body_hash, 1),
        build_batch_request_id("job_1", "default", request_body_sha256('{"a": 2}'), 1),
        build_batch_request_id("job_1", "default", body_hash, 2),
    }
    assert first not in others and len(others) == 4


def test_a_parked_job_holds_no_lease_gives_its_attempt_back_and_is_not_due(tmp_path):
    app = build_in_process_app(tmp_path)
    job_id = parked_job(app)
    row = app.connection.execute(
        "SELECT status, attempts, lease_token FROM jobs WHERE job_id = ?", (job_id,)
    ).fetchone()
    assert tuple(row) == ("waiting_for_batch", 0, None)
    assert claim_next_due_job(app.connection, lease_duration_seconds=300) is None


def test_recording_the_same_request_twice_keeps_one_row(tmp_path):
    app = build_in_process_app(tmp_path)
    job_id = parked_job(app)
    assert add_request(app, job_id) == add_request(app, job_id)
    assert app.connection.execute("SELECT COUNT(*) FROM batch_requests").fetchone()[0] == 1
    latest = find_latest_batch_request(app.connection, job_id, request_body_sha256('{"messages": []}'))
    assert latest is not None and latest.status == BatchRequestStatus.PENDING


def test_a_parked_job_is_queued_again_only_when_every_request_has_a_result(tmp_path):
    app = build_in_process_app(tmp_path)
    job_id = parked_job(app)
    first = add_request(app, job_id, '{"n": 1}')
    second = add_request(app, job_id, '{"n": 2}')
    submission_id = record_submission_intent(app.connection, "default", [first, second])
    record_submission_created(app.connection, submission_id, "msgbatch_1", utc_now(), utc_now() + timedelta(hours=24))
    assert release_jobs_with_answered_batch_requests(app.connection) == 0

    store_submission_results(app.connection, submission_id, [succeeded(first)], missing_reason="no result")
    # The request without a result in the ended batch is errored, so the job can run and retry it.
    assert stored_status(app, second) == BatchRequestStatus.ERRORED
    assert release_jobs_with_answered_batch_requests(app.connection) == 1
    reclaimed = claim_next_due_job(app.connection, lease_duration_seconds=300)
    assert reclaimed is not None and reclaimed.job_id == job_id


def test_submission_intent_claims_only_pending_requests_and_abandoning_returns_them(tmp_path):
    app = build_in_process_app(tmp_path)
    job_id = parked_job(app)
    first = add_request(app, job_id, '{"n": 1}')
    submission_id = record_submission_intent(app.connection, "default", [first])
    assert record_submission_intent(app.connection, "default", [first]) != submission_id  # nothing left to claim
    submitting = list_submissions(app.connection, "default", BatchSubmissionStatus.SUBMITTING)
    assert [submission.request_count for submission in submitting] == [1, 0]
    abandon_submission(app.connection, submission_id)
    assert stored_status(app, first) == BatchRequestStatus.PENDING
    assert [
        request.request_id
        for request in select_pending_requests(app.connection, "default", max_requests=10, max_total_characters=10_000)
    ] == [first]


def test_pending_requests_are_selected_within_the_count_and_size_limits(tmp_path):
    app = build_in_process_app(tmp_path)
    job_id = parked_job(app)
    for number in range(5):
        add_request(app, job_id, f'{{"n": {number}, "pad": "{"x" * 100}"}}')
    assert len(select_pending_requests(app.connection, "default", max_requests=3, max_total_characters=10**6)) == 3
    assert len(select_pending_requests(app.connection, "default", max_requests=10, max_total_characters=250)) == 2


def test_a_stored_result_counts_in_the_spend_once_before_and_after_it_is_used(tmp_path):
    app = build_in_process_app(tmp_path)
    job_id = parked_job(app)
    request_id = add_request(app, job_id, cost=0.5)
    submission_id = record_submission_intent(app.connection, "default", [request_id])
    assert sum_estimated_cost_of_unanswered_requests(app.connection) == 0.5
    record_submission_created(app.connection, submission_id, "msgbatch_1", utc_now(), utc_now() + timedelta(hours=24))
    store_submission_results(app.connection, submission_id, [succeeded(request_id, 0.2)], missing_reason="none")
    assert sum_estimated_cost_of_unanswered_requests(app.connection) == 0.0
    day_start = datetime.now(UTC) - timedelta(hours=1)
    day_end = day_start + timedelta(hours=2)
    assert round(sum_hosted_cost_usd(app.connection, day_start, day_end), 6) == 0.2


def test_pending_requests_of_a_job_that_no_longer_waits_are_discarded(tmp_path):
    app = build_in_process_app(tmp_path)
    job_id = parked_job(app)
    add_request(app, job_id)
    app.connection.execute("UPDATE jobs SET status = 'failed' WHERE job_id = ?", (job_id,))
    assert discard_pending_requests_of_jobs_not_waiting(app.connection) == 1


def test_the_summary_shows_parked_jobs_pending_requests_and_open_batches(tmp_path):
    app = build_in_process_app(tmp_path)
    job_id = parked_job(app)
    request_id = add_request(app, job_id)
    add_request(app, job_id, '{"other": true}')
    record_submission_intent(app.connection, "default", [request_id])
    summary = summarize_batch_work(app.connection)
    assert summary.parked_job_count == 1 and summary.oldest_parked_since is not None
    assert summary.pending_request_count == 1
    assert [(batch.status, batch.request_count) for batch in summary.open_batches] == [
        (BatchSubmissionStatus.SUBMITTING, 1)
    ]
