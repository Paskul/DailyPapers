"""A batch is never created twice by an SDK retry, an unknown batch is adopted only when it is certainly ours, a batch
that turns out not to be ours is dropped and its requests counted as possibly paid, and the spend room of a
submission is decided in one write transaction."""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from fake_anthropic_server import FakeAnthropicServer
from test_batch_route import (
    DUMMY_API_KEY,
    batch_app,
    fake_server,
    no_sdk_retries,
    run_until_idle,
    steps,
    waiting_jobs,
)
from test_concurrent_work import enqueue_test_jobs

from paperwatch.app.worker import batch_steps
from paperwatch.app.worker.batch_steps import RECONCILE_AFTER
from paperwatch.config import ModelSettings
from paperwatch.core.errors import PaperwatchError
from paperwatch.interfaces.cli.commands.security_status import describe_possibly_paid_batches
from paperwatch.models.anthropic_backend import SDK_MAX_RETRIES, AnthropicBackend
from paperwatch.models.spend_limits import read_hosted_spend
from paperwatch.storage import batch_requests
from paperwatch.storage.batch_requests import list_possibly_paid_submissions, summarize_batch_work
from paperwatch.storage.database import connect_database, write_transaction
from paperwatch.storage.hosted_call_reservations import ReservationState, insert_hosted_call_reservation

__all__ = ["fake_server", "no_sdk_retries", "waiting_jobs"]  # fixtures used here

FOREIGN_PARAMS = {
    "model": "claude-sonnet-5-5",
    "max_tokens": 10,
    "system": "another program",
    "messages": [{"role": "user", "content": "something else"}],
}
MINUTES_UNTIL_RECONCILED = RECONCILE_AFTER.total_seconds() / 60 + 1


def test_a_batch_creation_whose_answer_is_lost_is_not_retried_by_the_sdk_and_creates_one_batch(tmp_path):
    assert SDK_MAX_RETRIES > 0  # reads are retried; the creation must not be
    key_file = tmp_path / "anthropic.key"
    key_file.write_text(DUMMY_API_KEY)
    key_file.chmod(0o600)  # the backend reads only a key file private to this account
    with FakeAnthropicServer() as server:
        backend = AnthropicBackend(
            ModelSettings(backend="anthropic", model="claude-sonnet-5-5", base_url=server.base_url, batch=True),
            model_label="models.hosted",
            api_key_file=key_file,
            read_environment=lambda name: None,
        )
        server.scripted_batch_create_outcomes = ["drop_after_create"]
        try:
            backend.submit_batch([("pw_a", {"model": "claude-sonnet-5-5", "max_tokens": 10, "messages": []})])
        except PaperwatchError:
            pass
        assert len(server.received_batch_creations) == 1
        assert len(server.batches) == 1


def test_two_unknown_batches_that_fit_are_not_adopted_and_the_requests_are_counted_as_possibly_paid(
    tmp_path, fake_server, waiting_jobs
):
    fake_server.scripted_batch_create_outcomes = ["drop_after_create"]
    app = batch_app(tmp_path, fake_server)
    enqueue_test_jobs(app, 2)
    run_until_idle(app)
    steps(app)  # created at the provider, the answer lost
    estimated_usd = app.connection.execute("SELECT SUM(estimated_max_cost_usd) FROM batch_requests").fetchone()[0]
    # Somebody else with the same key creates a batch of the same size in the same window.
    fake_server._create_batch([{"custom_id": f"other_{number}", "params": FOREIGN_PARAMS} for number in range(2)])

    report = steps(app, minutes_later=MINUTES_UNTIL_RECONCILED)

    assert report is not None
    assert any("which one is ours cannot be told" in problem for problem in report.problems)
    assert report.submitted_batches == 1  # sent again
    [possibly_paid] = list_possibly_paid_submissions(app.connection, datetime.now(UTC) - timedelta(days=1))
    assert possibly_paid.possibly_paid_usd == estimated_usd
    spend = read_hosted_spend(app.connection, datetime.now(UTC), app.model_call_settings.report_timezone)
    assert spend.reserved_today.unknown_usd == estimated_usd
    app.close()


def test_an_adopted_batch_whose_results_carry_other_ids_is_dropped_counted_and_its_requests_sent_again(
    tmp_path, fake_server, waiting_jobs
):
    fake_server.scripted_batch_create_outcomes = ["drop_before_create"]  # our batch never existed
    app = batch_app(tmp_path, fake_server)
    enqueue_test_jobs(app, 2)
    run_until_idle(app)
    steps(app)
    foreign = fake_server._create_batch(
        [{"custom_id": f"other_{number}", "params": FOREIGN_PARAMS} for number in range(2)]
    )
    estimated_usd = app.connection.execute("SELECT SUM(estimated_max_cost_usd) FROM batch_requests").fetchone()[0]

    report = steps(app, minutes_later=MINUTES_UNTIL_RECONCILED)  # the only fitting batch: adopted, then polled

    assert report is not None
    assert any(problem.startswith("adopted batch") for problem in report.problems)
    assert any("request ids of somebody else" in problem for problem in report.problems)
    stored_results = app.connection.execute(
        "SELECT COUNT(*) FROM batch_requests WHERE result_json IS NOT NULL"
    ).fetchone()[0]
    assert stored_results == 0  # nothing of the foreign batch was stored
    [possibly_paid] = list_possibly_paid_submissions(app.connection, datetime.now(UTC) - timedelta(days=1))
    assert possibly_paid.provider_batch_id == foreign["id"]
    assert possibly_paid.possibly_paid_usd == estimated_usd
    assert report.submitted_batches == 1  # in the same round its requests went out again in a batch of our own
    lines = describe_possibly_paid_batches(app)
    assert lines and "API key used by this installation alone" in lines[-1]
    fake_server.end_open_batches()
    steps(app, minutes_later=MINUTES_UNTIL_RECONCILED + 30)
    assert run_until_idle(app)  # the jobs finish on our own batch's results
    assert dict(app.connection.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status").fetchall()) == {"done": 2}
    app.close()


def test_the_single_fitting_batch_is_still_adopted_when_its_results_are_ours(tmp_path, fake_server, waiting_jobs):
    fake_server.scripted_batch_create_outcomes = ["drop_after_create"]
    app = batch_app(tmp_path, fake_server)
    enqueue_test_jobs(app, 2)
    run_until_idle(app)
    steps(app)
    report = steps(app, minutes_later=MINUTES_UNTIL_RECONCILED)  # adopted, then polled in the same round
    assert report is not None and report.stored_results == 2
    assert list_possibly_paid_submissions(app.connection, datetime.now(UTC) - timedelta(days=1)) == []
    assert summarize_batch_work(app.connection).open_batches == ()
    app.close()


def test_a_batch_submission_decides_its_spend_room_inside_one_write_transaction(
    tmp_path: Path, fake_server, waiting_jobs, monkeypatch
):
    """Another process commits the whole room just before this one reads it: the submission must see it."""
    app = batch_app(tmp_path, fake_server, daily_limit=0.05)
    enqueue_test_jobs(app, 2)
    run_until_idle(app)
    other_process_holds_the_transaction = threading.Event()

    def other_process_commits_the_room() -> None:
        other_connection = connect_database(app.config.database_path)
        with write_transaction(other_connection):
            insert_hosted_call_reservation(
                other_connection,
                model_name="hosted",
                role_name="reviewer",
                job_id=None,
                reserved_usd=0.05,
                process_token=None,
                state=ReservationState.RUNNING,
            )
            other_process_holds_the_transaction.set()
            time.sleep(0.5)
        other_connection.close()

    other = threading.Thread(target=other_process_commits_the_room)
    real_select = batch_requests.select_pending_requests

    def select_then_let_the_other_process_start(*arguments: Any, **keyword_arguments: Any) -> Any:
        selected = real_select(*arguments, **keyword_arguments)
        other.start()
        assert other_process_holds_the_transaction.wait(10)
        return selected

    monkeypatch.setattr(batch_steps, "select_pending_requests", select_then_let_the_other_process_start)
    report = steps(app)
    other.join()

    assert report is not None
    assert report.submitted_requests == 0
    assert report.requests_held_by_spend_limit == 2
    assert fake_server.received_batch_creations == []
    app.close()
