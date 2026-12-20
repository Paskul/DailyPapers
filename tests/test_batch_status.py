"""`status` and the monitor's data show parked jobs and open batches with their age."""

from __future__ import annotations

from datetime import timedelta

from conftest import build_in_process_app
from test_batch_storage import add_request, parked_job

from paperwatch.core.clock import utc_now
from paperwatch.interfaces.cli.commands.status_batches import describe_batch_age, print_batch_work
from paperwatch.interfaces.dashboard.batch_work import describe_batch_work
from paperwatch.storage.batch_requests import record_submission_created, record_submission_intent


def test_nothing_is_printed_when_no_job_uses_the_batch_route(tmp_path, capsys):
    app = build_in_process_app(tmp_path)
    capsys.readouterr()
    print_batch_work(app.connection)
    assert capsys.readouterr().out == ""
    assert describe_batch_work(app.connection, now=utc_now())["open_batches"] == []


def test_parked_jobs_and_open_batches_are_shown_with_their_age(tmp_path, capsys):
    app = build_in_process_app(tmp_path)
    job_id = parked_job(app)
    submitted = add_request(app, job_id, '{"n": 1}')
    add_request(app, job_id, '{"n": 2}')
    submission_id = record_submission_intent(app.connection, "default", [submitted])
    record_submission_created(app.connection, submission_id, "msgbatch_abc", utc_now(), utc_now() + timedelta(days=1))
    capsys.readouterr()

    later = utc_now() + timedelta(minutes=95)
    print_batch_work(app.connection, now=later)
    output = capsys.readouterr().out
    assert "Batches: 1 job waiting for a batch, oldest parked 1 h 35 min ago" in output
    assert "1 request not submitted yet; 1 open batch" in output
    assert "default: msgbatch_abc in_progress, 1 request, submitted 1 h 35 min ago" in output

    batch_work = describe_batch_work(app.connection, now=later)
    assert batch_work["parked_jobs"] == 1 and batch_work["requests_not_submitted"] == 1
    [open_batch] = batch_work["open_batches"]
    assert open_batch["batch_id"] == "msgbatch_abc" and 95 * 60 - 5 <= open_batch["age_seconds"] <= 95 * 60 + 5


def test_ages_read_in_minutes_then_hours():
    assert describe_batch_age(timedelta(seconds=30)) == "0 min"
    assert describe_batch_age(timedelta(minutes=59)) == "59 min"
    assert describe_batch_age(timedelta(hours=25, minutes=2)) == "25 h 2 min"
