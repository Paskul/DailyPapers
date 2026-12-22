"""A full disk is reported as what it is, leaves the database as it was, and never counts as a failed reading."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from conftest import build_in_process_app, open_test_database
from test_paper_identity_and_readings import BASE_RECORD, collect, load_test_app

from paperwatch.app.worker import job_handlers
from paperwatch.app.worker.job_handlers import JobHandlerResult
from paperwatch.app.worker.loop import RETRY_AFTER_FULL_DISK_SECONDS, seconds_until_next_cycle
from paperwatch.app.worker.work_cycle import WorkCycleOutcome, run_single_work_cycle
from paperwatch.core.errors import DatabaseError
from paperwatch.interfaces.cli import main as cli
from paperwatch.storage import database as database_module
from paperwatch.storage.database import initialize_database, write_transaction, write_transaction_unless_open
from paperwatch.storage.jobs import REVIEW_PAPER_JOB_KIND
from paperwatch.storage.request_inbox import (
    append_operator_request,
    count_pending_operator_requests,
    open_request_inbox,
)
from paperwatch.storage.schema import SCHEMA_VERSION
from paperwatch.storage.schema import migrations as migrations_module
from paperwatch.storage.schema.migrations import SCHEMA_MIGRATIONS, SchemaMigration

ONE_LARGE_ROW = "INSERT INTO service_state (service, last_error) VALUES ('one', hex(zeroblob(1000000)))"
MANY_ROWS = """WITH RECURSIVE numbers(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM numbers WHERE n < 500)
               INSERT INTO service_state (service, last_error) SELECT 'row ' || n, hex(zeroblob(2000)) FROM numbers"""


def let_the_database_grow_by(connection: sqlite3.Connection, page_count: int) -> None:
    """From here on this connection meets "database or disk is full" as soon as a write needs more new pages."""
    current_page_count = connection.execute("PRAGMA page_count").fetchone()[0]
    connection.execute(f"PRAGMA max_page_count = {current_page_count + page_count}")


def write_more_than_fits(connection: sqlite3.Connection) -> None:
    with write_transaction_unless_open(connection):
        connection.execute(ONE_LARGE_ROW)


@pytest.mark.parametrize("statement", [ONE_LARGE_ROW, MANY_ROWS], ids=["SQLite-rolls-back", "SQLite-leaves-it-to-us"])
def test_a_transaction_that_fills_the_disk_raises_that_error_and_changes_nothing(tmp_path, statement):
    with closing(open_test_database(tmp_path / "paperwatch.sqlite3")) as connection:
        let_the_database_grow_by(connection, 5)
        with (
            pytest.raises(sqlite3.OperationalError, match="database or disk is full"),
            write_transaction(connection),
        ):
            connection.execute("INSERT INTO service_state (service) VALUES ('small')")
            connection.execute(statement)
        assert not connection.in_transaction
        assert connection.execute("SELECT COUNT(*) FROM service_state").fetchone()[0] == 0


def test_a_dashboard_request_that_fills_the_disk_raises_that_error_and_is_not_stored(tmp_path):
    inbox = open_request_inbox(tmp_path / "requests.sqlite3", create=True)
    assert inbox is not None
    with closing(inbox):
        let_the_database_grow_by(inbox, 5)
        with pytest.raises(sqlite3.OperationalError, match="database or disk is full"):
            append_operator_request(
                inbox,
                request_uid="one",
                kind="topic_pause",
                payload_json="x" * 1_000_000,
                requested_by="dashboard:token",
                requested_at="2026-01-01T00:00:00Z",
            )
        assert count_pending_operator_requests(inbox) == 0


def test_a_commit_that_fails_leaves_no_transaction_open(tmp_path):
    path = tmp_path / "notes.sqlite3"  # with a rollback journal, a reader can keep a writer from its commit
    with (
        closing(sqlite3.connect(path, isolation_level=None, timeout=0)) as writer,
        closing(sqlite3.connect(path, isolation_level=None)) as reader,
    ):
        writer.execute("CREATE TABLE notes (note TEXT)")
        reader.execute("BEGIN")
        reader.execute("SELECT * FROM notes").fetchall()
        with pytest.raises(sqlite3.OperationalError, match="locked"), write_transaction(writer):
            writer.execute("INSERT INTO notes VALUES ('lost')")
        reader.execute("COMMIT")
        with write_transaction(writer):
            writer.execute("INSERT INTO notes VALUES ('kept')")
        assert writer.execute("SELECT note FROM notes").fetchall() == [("kept",)]


def test_a_migration_that_fills_the_disk_says_what_to_do_and_where_the_copy_is(tmp_path, monkeypatch):
    database_path = tmp_path / "paperwatch.sqlite3"
    initialize_database(database_path)
    fills_the_disk = SchemaMigration("fills the disk", ("PRAGMA max_page_count = 1", ONE_LARGE_ROW))
    for module in (migrations_module, database_module):
        monkeypatch.setattr(module, "SCHEMA_VERSION", SCHEMA_VERSION + 1, raising=False)
    monkeypatch.setattr(migrations_module, "SCHEMA_MIGRATIONS", (*SCHEMA_MIGRATIONS, fills_the_disk))

    with pytest.raises(DatabaseError, match="fills the disk.*database or disk is full") as failure:
        initialize_database(database_path)
    (backup_path,) = (tmp_path / "backups").iterdir()
    hint = failure.value.operator_hint or ""
    assert hint.startswith("free some space") and str(backup_path) in hint


@pytest.mark.parametrize("full_while", ["reading", "saving the result"])
def test_a_full_disk_does_not_use_up_an_attempt_of_a_reading(tmp_path, monkeypatch, full_while):
    app = load_test_app(tmp_path)
    paper_id, _ = collect(app, BASE_RECORD)

    def handle(handler_app, _claimed_job) -> JobHandlerResult:
        if full_while == "reading":  # a stage of the reading is saved
            write_more_than_fits(handler_app.connection)
        return JobHandlerResult(write_more_than_fits, "written")

    monkeypatch.setitem(job_handlers.JOB_HANDLERS_BY_KIND, REVIEW_PAPER_JOB_KIND, handle)
    let_the_database_grow_by(app.connection, 20)  # room for the small writes around the job
    report = run_single_work_cycle(app, probe_paused_model_now=False)

    assert report.outcome == WorkCycleOutcome.JOB_RELEASED_UNCHARGED, report.message
    status, attempts, last_error = app.connection.execute("SELECT status, attempts, last_error FROM jobs").fetchone()
    assert (status, attempts) == ("queued", 0) and "the disk is full" in last_error
    assert app.connection.execute("SELECT status FROM papers WHERE paper_id = ?", (paper_id,)).fetchone()[0] == "queued"
    # The worker reads (and pays) again only after a while.
    assert seconds_until_next_cycle(app, report) == RETRY_AFTER_FULL_DISK_SECONDS


def test_a_command_that_meets_a_full_disk_ends_with_a_message_and_a_hint(tmp_path, monkeypatch, capsys):
    def run_command_that_fills_the_disk(app, _arguments) -> int:
        let_the_database_grow_by(app.connection, 5)
        write_more_than_fits(app.connection)
        return 0

    exit_code = run_as_command(tmp_path / "home", monkeypatch, run_command_that_fills_the_disk)
    assert exit_code == DatabaseError.process_exit_code
    error_lines = capsys.readouterr().err.splitlines()
    assert error_lines[0].startswith("paperwatch: FAILED [database]") and "disk is full" in error_lines[0]
    assert error_lines[1].startswith("  hint: free some space")


def test_a_mistake_in_a_statement_still_ends_with_its_traceback(tmp_path, monkeypatch):
    def run_command_with_a_mistake(app, _arguments) -> int:
        return len(app.connection.execute("SELECT no_such_column FROM jobs").fetchall())

    with pytest.raises(sqlite3.OperationalError, match="no such column"):
        run_as_command(tmp_path / "home", monkeypatch, run_command_with_a_mistake)


def run_as_command(home_dir: Path, monkeypatch: pytest.MonkeyPatch, command_runner: cli.CommandRunner) -> int:
    """`paperwatch status` in this process with another function in place of the command's own. What it would set for
    the whole process (network policy, log filters) is left out."""
    build_in_process_app(home_dir).close()
    monkeypatch.setattr(cli, "load_command_runner", lambda _command_name: command_runner)
    monkeypatch.setattr(cli, "arm_egress_policy_for_command", lambda _command_name, _app_config: None)
    monkeypatch.setattr(cli, "install_service_log_redaction", lambda: None)
    return cli.main(["--home", str(home_dir), "status"])
