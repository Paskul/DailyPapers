"""Files in the state and output directories are never opened through a link.

Another account may be able to create entries there. A link placed where a lock, a log, the request inbox or a note
is expected must not make paperwatch truncate, append to or change the mode of the file it points at: the open is
refused with a message naming the path, and the target is left byte for byte and mode for mode as it was.
"""

from __future__ import annotations

import logging
import os
import stat
from pathlib import Path

import pytest

from paperwatch.app.scheduler.child_logs import RotatingRedactedLog
from paperwatch.app.scheduler.supervisor import Supervisor, SupervisorSettings
from paperwatch.core.errors import LinkInPlaceOfFile
from paperwatch.core.file_output import make_output_file_group_readable
from paperwatch.core.regular_files import open_lock_file, open_regular_file
from paperwatch.models.inference_lock import hold_inference_lock
from paperwatch.pipeline.reporting.publication_lock import hold_report_publication_lock
from paperwatch.storage.process_liveness import is_process_token_alive
from paperwatch.storage.request_inbox import open_request_inbox

VICTIM_TEXT = "the victim's own content\n"


@pytest.fixture
def victim(tmp_path: Path) -> Path:
    victim_path = tmp_path / "victim.txt"
    victim_path.write_text(VICTIM_TEXT)
    victim_path.chmod(0o600)
    return victim_path


def plant_link(link_path: Path, target: Path) -> Path:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(target, link_path)
    return link_path


def assert_untouched(victim_path: Path) -> None:
    assert victim_path.read_text() == VICTIM_TEXT
    assert stat.S_IMODE(victim_path.stat().st_mode) == 0o600


def test_the_scheduler_lock_refuses_a_link_and_leaves_its_target_alone(tmp_path, victim):
    lock_path = plant_link(tmp_path / "state" / "scheduler.lock", victim)
    supervisor = Supervisor.__new__(Supervisor)
    supervisor.settings = SupervisorSettings(
        schedule=None,  # type: ignore[arg-type]  # the lock reads only lock_path
        report=None,  # type: ignore[arg-type]
        pause_worker_for_report=False,
        dashboard_arguments=None,
        logs_dir=tmp_path / "state" / "logs",
        lock_path=lock_path,
    )
    with pytest.raises(LinkInPlaceOfFile, match="scheduler.lock"), supervisor._single_instance_lock():
        pass
    assert_untouched(victim)


@pytest.mark.parametrize(
    "hold_lock",
    [
        lambda path: hold_report_publication_lock(path),
        lambda path: hold_inference_lock(path, maximum_wait_seconds=0.1),
    ],
    ids=["report publication", "inference"],
)
def test_lock_files_refuse_a_link(tmp_path, victim, hold_lock):
    lock_path = plant_link(tmp_path / "state" / "x.lock", victim)
    with pytest.raises(LinkInPlaceOfFile, match="x.lock"), hold_lock(lock_path):
        pass
    assert_untouched(victim)


def test_a_service_log_is_never_appended_through_a_link_and_the_refusal_is_reported_once(tmp_path, victim, caplog):
    log_path = plant_link(tmp_path / "state" / "logs" / "worker.log", victim)
    log = RotatingRedactedLog(log_path, maximum_bytes=10_000, kept_old_files=2)
    with caplog.at_level(logging.WARNING):
        log.write_line("first line")
        log.write_line("second line")
    log.close()
    assert_untouched(victim)
    assert caplog.text.count("worker.log") == 1


def test_an_existing_note_behind_a_link_keeps_its_targets_mode(tmp_path, victim, caplog):
    note_path = plant_link(tmp_path / "output" / "papers" / "note.md", victim)
    with caplog.at_level(logging.WARNING):
        make_output_file_group_readable(note_path)
    assert_untouched(victim)
    assert "note.md" in caplog.text


def test_an_own_note_still_becomes_group_readable(tmp_path):
    note_path = tmp_path / "note.md"
    note_path.write_text("note")
    note_path.chmod(0o600)
    make_output_file_group_readable(note_path)
    assert stat.S_IMODE(note_path.stat().st_mode) == 0o640


def test_the_request_inbox_is_not_created_through_a_link(tmp_path, victim):
    inbox_path = plant_link(tmp_path / "state" / "inbox" / "requests.sqlite3", tmp_path / "missing-target")
    with pytest.raises(LinkInPlaceOfFile, match="requests.sqlite3"):
        open_request_inbox(inbox_path, create=True)
    assert not (tmp_path / "missing-target").exists()


def test_a_process_lock_behind_a_link_counts_as_no_live_process(tmp_path, victim):
    plant_link(tmp_path / "run" / "token.lock", victim)
    assert is_process_token_alive(tmp_path / "run", "token") is False
    assert_untouched(victim)


def test_a_named_pipe_in_place_of_a_lock_is_refused_without_blocking(tmp_path):
    pipe_path = tmp_path / "x.lock"
    os.mkfifo(pipe_path)
    with pytest.raises(LinkInPlaceOfFile, match="not a regular file"):
        open_lock_file(pipe_path)


def test_a_regular_file_opens_as_before(tmp_path):
    descriptor = open_regular_file(tmp_path / "new.lock", os.O_RDWR | os.O_CREAT, 0o640)
    os.close(descriptor)
    assert (tmp_path / "new.lock").is_file()


def test_an_existing_file_behind_a_link_is_not_opened_as_the_request_inbox(tmp_path, victim):
    inbox_path = plant_link(tmp_path / "state" / "inbox" / "requests.sqlite3", victim)
    with pytest.raises(LinkInPlaceOfFile, match="requests.sqlite3"):
        open_request_inbox(inbox_path, create=True)
    assert_untouched(victim)
