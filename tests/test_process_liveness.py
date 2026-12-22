"""Telling a running paperwatch process from one that ended, by lock files: crashes, reused process ids, restarts
and reboots, on Linux and macOS alike (no /proc)."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from paperwatch.storage.process_liveness import (
    CLAIMING_FILE_SUFFIX,
    LOCK_FILE_SUFFIX,
    claim_process_token,
    current_process_token,
    find_live_process_ids,
    is_process_token_alive,
    release_process_token,
    remove_stale_lock_files,
)

SOURCE_DIR = Path(__file__).parent.parent / "src"

CHILD_THAT_CLAIMS_AND_WAITS = """
import sys, time
from pathlib import Path
from paperwatch.storage.process_liveness import claim_process_token
print(claim_process_token(Path(sys.argv[1])), flush=True)
time.sleep(60)
"""


def start_claiming_child(run_dir: Path) -> tuple[subprocess.Popen[str], str]:
    child = subprocess.Popen(
        [sys.executable, "-c", CHILD_THAT_CLAIMS_AND_WAITS, str(run_dir)],
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONPATH": str(SOURCE_DIR)},
    )
    assert child.stdout is not None
    token = child.stdout.readline().strip()
    assert token.startswith("p")
    return child, token


def test_a_process_is_alive_while_it_runs_and_dead_once_it_is_killed(tmp_path):
    run_dir = tmp_path / "run"
    child, token = start_claiming_child(run_dir)
    try:
        assert is_process_token_alive(run_dir, token)
        assert find_live_process_ids(run_dir) == [child.pid]
    finally:
        child.send_signal(signal.SIGKILL)  # a crash: no cleanup code runs
        child.wait(timeout=10)
    assert (run_dir / f"{token}{LOCK_FILE_SUFFIX}").exists()  # the file stays behind ...
    assert not is_process_token_alive(run_dir, token)  # ... but its lock went with the process
    assert find_live_process_ids(run_dir) == []
    assert find_live_process_ids(tmp_path / "no such directory") == []


def test_a_reused_process_id_does_not_make_a_dead_step_look_alive(tmp_path):
    run_dir = tmp_path / "run"
    claim_process_token(run_dir)
    try:
        # This test process is alive, and a row could carry its pid; only its own token counts.
        assert is_process_token_alive(run_dir, current_process_token())
        assert not is_process_token_alive(run_dir, "p" + "0" * 24)
        assert not is_process_token_alive(run_dir, None)
        assert not is_process_token_alive(run_dir, "../escape")
    finally:
        release_process_token(run_dir)


def test_a_lock_file_left_by_a_reboot_reads_as_dead_and_the_next_start_removes_it(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    leftover_token = "p" + "1" * 24
    (run_dir / f"{leftover_token}{LOCK_FILE_SUFFIX}").write_text("123\n")  # nobody holds it after a reboot
    assert not is_process_token_alive(run_dir, leftover_token)
    child, token = start_claiming_child(run_dir)  # the next command that starts cleans up
    try:
        assert not (run_dir / f"{leftover_token}{LOCK_FILE_SUFFIX}").exists()
        assert is_process_token_alive(run_dir, token)
        assert remove_stale_lock_files(run_dir) == 0  # a live process's file is never removed
        assert (run_dir / f"{token}{LOCK_FILE_SUFFIX}").exists()
    finally:
        child.kill()
        child.wait(timeout=10)


def test_a_restarted_command_gets_a_new_token_and_its_predecessor_stays_dead(tmp_path):
    run_dir = tmp_path / "run"
    first_child, first_token = start_claiming_child(run_dir)
    first_child.kill()
    first_child.wait(timeout=10)
    second_child, second_token = start_claiming_child(run_dir)
    try:
        assert second_token != first_token
        assert is_process_token_alive(run_dir, second_token)
        assert not is_process_token_alive(run_dir, first_token)
    finally:
        second_child.kill()
        second_child.wait(timeout=10)


def test_a_fresh_claiming_file_is_left_alone_and_an_abandoned_one_is_removed(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    starting_path = run_dir / f"p_starting{CLAIMING_FILE_SUFFIX}"
    starting_path.write_text("")
    abandoned_path = run_dir / f"p_abandoned{CLAIMING_FILE_SUFFIX}"
    abandoned_path.write_text("")
    an_hour_ago = time.time() - 3600
    os.utime(abandoned_path, (an_hour_ago, an_hour_ago))
    assert remove_stale_lock_files(run_dir) == 1
    assert starting_path.exists() and not abandoned_path.exists()


def test_claiming_is_idempotent_and_a_clean_release_removes_the_file(tmp_path):
    run_dir = tmp_path / "run"
    assert claim_process_token(run_dir) == claim_process_token(run_dir) == current_process_token()
    lock_path = run_dir / f"{current_process_token()}{LOCK_FILE_SUFFIX}"
    assert lock_path.exists()
    release_process_token(run_dir)
    assert not lock_path.exists()
    assert not is_process_token_alive(run_dir, current_process_token())


def test_a_home_that_cannot_hold_locks_does_not_stop_the_command(tmp_path):
    blocked_parent = tmp_path / "not-a-directory"
    blocked_parent.write_text("")
    assert claim_process_token(blocked_parent / "run") == current_process_token()
    assert not is_process_token_alive(blocked_parent / "run", current_process_token())
