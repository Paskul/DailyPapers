"""Which paperwatch processes are alive, told by lock files instead of process ids.

Every command that writes the activity log takes a random process token when it starts and holds an exclusive
`flock` on `<state>/run/<token>.lock` for as long as it lives. The operating system releases that lock when the
process ends in any way (exit, crash, SIGKILL, reboot), so a reader that can take a shared lock on the file knows
its owner is gone. The activity log stores the token with each row (paperwatch.storage.activity_log).

This works the same on Linux and macOS and needs no `/proc`. It is not fooled by a process id that the system has
reused for another program (the token is random), nor by a reboot (locks do not survive one).

A lock file is created under a temporary `.claiming` name, locked, and only then renamed to its final name, so a
process that removes stale lock files can never remove the file of a process that is still starting. The next
command that starts removes the lock files of processes that have ended.
"""

from __future__ import annotations

import atexit
import errno
import fcntl
import logging
import os
import secrets
import time
from pathlib import Path

from paperwatch.core.errors import LinkInPlaceOfFile
from paperwatch.core.regular_files import open_regular_file

LOGGER = logging.getLogger(__name__)

LOCK_FILE_SUFFIX = ".lock"
CLAIMING_FILE_SUFFIX = ".claiming"
PROCESS_TOKEN_BYTES = 12
# A `.claiming` file older than this belongs to a process that died between creating and renaming it.
ABANDONED_CLAIM_SECONDS = 60.0
LOCK_FILE_MAXIMUM_BYTES = 32  # it holds one process id
# Group read and write: in the hardened deployment the collector, the worker, and the operator's dashboard share these.
RUN_DIR_MODE = 0o770
LOCK_FILE_MODE = 0o660

_process_token = "p" + secrets.token_hex(PROCESS_TOKEN_BYTES)
_process_token_owner_pid = os.getpid()
_held_lock_descriptors: dict[Path, int] = {}


def current_process_token() -> str:
    """This process's token. A forked child gets a fresh one, so it is never mistaken for its parent."""
    global _process_token, _process_token_owner_pid
    if _process_token_owner_pid != os.getpid():
        _process_token = "p" + secrets.token_hex(PROCESS_TOKEN_BYTES)
        _process_token_owner_pid = os.getpid()
        _held_lock_descriptors.clear()  # the inherited descriptors hold the parent's locks, not ours
    return _process_token


def claim_process_token(run_dir: Path) -> str:
    """Hold this process's lock file in `run_dir` for the rest of its life, after removing stale ones. Idempotent.

    Never raises: if the lock cannot be taken (a read-only home), the process still runs, and readers will show its
    unfinished steps as interrupted."""
    token = current_process_token()
    run_dir = run_dir.resolve()
    if run_dir in _held_lock_descriptors:
        return token
    try:
        run_dir.mkdir(mode=RUN_DIR_MODE, parents=True, exist_ok=True)
        remove_stale_lock_files(run_dir)
        claiming_path = run_dir / f"{token}{CLAIMING_FILE_SUFFIX}"
        descriptor = open_regular_file(claiming_path, os.O_RDWR | os.O_CREAT, LOCK_FILE_MODE)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.write(descriptor, f"{os.getpid()}\n".encode("ascii"))
            os.replace(claiming_path, run_dir / f"{token}{LOCK_FILE_SUFFIX}")
        except OSError:
            os.close(descriptor)
            raise
    except (OSError, LinkInPlaceOfFile) as claim_error:
        LOGGER.warning("could not take the process lock in %s: %s", run_dir, claim_error)
        return token
    _held_lock_descriptors[run_dir] = descriptor
    atexit.register(release_process_token, run_dir)  # a clean exit removes its file; a crash leaves it for cleanup
    return token


def release_process_token(run_dir: Path) -> None:
    """Give up this process's lock in `run_dir` and remove the file (a clean exit; a crash leaves it for cleanup)."""
    descriptor = _held_lock_descriptors.pop(run_dir.resolve(), None)
    if descriptor is None:
        return
    try:
        (run_dir.resolve() / f"{current_process_token()}{LOCK_FILE_SUFFIX}").unlink(missing_ok=True)
    except OSError:
        pass
    os.close(descriptor)


def is_process_token_alive(run_dir: Path, token: str | None) -> bool:
    """True while the process that took `token` still holds its lock. False for a missing token or lock file: a
    process that could not take its lock cannot be told apart from one that ended."""
    if not token or "/" in token or token.startswith("."):
        return False
    return _read_held_lock_file(run_dir / f"{token}{LOCK_FILE_SUFFIX}") is not None


def find_live_process_ids(run_dir: Path) -> list[int]:
    """The process ids of the paperwatch processes that hold a lock file in `run_dir` now, lowest first. The lock says
    that a process is alive; its id is what the process wrote into the file, for a message to the operator."""
    held_contents = (_read_held_lock_file(path) for path in sorted(run_dir.glob(f"*{LOCK_FILE_SUFFIX}")))
    return sorted(int(content) if content.isdigit() else 0 for content in held_contents if content is not None)


def _read_held_lock_file(lock_path: Path) -> str | None:
    """What the owner of the lock file wrote into it while it holds the lock, and None once it has ended."""
    try:
        descriptor = open_regular_file(lock_path, os.O_RDONLY)
    except (OSError, LinkInPlaceOfFile):
        return None
    try:
        fcntl.flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except OSError as lock_error:
        if lock_error.errno in (errno.EWOULDBLOCK, errno.EAGAIN):
            return os.read(descriptor, LOCK_FILE_MAXIMUM_BYTES).decode("ascii", errors="replace").strip()
    finally:
        os.close(descriptor)  # closing also drops a shared lock taken above
    return None


def remove_stale_lock_files(run_dir: Path) -> int:
    """Remove the lock files of processes that have ended. Returns how many were removed. Never raises."""
    removed_count = 0
    try:
        candidate_paths = list(run_dir.iterdir())
    except OSError:
        return 0
    for candidate_path in candidate_paths:
        if candidate_path.suffix == CLAIMING_FILE_SUFFIX:
            try:
                if time.time() - candidate_path.stat().st_mtime < ABANDONED_CLAIM_SECONDS:
                    continue  # a process may be starting right now
            except OSError:
                continue
        elif candidate_path.suffix != LOCK_FILE_SUFFIX:
            continue
        removed_count += _remove_if_unlocked(candidate_path)
    return removed_count


def _remove_if_unlocked(lock_path: Path) -> int:
    try:
        descriptor = open_regular_file(lock_path, os.O_RDONLY)
    except (OSError, LinkInPlaceOfFile):
        return 0
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock_path.unlink()
    except OSError:
        return 0  # held by a live process, or not ours to remove
    finally:
        os.close(descriptor)
    return 1
