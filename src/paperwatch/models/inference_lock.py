"""Cross-process inference slots: exclusive flocks on files under state/.

A local model has one slot (one request at a time across every role and every paperwatch process); a hosted model
has one slot file per allowed concurrent request. The kernel releases a lock automatically if its holder dies, so a
crashed worker can never wedge the queue.
"""

from __future__ import annotations

import fcntl
import os
import time
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path

from paperwatch.core.errors import InferenceLockTimeout
from paperwatch.core.regular_files import open_lock_file
from paperwatch.core.worker_stop import raise_if_stop_requested

LOCK_RETRY_INTERVAL_SECONDS = 0.5


@contextmanager
def hold_inference_lock(lock_file_path: Path, maximum_wait_seconds: float) -> Iterator[None]:
    """Hold the one slot at `lock_file_path`."""
    with hold_one_inference_slot((lock_file_path,), maximum_wait_seconds):
        yield


@contextmanager
def hold_one_inference_slot(slot_file_paths: Sequence[Path], maximum_wait_seconds: float) -> Iterator[Path]:
    """Hold whichever of `slot_file_paths` is free first; wait up to `maximum_wait_seconds` for one. Yields the slot."""
    with ExitStack() as open_files:
        slot_files = [
            open_files.enter_context(os.fdopen(open_lock_file(slot_path), "a")) for slot_path in slot_file_paths
        ]
        wait_deadline = time.monotonic() + maximum_wait_seconds
        while True:
            for slot_path, slot_file in zip(slot_file_paths, slot_files, strict=True):
                try:
                    fcntl.flock(slot_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                try:
                    yield slot_path
                finally:
                    fcntl.flock(slot_file.fileno(), fcntl.LOCK_UN)
                return
            # A job thread of a concurrent worker is not interrupted by the stop signal; it gives up its wait here.
            raise_if_stop_requested("an inference slot became free")
            if time.monotonic() >= wait_deadline:
                raise InferenceLockTimeout(
                    f"waited {maximum_wait_seconds:.0f} s for an inference slot ({slot_file_paths[0].name}"
                    f"{f' and {len(slot_file_paths) - 1} more' if len(slot_file_paths) > 1 else ''}); other "
                    "paperwatch work is still using the model"
                ) from None
            time.sleep(LOCK_RETRY_INTERVAL_SECONDS)
