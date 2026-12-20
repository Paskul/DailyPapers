"""The log file of one command that `paperwatch run` starts: `<state>/logs/<command>.log`, rotated by size.

Every line passes through the service log redaction (paperwatch.security.log_redaction) before it is written, so the
file holds no keys, signed URLs, or long quoted paper or model text, exactly like a systemd journal line. When the file
would grow past its size limit it becomes `<command>.log.1`, the older files move up by one, and the oldest beyond
the kept number is deleted.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import IO

from paperwatch.core.clock import utc_now_timestamp
from paperwatch.core.errors import LinkInPlaceOfFile
from paperwatch.core.regular_files import open_regular_file
from paperwatch.security.log_redaction import redact_service_log_text

LOGGER = logging.getLogger(__name__)
LOG_FILE_MODE = 0o640
LOGS_DIR_MODE = 0o750


class RotatingRedactedLog:
    """Append-only, thread-safe, redacted, size-rotated log file. Writing never raises: a full disk loses lines, not
    the supervisor. A link or other non-regular file at the log's path is never written through: its lines are lost
    and one warning names the path."""

    def __init__(self, log_path: Path, *, maximum_bytes: int, kept_old_files: int) -> None:
        self.log_path = log_path
        self.maximum_bytes = maximum_bytes
        self.kept_old_files = kept_old_files
        self._lock = threading.Lock()
        self._stream: IO[str] | None = None
        self._refusal_reported = False

    def write_line(self, text: str) -> str:
        """Append one line, stamped with the time it is written; returns the redacted text (without the stamp)."""
        redacted_text = redact_service_log_text(text.rstrip())
        line = f"{utc_now_timestamp()} {redacted_text}\n"
        with self._lock:
            try:
                stream = self._open_stream()
                if stream.tell() and stream.tell() + len(line.encode("utf-8")) > self.maximum_bytes:
                    self._rotate()
                    stream = self._open_stream()
                stream.write(line)
                stream.flush()
            except OSError:
                pass
            except LinkInPlaceOfFile as refused:
                if not self._refusal_reported:  # once, so a planted link cannot flood the supervisor's output
                    self._refusal_reported = True
                    LOGGER.warning("%s", refused)
        return redacted_text

    def close(self) -> None:
        with self._lock:
            if self._stream is not None:
                self._stream.close()
                self._stream = None

    def _open_stream(self) -> IO[str]:
        if self._stream is None:
            self.log_path.parent.mkdir(mode=LOGS_DIR_MODE, parents=True, exist_ok=True)
            descriptor = open_regular_file(self.log_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, LOG_FILE_MODE)
            self._stream = os.fdopen(descriptor, "a", encoding="utf-8")
        return self._stream

    def _rotate(self) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None
        oldest_path = self._numbered_path(self.kept_old_files)
        oldest_path.unlink(missing_ok=True)
        for number in range(self.kept_old_files - 1, 0, -1):
            numbered_path = self._numbered_path(number)
            if numbered_path.exists():
                numbered_path.replace(self._numbered_path(number + 1))
        if self.kept_old_files > 0:
            self.log_path.replace(self._numbered_path(1))
        else:
            self.log_path.unlink(missing_ok=True)

    def _numbered_path(self, number: int) -> Path:
        return self.log_path.with_name(f"{self.log_path.name}.{number}")


def copy_stream_into_log(
    stream: IO[bytes] | None, log: RotatingRedactedLog, on_line: Callable[[str], None] | None = None
) -> None:
    """Read a child's output line by line until it closes, writing each line to `log` as it arrives (the child runs
    unbuffered, so a line's time stamp is the time it was printed). `on_line` also receives each redacted line, e.g.
    for the terminal. Runs on its own thread."""
    if stream is None:
        return
    with stream:
        for raw_line in stream:
            redacted_text = log.write_line(raw_line.decode("utf-8", errors="replace"))
            if on_line is not None:
                try:
                    on_line(redacted_text)
                except Exception:  # noqa: BLE001, S110  # a broken terminal must not stop the copy into the log
                    pass
