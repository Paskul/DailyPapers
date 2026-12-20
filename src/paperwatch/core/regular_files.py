"""Open the files paperwatch writes in its state and output directories without following a link.

Another account may be able to create entries in those directories (the shared state group of the hardened
deployment, an output directory others can write or sync into). A link placed where a lock, log, inbox or note is
expected would otherwise make paperwatch truncate, append to or change the mode of the file it points at. So every
such file is opened with O_NOFOLLOW (the kernel refuses a link at the final path component, with no window between a
check and the open), and the open file must be a regular file; anything else raises LinkInPlaceOfFile naming the
path. O_NONBLOCK keeps a named pipe placed there from blocking the open; it changes nothing for a regular file.
"""

from __future__ import annotations

import errno
import os
import stat
from pathlib import Path

from paperwatch.core.errors import LinkInPlaceOfFile

# FreeBSD reports a refused link as EMLINK, Linux and macOS as ELOOP.
LINK_REFUSED_ERRNOS = frozenset({errno.ELOOP, errno.EMLINK})


def open_regular_file(file_path: Path, flags: int, mode: int = 0o600) -> int:
    """os.open(file_path, flags, mode) that never follows a link at the final component and returns a descriptor of
    a regular file only. Raises LinkInPlaceOfFile for a link or another kind of file, OSError for anything else."""
    try:
        descriptor = os.open(file_path, flags | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK, mode)
    except OSError as open_error:
        if open_error.errno in LINK_REFUSED_ERRNOS:
            raise LinkInPlaceOfFile(file_path, "a symbolic link") from None
        if open_error.errno == errno.ENXIO:  # a named pipe without a reader, opened for writing
            raise LinkInPlaceOfFile(file_path, "not a regular file") from None
        raise
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise LinkInPlaceOfFile(file_path, "not a regular file")
        os.set_blocking(descriptor, True)
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


def open_lock_file(file_path: Path, mode: int = 0o666) -> int:
    """A lock file, created if missing (by default with the permissions the umask leaves, as open(..., "a") would),
    opened for appending; its content is never changed."""
    return open_regular_file(file_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, mode)
