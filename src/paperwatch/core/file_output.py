"""Atomic file writes: temp file on the same filesystem, fsync, then rename. Readers never see half a file.

Reports and notes are written with OUTPUT_FILE_MODE (0640): the worker account owns them and the shared state group
(which the operator belongs to) can read them. `make_output_file_group_readable` gives an existing file of this
account that mode when paperwatch touches it again (a file written by an older version kept mkstemp's private 0600).
The rename replaces a link at the destination instead of writing through it, and the mode change opens the file
without following a link (core/regular_files.py).
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

from paperwatch.core.errors import LinkInPlaceOfFile, OutputWriteError, UnsafeOutputPath
from paperwatch.core.regular_files import open_regular_file

logger = logging.getLogger(__name__)

OUTPUT_FILE_MODE = 0o640  # reports and notes: owner read/write, the shared group (the operator) reads


def require_path_inside(containing_dir: Path, destination_path: Path) -> Path:
    """`destination_path` if it lies inside `containing_dir` once every link in both is resolved; raises
    UnsafeOutputPath otherwise. The final component must be a plain file name ("..", "." and "" are refused); a link
    there is not followed, because the atomic rename replaces the link itself."""
    if destination_path.name in ("", ".", ".."):
        raise UnsafeOutputPath(f"{destination_path} is not a file name")
    resolved_containing_dir = containing_dir.resolve()
    resolved_parent = destination_path.parent.resolve()
    if not (resolved_parent / destination_path.name).is_relative_to(resolved_containing_dir):
        raise UnsafeOutputPath(f"{destination_path} would be written outside {containing_dir}")
    return destination_path


def write_bytes_atomically(
    destination_path: Path, file_bytes: bytes, *, file_mode: int | None = None, containing_dir: Path | None = None
) -> None:
    """`file_mode` (e.g. 0o640) is applied before the rename; by default the file keeps mkstemp's private 0600. With
    `containing_dir`, the path is proven to lie inside that directory (require_path_inside) before any directory is
    created and again after, so the file is never written elsewhere; leave it out only for a path the operator named."""
    if containing_dir is not None:
        require_path_inside(containing_dir, destination_path)
    try:
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        if containing_dir is not None:
            require_path_inside(containing_dir, destination_path)
        temporary_fd, temporary_path = tempfile.mkstemp(
            dir=destination_path.parent, prefix=f".{destination_path.name}.", suffix=".tmp"
        )
        try:
            with os.fdopen(temporary_fd, "wb") as temporary_file:
                temporary_file.write(file_bytes)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            if file_mode is not None:
                os.chmod(temporary_path, file_mode)
            os.replace(temporary_path, destination_path)
        except BaseException:
            Path(temporary_path).unlink(missing_ok=True)
            raise
    except OSError as write_error:
        raise OutputWriteError(f"cannot write {destination_path}: {write_error}") from write_error


def write_output_file_atomically(destination_path: Path, file_bytes: bytes, *, containing_dir: Path) -> None:
    """A report or note: atomic, inside `containing_dir` (its directory under the output directory), and readable by
    the shared group (OUTPUT_FILE_MODE)."""
    write_bytes_atomically(destination_path, file_bytes, file_mode=OUTPUT_FILE_MODE, containing_dir=containing_dir)


def make_output_file_group_readable(file_path: Path) -> None:
    """Give an existing report or note OUTPUT_FILE_MODE if this account owns it. Best effort: never fails. A link or
    other non-regular file at `file_path` is left alone (and logged): its target's mode is never changed."""
    try:
        descriptor = open_regular_file(file_path, os.O_RDONLY)
    except LinkInPlaceOfFile as refused:
        logger.warning("%s", refused)
        return
    except OSError:
        return
    try:
        file_status = os.fstat(descriptor)
        if file_status.st_uid == os.geteuid() and (file_status.st_mode & 0o777) != OUTPUT_FILE_MODE:
            os.fchmod(descriptor, OUTPUT_FILE_MODE)
    except OSError:
        pass
    finally:
        os.close(descriptor)
