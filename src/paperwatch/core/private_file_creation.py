"""Create files and directories that other accounts cannot read: the home, its configuration, the topics file, and
the database with its companion files hold the private research questions.

Each helper creates only what does not exist yet, and never widens anything: an existing file or directory keeps the
mode its owner gave it, and the process umask can only take more access away. (SQLite gives its -wal and -shm files
the mode of the database file, so a private database keeps private companions.) The hardened deployment widens the
modes it needs afterwards (deploy/setup_service_accounts.sh).
"""

from __future__ import annotations

import os
from pathlib import Path

PRIVATE_DIRECTORY_MODE = 0o700
PRIVATE_FILE_MODE = 0o600


def create_private_directory(directory_path: Path) -> bool:
    """Create the directory (owner only) and any missing parents (default mode). False if it already existed."""
    if directory_path.exists():
        return False
    directory_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        directory_path.mkdir(mode=PRIVATE_DIRECTORY_MODE)
    except FileExistsError:
        return False
    return True


def write_new_private_text_file(file_path: Path, text: str) -> bool:
    """Write a new file readable by its owner only. False, and nothing written, if the file already exists."""
    try:
        descriptor = os.open(file_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, PRIVATE_FILE_MODE)
    except FileExistsError:
        return False
    with os.fdopen(descriptor, "w", encoding="utf-8") as new_file:
        new_file.write(text)
    return True


def create_private_empty_file(file_path: Path) -> bool:
    """Create an empty owner-only file unless one exists (e.g. the database before SQLite opens it)."""
    try:
        os.close(os.open(file_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, PRIVATE_FILE_MODE))
    except FileExistsError:
        return False
    return True
