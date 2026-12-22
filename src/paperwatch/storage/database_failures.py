"""What a failure of SQLite means for the operator."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from paperwatch.core.errors import DatabaseError

DISK_FULL_HINT = (
    "free some space on the disk that holds the paperwatch home, then try again; what was saved before is still there"
)


def is_disk_full_error(error: BaseException) -> bool:
    """True for SQLite's "database or disk is full". Nothing is wrong with the work whose result was being saved."""
    return isinstance(error, sqlite3.OperationalError) and "disk is full" in str(error)


def database_failure(database_path: Path, action: str, sqlite_error: sqlite3.Error) -> DatabaseError:
    """The error for a SQLite failure that is not "this is the wrong kind of file": a full disk, a permission problem, a
    read-only place, a lock held by another process, or damage, each with the hint that fits."""
    message = str(sqlite_error).lower()
    if is_disk_full_error(sqlite_error):
        hint = DISK_FULL_HINT
    elif "locked" in message or "busy" in message:
        hint = (
            "another paperwatch process holds the database; wait for it to finish, or stop it "
            "(`paperwatch status` shows what is running), then try again"
        )
    elif "readonly" in message or "read-only" in message or "unable to open" in message or "permission" in message:
        hint = (
            "this account cannot read and write the database and the directory that holds it (SQLite needs to write "
            "next to it); check the permissions of the `state` directory and run paperwatch as the account that owns it"
        )
    elif "malformed" in message or "corrupt" in message:
        hint = "the file is damaged; restore it from a backup (`paperwatch backup`) or from the latest copy you have"
    else:
        hint = "check that the file exists, is readable and writable by this account, and is not on a read-only disk"
    return DatabaseError(f"cannot {action} database {database_path}: {sqlite_error}", operator_hint=hint)
