"""The operator token file (state/dashboard/operator_token.json): the salted hash of the operator token and the key
that signs dashboard sessions. Written only by `paperwatch dashboard token` and `... sign-out-everywhere`, with
mode 0600: run those as the account that runs the dashboard, which is the only account that needs to read it.
The token itself is never stored.

The file lives in `<state>/dashboard/`, where another account may be able to create entries (the shared state group
of the hardened deployment). Like every other state file it is never read through a link (core/regular_files.py),
and it is written only inside the state directory, never where a link in place of `dashboard/` points."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from paperwatch.core.clock import utc_now_timestamp
from paperwatch.core.errors import ConfigurationError, LinkInPlaceOfFile, UnsafeOutputPath
from paperwatch.core.file_output import require_path_inside, write_bytes_atomically
from paperwatch.core.regular_files import open_regular_file
from paperwatch.security.dashboard_credentials import (
    hash_operator_token,
    new_operator_token,
    new_salt,
    new_session_key,
)

TOKEN_FILE_MODE = 0o600
TOKEN_FILE_VERSION = 1


@dataclass(frozen=True)
class OperatorCredentials:
    salt: bytes
    token_sha256: str
    session_key: bytes
    created_at: str


def read_operator_credentials(token_path: Path) -> OperatorCredentials | None:
    """The stored credentials, or None when no token was made (token sign-in is off). A damaged file is an error."""
    try:
        descriptor = open_regular_file(token_path, os.O_RDONLY)
    except FileNotFoundError:
        return None
    except (LinkInPlaceOfFile, OSError) as open_error:
        raise ConfigurationError(
            f"cannot read the dashboard's operator token file {token_path}: {open_error}",
            operator_hint="remove what is there and run `paperwatch dashboard token` to make a new token",
        ) from open_error
    try:
        with os.fdopen(descriptor, "rb") as token_file:
            stored = json.loads(token_file.read().decode("utf-8"))
    except (OSError, ValueError) as read_error:
        raise ConfigurationError(
            f"cannot read the dashboard's operator token file {token_path}: {read_error}",
            operator_hint="run `paperwatch dashboard token` to make a new token",
        ) from read_error
    try:
        return OperatorCredentials(
            salt=bytes.fromhex(stored["salt"]),
            token_sha256=str(stored["token_sha256"]),
            session_key=bytes.fromhex(stored["session_key"]),
            created_at=str(stored["created_at"]),
        )
    except (KeyError, TypeError, ValueError):
        raise ConfigurationError(
            f"the dashboard's operator token file {token_path} is damaged",
            operator_hint="run `paperwatch dashboard token` to make a new token",
        ) from None


def _state_dir_of(token_path: Path) -> Path:
    """The state directory that holds `dashboard/operator_token.json` (config.sections.dashboard)."""
    return token_path.parent.parent


def _write(token_path: Path, credentials: OperatorCredentials) -> None:
    state_dir = _state_dir_of(token_path)
    try:
        require_path_inside(state_dir, token_path)  # before a directory is made where a link points
        token_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    except (UnsafeOutputPath, OSError) as unsafe:
        raise ConfigurationError(
            f"cannot write the dashboard's operator token file {token_path}: {unsafe}",
            operator_hint=f"make {token_path.parent} a plain directory inside {state_dir}, then run the command again",
        ) from unsafe
    payload = {
        "version": TOKEN_FILE_VERSION,
        "salt": credentials.salt.hex(),
        "token_sha256": credentials.token_sha256,
        "session_key": credentials.session_key.hex(),
        "created_at": credentials.created_at,
    }
    try:
        write_bytes_atomically(
            token_path,
            (json.dumps(payload, indent=1) + "\n").encode("utf-8"),
            file_mode=TOKEN_FILE_MODE,
            containing_dir=state_dir,
        )
    except UnsafeOutputPath as unsafe:
        raise ConfigurationError(
            f"cannot write the dashboard's operator token file {token_path}: {unsafe}",
            operator_hint=f"make {token_path.parent} a plain directory inside {state_dir}, then run the command again",
        ) from unsafe


def create_operator_token(token_path: Path) -> str:
    """Make a new token, store its salted hash and a new session key (ending every session), and return the token
    so it can be shown once."""
    token = new_operator_token()
    salt = new_salt()
    _write(
        token_path, OperatorCredentials(salt, hash_operator_token(token, salt), new_session_key(), utc_now_timestamp())
    )
    return token


def end_every_session(token_path: Path) -> bool:
    """Replace the session key so every signed-in page must sign in again. False when there is no token."""
    credentials = read_operator_credentials(token_path)
    if credentials is None:
        return False
    _write(
        token_path,
        OperatorCredentials(credentials.salt, credentials.token_sha256, new_session_key(), credentials.created_at),
    )
    return True


def remove_operator_token(token_path: Path) -> bool:
    """Turn token sign-in off (and end every token session). False when there was no token."""
    try:
        os.remove(token_path)
    except FileNotFoundError:
        return False
    return True
