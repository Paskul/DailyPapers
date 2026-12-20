"""Files holding a secret (an API key) must be private to the account that reads them: a regular file, owned by the
running account, with no access for its group or other accounts. The collector's credentials file is checked here
too (providers/collector_credentials.py)."""

from __future__ import annotations

import os
import stat
from pathlib import Path

from paperwatch.core.errors import ConfigurationError


def require_private_secret_file(secret_path: Path, *, what: str, owner_account: str) -> None:
    """Raise ConfigurationError if `secret_path` is not a regular file owned by this account with mode 0600 or
    stricter. `what` names the file in the message ("api_key_file of [models.hosted]"); `owner_account` names the
    account that should own it ("the account that runs the worker"). A missing file raises too."""
    try:
        file_status = secret_path.stat()
    except FileNotFoundError:
        raise ConfigurationError(
            f"{what} {secret_path} does not exist",
            operator_hint=f"create it with the key on one line, owned by {owner_account}, then run: chmod 600 "
            f"{secret_path}",
        ) from None
    except OSError as stat_error:
        raise ConfigurationError(f"{what} {secret_path} cannot be checked: {stat_error.strerror}") from None
    if not stat.S_ISREG(file_status.st_mode):
        raise ConfigurationError(f"{what} {secret_path} is not a regular file")
    if file_status.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise ConfigurationError(
            f"{what} {secret_path} is accessible to other accounts (mode {stat.S_IMODE(file_status.st_mode):04o})",
            operator_hint=f"run: chmod 600 {secret_path} (as {owner_account})",
        )
    if file_status.st_uid != os.geteuid():
        raise ConfigurationError(
            f"{what} {secret_path} belongs to another account (uid {file_status.st_uid}); it must belong to "
            f"{owner_account}",
            operator_hint=f"run: chown <account> {secret_path} && chmod 600 {secret_path}, with <account> "
            f"{owner_account}",
        )
