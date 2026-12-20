"""`doctor`'s check that other accounts cannot read the home's private files: the home, config.toml, topics.toml,
the state directory, and the database with its -wal and -shm files hold the private research questions.

A path counts as readable by others when its "other" bits grant read (or, on a directory, read or traverse), or when
its group bits do and the group has a member besides the owner. The hardened deployment's shared state group
([access] shared_state_group) is meant to read: its access is not reported. Windows has no such modes: the check is
skipped there.
"""

from __future__ import annotations

import os
import shlex
import stat
from pathlib import Path

from paperwatch.app.context import AppContext
from paperwatch.config import CONFIG_FILE_NAME, TOPICS_FILE_NAME
from paperwatch.interfaces.cli.commands.check_results import PASS, SKIP, WARN, CheckResult

READ_BITS_OF_A_FILE = (stat.S_IROTH, stat.S_IRGRP)
READ_BITS_OF_A_DIRECTORY = (stat.S_IROTH | stat.S_IXOTH, stat.S_IRGRP | stat.S_IXGRP)


def check_home_privacy(app: AppContext) -> list[CheckResult]:
    """One result: PASS, or WARN naming every private path others can read, with the chmod that fixes it."""
    if os.name != "posix":
        return [CheckResult("paths", "home privacy", SKIP, "file modes are not checked on this system")]
    app_config = app.config
    private_paths = [
        app_config.home_dir,
        app_config.home_dir / CONFIG_FILE_NAME,
        app_config.home_dir / TOPICS_FILE_NAME,
        app_config.state_dir,
        app_config.database_path,
        app_config.database_path.with_name(app_config.database_path.name + "-wal"),
        app_config.database_path.with_name(app_config.database_path.name + "-shm"),
    ]
    shared_group_id = _group_id_of(app_config.access.shared_state_group)
    readable_paths = [path for path in private_paths if _others_can_read(path, shared_group_id)]
    if not readable_paths:
        return [CheckResult("paths", "home privacy", PASS, "other accounts cannot read the home's private files")]
    return [
        CheckResult(
            "paths",
            "home privacy",
            WARN,
            "other accounts can read "
            + ", ".join(str(path) for path in readable_paths)
            + " (they hold your research questions)",
            hint="chmod go-rwx " + " ".join(shlex.quote(str(path)) for path in readable_paths),
        )
    ]


def _others_can_read(path: Path, shared_group_id: int | None) -> bool:
    try:
        path_status = path.lstat()
    except OSError:
        return False
    other_bits, group_bits = READ_BITS_OF_A_DIRECTORY if stat.S_ISDIR(path_status.st_mode) else READ_BITS_OF_A_FILE
    if path_status.st_mode & other_bits:
        return True
    if not path_status.st_mode & group_bits or path_status.st_gid == shared_group_id:
        return False
    return _group_has_other_members(path_status.st_gid, path_status.st_uid)


def _group_id_of(group_name: str) -> int | None:
    import grp

    try:
        return grp.getgrnam(group_name).gr_gid
    except KeyError:
        return None


def _group_has_other_members(group_id: int, owner_user_id: int) -> bool:
    """True unless the group is the owner's own (no other member, no other account with it as primary group)."""
    import grp
    import pwd

    try:
        group_entry = grp.getgrgid(group_id)
        owner_name = pwd.getpwuid(owner_user_id).pw_name
    except KeyError:
        return True
    if set(group_entry.gr_mem) - {owner_name}:
        return True
    return any(account.pw_gid == group_id and account.pw_uid != owner_user_id for account in pwd.getpwall())
