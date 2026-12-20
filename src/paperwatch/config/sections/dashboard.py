"""[dashboard]: who may read and steer paperwatch from the dashboard page, and where its requests wait.

What a visitor who is not signed in may read is `viewer_access` (results, status or none). Writing, and every
private field, needs an operator, and both ways to become one are off by default: a Tailscale login named in
`tailscale_logins` (believed only behind `tailscale serve` on loopback, and only when the connection is proved to
come from Tailscale's daemon), or the operator token that `paperwatch dashboard token` prints.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from paperwatch.core.errors import ConfigurationError

INBOX_DIR_NAME = "inbox"  # under the state directory; the only place the dashboard process writes
INBOX_FILE_NAME = "requests.sqlite3"
DASHBOARD_CREDENTIALS_DIR_NAME = "dashboard"  # under the state directory; written by `paperwatch dashboard token`
OPERATOR_TOKEN_FILE_NAME = "operator_token.json"  # noqa: S105  # a file name, not a secret

MINIMUM_SESSION_HOURS, MAXIMUM_SESSION_HOURS = 0.25, 24.0 * 30
MAXIMUM_TAILSCALE_LOGINS = 20
# A Tailscale login as the `Tailscale-User-Login` header carries it: an e-mail address or a GitHub-style
# `name@github`. Kept strict, because a login becomes the `dashboard:<login>` author of a change.
TAILSCALE_LOGIN_PATTERN = re.compile(r"^[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,190}$")
ACCOUNT_NAME_PATTERN = re.compile(r"^[a-z_][a-z0-9_.-]{0,31}$")
MAXIMUM_ALLOWED_HOST_NAMES = 20
HOST_NAME_PATTERN = re.compile(
    r"^(?=.{1,253}$)[A-Za-z0-9](?:[A-Za-z0-9-]{0,62})(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,62}))*\.?$"
)


class ViewerAccess(StrEnum):
    """What a visitor who is not signed in as the operator may read."""

    RESULTS = "results"  # everything but private fields: papers, readings, reports, topics by key, activity
    STATUS = "status"  # what the pipeline is doing: counts, schedule, health; no titles, report text or topic keys
    NONE = "none"  # nothing: only the page itself and its sign-in answer


@dataclass(frozen=True)
class DashboardSettings:
    """Sign-in for writes from the dashboard page (module docstring)."""

    tailscale_logins: tuple[str, ...] = ()  # e.g. ("name@example.com"); empty: no Tailscale identity may write
    session_hours: float = 24.0  # how long a sign-in with the operator token lasts
    viewer_access: str = ViewerAccess.RESULTS.value  # ViewerAccess: what a visitor who is not signed in may read
    allowed_host_names: tuple[str, ...] = ()  # more names the page may be opened under, as --allow-host adds
    tailscale_daemon_account: str = "root"  # the account tailscaled runs as: only its connections carry the identity
    # Believe the identity header without proving that the connection comes from tailscaled: every local account and
    # process on this machine can then act as the operator. Only for a machine where nothing else runs.
    trust_tailscale_header_from_any_local_process: bool = False

    @property
    def viewer_access_level(self) -> ViewerAccess:
        return ViewerAccess(self.viewer_access)


def validate_dashboard_settings(dashboard_settings: DashboardSettings) -> None:
    if len(dashboard_settings.tailscale_logins) > MAXIMUM_TAILSCALE_LOGINS:
        raise ConfigurationError(f"dashboard.tailscale_logins may name at most {MAXIMUM_TAILSCALE_LOGINS} logins")
    for login in dashboard_settings.tailscale_logins:
        if not TAILSCALE_LOGIN_PATTERN.match(login):
            raise ConfigurationError(
                f"dashboard.tailscale_logins: {login[:80]!r} is not a Tailscale login",
                operator_hint="write the login as Tailscale shows it, e.g. name@example.com",
            )
    if dashboard_settings.viewer_access not in tuple(ViewerAccess):
        raise ConfigurationError(
            f"dashboard.viewer_access must be one of {', '.join(ViewerAccess)}, not {dashboard_settings.viewer_access[:40]!r}"
        )
    if len(dashboard_settings.allowed_host_names) > MAXIMUM_ALLOWED_HOST_NAMES:
        raise ConfigurationError(f"dashboard.allowed_host_names may name at most {MAXIMUM_ALLOWED_HOST_NAMES} names")
    for host_name in dashboard_settings.allowed_host_names:
        if not HOST_NAME_PATTERN.match(host_name):
            raise ConfigurationError(
                f"dashboard.allowed_host_names: {host_name[:80]!r} is not a host name",
                operator_hint="write a name as the browser's address bar shows it, e.g. machine.example.ts.net",
            )
    if not ACCOUNT_NAME_PATTERN.match(dashboard_settings.tailscale_daemon_account):
        raise ConfigurationError(
            f"dashboard.tailscale_daemon_account: {dashboard_settings.tailscale_daemon_account[:40]!r} is not an "
            "account name",
            operator_hint="name the account tailscaled runs as (root unless you changed it)",
        )
    if not MINIMUM_SESSION_HOURS <= dashboard_settings.session_hours <= MAXIMUM_SESSION_HOURS:
        raise ConfigurationError(
            f"dashboard.session_hours must be between {MINIMUM_SESSION_HOURS:g} and {MAXIMUM_SESSION_HOURS:g}"
        )


def request_inbox_path(state_dir: Path) -> Path:
    """The request inbox: requests from the dashboard wait here until the pipeline applies them."""
    return state_dir / INBOX_DIR_NAME / INBOX_FILE_NAME


def operator_token_path(state_dir: Path) -> Path:
    """The salted hash of the operator token and the key that signs dashboard sessions."""
    return state_dir / DASHBOARD_CREDENTIALS_DIR_NAME / OPERATOR_TOKEN_FILE_NAME
