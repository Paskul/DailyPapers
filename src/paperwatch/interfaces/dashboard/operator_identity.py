"""Who is looking at the dashboard, and whether they may write: an operator, or a viewer.

An operator is established in one of two ways, both off by default ([dashboard] in config.toml), and in both the
request must also carry the session's secret in `X-Paperwatch-Csrf`. A request without it is a viewer's, whatever
cookie or identity it brings: the secret lives only in the page's own origin (sessionStorage), and cookies are not
scoped by port, so a service on another port of the same host can receive the cookie but never the secret.

1. Tailscale identity. `tailscale serve` proxies the tailnet to the dashboard on loopback and adds the
   `Tailscale-User-Login` header. The header is believed only when (a) logins are configured, (b) the server listens
   on a loopback address only, (c) exactly one such header names a configured login, and (d) the connection is proved
   to come from Tailscale's daemon: on Linux, the connecting socket belongs to `tailscale_daemon_account`
   (interfaces.dashboard.peer_socket_owner). Where that cannot be proved (macOS, a sandbox that hides /proc/net/tcp),
   the header is ignored, unless `trust_tailscale_header_from_any_local_process` says to believe any local
   connection. A trusted identity without the secret is a viewer whose session answer offers the secret; the page
   keeps it and sends it from then on (a wall screen does not).
2. The operator token (`paperwatch dashboard token`). Posting it to /api/v1/session sets a signed session cookie
   (HttpOnly, SameSite=Strict, Path=/, Secure over HTTPS) that expires after [dashboard] session_hours, and returns
   the session's secret in the response body, once. No other answer ever contains it. Sign-out ends the session at
   once (the server remembers signed-out sessions until they expire or it restarts); `sign-out-everywhere` replaces
   the key that signs every session and derives every secret.

A correct token always signs in. A wrong one is answered only after a fixed delay, and at most a few verifications
run at once; nothing ever turns away the correct token.
"""

from __future__ import annotations

import ipaddress
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.message import Message
from enum import StrEnum
from http import HTTPStatus
from http.cookies import CookieError, SimpleCookie
from pathlib import Path

from paperwatch.config.sections.dashboard import DashboardSettings, ViewerAccess
from paperwatch.interfaces.dashboard.api_values import ANONYMOUS_VIEWER, ApiRefusal, Viewer, is_valid_unicode
from paperwatch.interfaces.dashboard.operator_token_file import read_operator_credentials
from paperwatch.interfaces.dashboard.peer_socket_owner import (
    ConnectionEnds,
    peer_socket_owner_uid,
    tcp_tables_are_readable,
)
from paperwatch.security.dashboard_credentials import (
    anti_forgery_token_matches,
    derive_anti_forgery_token,
    operator_token_matches,
    sign_new_session,
    verify_session,
)

TAILSCALE_LOGIN_HEADER = "Tailscale-User-Login"
SESSION_SECRET_HEADER = "X-Paperwatch-Csrf"  # noqa: S105  # a header name, not a secret
SESSION_COOKIE_NAME = "paperwatch_session"
TOKEN_OPERATOR_LOGIN = "token"  # noqa: S105  # the author name of token sessions, not a secret
FAILED_SIGN_IN_DELAY_SECONDS = 1.0
MAXIMUM_CONCURRENT_TOKEN_VERIFICATIONS = 4
MAXIMUM_REMEMBERED_SIGN_OUTS = 1000


def is_loopback_address(address: str) -> bool:
    try:
        return ipaddress.ip_address(address.split("%", 1)[0]).is_loopback
    except ValueError:
        return False


class IdentityMethod(StrEnum):
    """How a Tailscale login header is treated by this server."""

    CHECKED = "tailscale_checked"  # believed when the connecting socket is tailscaled's
    UNCHECKED = "tailscale_unchecked"  # believed from any local connection (explicit setting)
    IGNORED = "tailscale_ignored"  # logins are configured, but the header cannot be proved here
    OFF = "tailscale_off"  # no logins configured


@dataclass(frozen=True)
class IdentityDecision:
    method: IdentityMethod
    reason: str  # one sentence for doctor and the dashboard's start-up lines


def resolve_account_uid(account_name: str) -> int | None:
    """The uid of a local account, or None (no such account, or a platform without a user database)."""
    try:
        import pwd  # POSIX only
    except ImportError:
        return None
    try:
        return pwd.getpwnam(account_name).pw_uid
    except KeyError:
        return None


def decide_identity_method(
    settings: DashboardSettings,
    *,
    listens_on_loopback_only: bool,
    tables_readable: bool,
    daemon_uid: int | None,
) -> IdentityDecision:
    """Whether and how this server believes the Tailscale login header (module docstring, way 1)."""
    if not settings.tailscale_logins:
        return IdentityDecision(IdentityMethod.OFF, "no Tailscale login is configured ([dashboard] tailscale_logins)")
    if not listens_on_loopback_only:
        return IdentityDecision(
            IdentityMethod.IGNORED,
            "the header is ignored: the dashboard listens on a network address, where any peer could send it "
            "(listen on 127.0.0.1 behind `tailscale serve` instead)",
        )
    if settings.trust_tailscale_header_from_any_local_process:
        return IdentityDecision(
            IdentityMethod.UNCHECKED,
            "the header is believed from ANY local connection (trust_tailscale_header_from_any_local_process = true): "
            "every local account and process on this machine can act as the operator",
        )
    if not tables_readable:
        return IdentityDecision(
            IdentityMethod.IGNORED,
            "the header is ignored: this system does not show which account owns a connection (/proc/net/tcp is "
            "Linux only, and may be hidden by a sandbox), so a forged header cannot be told apart; sign in with the "
            "operator token",
        )
    if daemon_uid is None:
        return IdentityDecision(
            IdentityMethod.IGNORED,
            f"the header is ignored: there is no account {settings.tailscale_daemon_account!r} "
            "([dashboard] tailscale_daemon_account names the account tailscaled runs as)",
        )
    return IdentityDecision(
        IdentityMethod.CHECKED,
        f"the header is believed only from connections of account {settings.tailscale_daemon_account!r} "
        "(tailscaled, checked in /proc/net/tcp)",
    )


class FailedSignInThrottle:
    """Slows wrong tokens down without ever refusing the right one: verifications take one of a few slots (a hash
    comparison, microseconds), and a wrong token's answer waits FAILED_SIGN_IN_DELAY_SECONDS after it left its slot."""

    def __init__(
        self,
        *,
        delay_seconds: float | None = None,  # None: FAILED_SIGN_IN_DELAY_SECONDS
        maximum_concurrent: int = MAXIMUM_CONCURRENT_TOKEN_VERIFICATIONS,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.delay_seconds = FAILED_SIGN_IN_DELAY_SECONDS if delay_seconds is None else delay_seconds
        self.sleep = sleep
        self._slots = threading.BoundedSemaphore(maximum_concurrent)

    def verify(self, check: Callable[[], bool]) -> bool:
        with self._slots:
            matched = check()
        if not matched:
            self.sleep(self.delay_seconds)
        return matched


class SignedOutSessions:
    """Sessions ended by sign-out, until they would have expired anyway. Bounded: when full, the session that
    expires first is forgotten (only an operator can sign out, so filling it takes the operator's own sessions)."""

    def __init__(self, maximum: int = MAXIMUM_REMEMBERED_SIGN_OUTS) -> None:
        self.maximum = maximum
        self._expiry_by_nonce: dict[str, int] = {}
        self._lock = threading.Lock()

    def add(self, nonce: str, expires_epoch: int, now_epoch: float) -> None:
        with self._lock:
            for old_nonce in [key for key, expiry in self._expiry_by_nonce.items() if expiry <= now_epoch]:
                del self._expiry_by_nonce[old_nonce]
            if len(self._expiry_by_nonce) >= self.maximum:
                del self._expiry_by_nonce[min(self._expiry_by_nonce, key=self._expiry_by_nonce.__getitem__)]
            self._expiry_by_nonce[nonce] = expires_epoch

    def __contains__(self, nonce: object) -> bool:
        with self._lock:
            return nonce in self._expiry_by_nonce


@dataclass(frozen=True)
class SignedIn:
    viewer: Viewer
    set_cookie_header: str


class OperatorAuthenticator:
    """Decides the viewer of each request (module docstring). One per server."""

    def __init__(
        self,
        settings: DashboardSettings,
        *,
        token_path: Path,
        listens_on_loopback_only: bool,
        clock: Callable[[], datetime],
        throttle: FailedSignInThrottle | None = None,
        peer_owner_uid: Callable[[ConnectionEnds], int | None] = peer_socket_owner_uid,
        tables_readable: bool | None = None,
        daemon_uid: int | None = None,
    ) -> None:
        self.settings = settings
        self.token_path = token_path
        self.listens_on_loopback_only = listens_on_loopback_only
        self.clock = clock
        self.throttle = throttle or FailedSignInThrottle()
        self.peer_owner_uid = peer_owner_uid
        self.daemon_uid = resolve_account_uid(settings.tailscale_daemon_account) if daemon_uid is None else daemon_uid
        self.identity = decide_identity_method(
            settings,
            listens_on_loopback_only=listens_on_loopback_only,
            tables_readable=tcp_tables_are_readable() if tables_readable is None else tables_readable,
            daemon_uid=self.daemon_uid,
        )
        # casefolded login -> the login as configured (the author recorded with a change)
        self._allowed_logins = {login.casefold(): login for login in settings.tailscale_logins}
        self._identity_key = secrets.token_bytes(32)  # the secrets of Tailscale identities
        self._signed_out = SignedOutSessions()

    @property
    def token_sign_in_enabled(self) -> bool:
        return self.token_path.is_file()

    @property
    def tailscale_identity_enabled(self) -> bool:
        return self.identity.method in (IdentityMethod.CHECKED, IdentityMethod.UNCHECKED)

    def viewer_for(self, connection: ConnectionEnds, headers: Message) -> Viewer:
        secret_values = headers.get_all(SESSION_SECRET_HEADER) or []
        presented_secret = secret_values[0].strip() if len(secret_values) == 1 else None
        login = self._tailscale_login(connection, headers)
        if login is not None:
            identity_secret = derive_anti_forgery_token(self._identity_key, f"tailscale:{login.casefold()}")
            if anti_forgery_token_matches(presented_secret, identity_secret):
                return Viewer(operator_login=login, sign_in_method="tailscale", csrf_token=identity_secret)
            return self._session_viewer(headers, presented_secret) or Viewer(identity_secret_offer=identity_secret)
        return self._session_viewer(headers, presented_secret) or ANONYMOUS_VIEWER

    def _tailscale_login(self, connection: ConnectionEnds, headers: Message) -> str | None:
        """The configured login this request proves (module docstring, way 1), or None."""
        login_values = headers.get_all(TAILSCALE_LOGIN_HEADER) or []
        if len(login_values) != 1 or not self.tailscale_identity_enabled:
            return None
        if not is_loopback_address(connection.peer_address):
            return None
        login = self._allowed_logins.get(login_values[0].strip().casefold())
        if login is None:
            return None
        if self.identity.method is IdentityMethod.CHECKED and self.peer_owner_uid(connection) != self.daemon_uid:
            return None
        return login

    def _session_viewer(self, headers: Message, presented_secret: str | None) -> Viewer | None:
        cookie_value = session_cookie_value(headers)
        if cookie_value is None:
            return None
        credentials = read_operator_credentials(self.token_path)
        if credentials is None:
            return None
        claims = verify_session(credentials.session_key, cookie_value, self.clock().timestamp())
        if claims is None or claims.nonce in self._signed_out:
            return None
        session_secret = derive_anti_forgery_token(credentials.session_key, f"session:{claims.nonce}")
        if not anti_forgery_token_matches(presented_secret, session_secret):
            return None  # the cookie alone, e.g. as a service on another port of this host received it
        return Viewer(
            operator_login=TOKEN_OPERATOR_LOGIN,
            sign_in_method="token",
            session_expires_at=datetime.fromtimestamp(claims.expires_epoch, UTC),
            csrf_token=session_secret,
            session_nonce=claims.nonce,
        )

    def sign_in(self, candidate_token: object, *, secure: bool) -> SignedIn:
        """A new session for the right token; 401 after a delay for a wrong one (module docstring)."""
        credentials = read_operator_credentials(self.token_path)
        if credentials is None:
            raise ApiRefusal(HTTPStatus.FORBIDDEN, "token_sign_in_off", "token sign-in is off on this server")
        if not self.throttle.verify(
            lambda: (
                isinstance(candidate_token, str)
                and is_valid_unicode(candidate_token)  # "\ud800" cannot be hashed; it is simply a wrong token
                and operator_token_matches(candidate_token, credentials.salt, credentials.token_sha256)
            )
        ):
            raise ApiRefusal(HTTPStatus.UNAUTHORIZED, "wrong_token", "that is not the operator token")
        lifetime_seconds = int(self.settings.session_hours * 3600)
        expires_epoch = int(self.clock().timestamp()) + lifetime_seconds
        cookie_value, claims = sign_new_session(credentials.session_key, expires_epoch)
        viewer = Viewer(
            operator_login=TOKEN_OPERATOR_LOGIN,
            sign_in_method="token",
            session_expires_at=datetime.fromtimestamp(claims.expires_epoch, UTC),
            csrf_token=derive_anti_forgery_token(credentials.session_key, f"session:{claims.nonce}"),
            session_nonce=claims.nonce,
        )
        return SignedIn(viewer, session_cookie_header(cookie_value, max_age_seconds=lifetime_seconds, secure=secure))

    def sign_out(self, viewer: Viewer) -> None:
        """End this token session now, wherever its cookie and secret are."""
        if viewer.session_nonce is not None and viewer.session_expires_at is not None:
            self._signed_out.add(
                viewer.session_nonce, int(viewer.session_expires_at.timestamp()), self.clock().timestamp()
            )


def session_cookie_header(cookie_value: str, *, max_age_seconds: int, secure: bool) -> str:
    """The Set-Cookie value. The cookie value is server-made (digits, base64url, hex), never request data."""
    attributes = f"{SESSION_COOKIE_NAME}={cookie_value}; Path=/; Max-Age={max_age_seconds}; HttpOnly; SameSite=Strict"
    return attributes + ("; Secure" if secure else "")


def session_cookie_value(headers: Message) -> str | None:
    cookie_headers = headers.get_all("Cookie") or []
    for cookie_header in cookie_headers:
        if len(cookie_header) > 4096:
            continue
        cookies: SimpleCookie = SimpleCookie()
        try:
            cookies.load(cookie_header)
        except CookieError:
            continue
        if SESSION_COOKIE_NAME in cookies:
            return cookies[SESSION_COOKIE_NAME].value
    return None


VIEWER_ACCESS_SENTENCES = {
    ViewerAccess.RESULTS: "visitors who are not signed in read the results: papers, readings, daily reports, topics by "
    "key and activity (no questions, example papers, notes or request contents)",
    ViewerAccess.STATUS: "visitors who are not signed in read only the status: counts, schedule and health",
    ViewerAccess.NONE: "visitors who are not signed in read nothing until they sign in",
}


def describe_sign_in(authenticator: OperatorAuthenticator) -> list[str]:
    """What the dashboard's start-up lines and `paperwatch doctor` say about who may read and who is the operator."""
    token_text = (
        "on (the page signs in with the token `paperwatch dashboard token` printed)"
        if authenticator.token_sign_in_enabled
        else "off (`paperwatch dashboard token` turns it on)"
    )
    return [
        f"viewers: {VIEWER_ACCESS_SENTENCES[authenticator.settings.viewer_access_level]} ([dashboard] viewer_access)",
        f"operator by Tailscale identity: {authenticator.identity.reason}",
        f"operator by token: {token_text}",
    ]
