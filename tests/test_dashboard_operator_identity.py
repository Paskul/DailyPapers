"""Who is the dashboard's operator: the Tailscale login only from tailscaled's own sockets, the session's secret that
a cookie alone never yields, sign-out that ends a session, and sign-in that wrong tokens slow but never block."""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime, timedelta
from email.message import Message
from pathlib import Path

from paperwatch.config.sections.dashboard import DashboardSettings
from paperwatch.interfaces.dashboard.operator_identity import (
    FailedSignInThrottle,
    IdentityMethod,
    OperatorAuthenticator,
    decide_identity_method,
    describe_sign_in,
)
from paperwatch.interfaces.dashboard.operator_token_file import create_operator_token, read_operator_credentials
from paperwatch.interfaces.dashboard.peer_socket_owner import ConnectionEnds, peer_socket_owner_uid
from paperwatch.security.dashboard_credentials import derive_anti_forgery_token, sign_new_session, verify_session

OPERATOR_LOGIN = "op@example.com"
DAEMON_UID, OTHER_UID = 0, 1000
FROM_SERVE = ConnectionEnds("127.0.0.1", 40001, "127.0.0.1", 8765)
START = datetime(2026, 6, 1, tzinfo=UTC)


def _headers(**values: str | list[str]) -> Message:
    message = Message()
    for name, value in values.items():
        for item in value if isinstance(value, list) else [value]:
            message[name.replace("_", "-")] = item
    return message


def _authenticator(
    tmp_path: Path,
    *,
    logins: tuple[str, ...] = (OPERATOR_LOGIN,),
    loopback_only: bool = True,
    owner_uid: int | None = DAEMON_UID,
    tables_readable: bool = True,
    trust_any_local_process: bool = False,
    now: datetime = START,
) -> OperatorAuthenticator:
    return OperatorAuthenticator(
        DashboardSettings(
            tailscale_logins=logins, trust_tailscale_header_from_any_local_process=trust_any_local_process
        ),
        token_path=tmp_path / "operator_token.json",
        listens_on_loopback_only=loopback_only,
        clock=lambda: now,
        peer_owner_uid=lambda _connection: owner_uid,
        tables_readable=tables_readable,
        daemon_uid=DAEMON_UID,
    )


def _as_operator(authenticator: OperatorAuthenticator, connection: ConnectionEnds = FROM_SERVE, **headers: str):
    """The viewer of a page that first reads its session, then sends the secret it was offered."""
    first = authenticator.viewer_for(connection, _headers(Tailscale_User_Login=OPERATOR_LOGIN, **headers))
    if first.identity_secret_offer is None:
        return first
    return authenticator.viewer_for(
        connection,
        _headers(Tailscale_User_Login=OPERATOR_LOGIN, X_Paperwatch_Csrf=first.identity_secret_offer, **headers),
    )


# --------------------------------------------------------------------------------------------------------------------
# The Tailscale login header
# --------------------------------------------------------------------------------------------------------------------


def test_the_tailscale_login_is_believed_only_from_a_socket_of_the_daemon_account(tmp_path):
    assert _as_operator(_authenticator(tmp_path)).is_operator
    assert _as_operator(_authenticator(tmp_path), ConnectionEnds("::1", 40001, "::1", 8765)).is_operator
    # another local account (or an ssh tunnel, a port forward, a local proxy) sends the same header: a viewer
    forged = _as_operator(_authenticator(tmp_path, owner_uid=OTHER_UID))
    assert not forged.is_operator and forged.identity_secret_offer is None
    # the owner cannot be established: a viewer
    assert not _as_operator(_authenticator(tmp_path, owner_uid=None)).is_operator


def test_the_tailscale_login_is_ignored_where_the_socket_owner_cannot_be_read(tmp_path):
    authenticator = _authenticator(tmp_path, tables_readable=False)
    assert authenticator.identity.method is IdentityMethod.IGNORED
    assert not _as_operator(authenticator).is_operator
    assert "ignored" in describe_sign_in(authenticator)[1]


def test_the_explicit_setting_believes_any_local_connection_and_says_so(tmp_path):
    authenticator = _authenticator(tmp_path, tables_readable=False, owner_uid=OTHER_UID, trust_any_local_process=True)
    assert authenticator.identity.method is IdentityMethod.UNCHECKED
    assert _as_operator(authenticator).is_operator
    assert "every local account and process" in authenticator.identity.reason


def test_the_tailscale_login_is_never_believed_elsewhere(tmp_path):
    # a tailnet device connecting directly forges the header
    assert not _as_operator(_authenticator(tmp_path), ConnectionEnds("100.64.0.7", 4, "127.0.0.1", 8765)).is_operator
    # listening on the Tailscale address, every peer could forge it
    assert not _as_operator(_authenticator(tmp_path, loopback_only=False)).is_operator
    assert not _as_operator(_authenticator(tmp_path, logins=())).is_operator
    authenticator = _authenticator(tmp_path)
    for forged in (
        _headers(Tailscale_User_Login="someone@example.com"),
        _headers(Tailscale_User_Login=[OPERATOR_LOGIN, "someone@example.com"]),
        _headers(Tailscale_User_Login=[OPERATOR_LOGIN, OPERATOR_LOGIN]),
        _headers(Tailscale_User_Login=""),
    ):
        viewer = authenticator.viewer_for(FROM_SERVE, forged)
        assert not viewer.is_operator and viewer.identity_secret_offer is None


def test_the_login_is_recorded_as_configured_not_as_the_header_spells_it(tmp_path):
    viewer = _as_operator(_authenticator(tmp_path, logins=("Op@Example.com",)))
    assert viewer.is_operator and viewer.requested_by == "dashboard:Op@Example.com"


def test_a_trusted_login_without_the_secret_reads_as_a_viewer(tmp_path):
    authenticator = _authenticator(tmp_path)
    login_only = authenticator.viewer_for(FROM_SERVE, _headers(Tailscale_User_Login=OPERATOR_LOGIN))
    assert not login_only.is_operator and login_only.identity_secret_offer  # a wall screen stays here
    wrong = authenticator.viewer_for(FROM_SERVE, _headers(Tailscale_User_Login=OPERATOR_LOGIN, X_Paperwatch_Csrf="x"))
    assert not wrong.is_operator


def test_the_identity_decision_names_why_for_doctor_and_the_start_up_lines(tmp_path):
    settings = DashboardSettings(tailscale_logins=(OPERATOR_LOGIN,))
    decide = decide_identity_method
    assert decide(settings, listens_on_loopback_only=True, tables_readable=True, daemon_uid=0).method is (
        IdentityMethod.CHECKED
    )
    no_account = decide(settings, listens_on_loopback_only=True, tables_readable=True, daemon_uid=None)
    assert no_account.method is IdentityMethod.IGNORED and "root" in no_account.reason
    on_network = decide(settings, listens_on_loopback_only=False, tables_readable=True, daemon_uid=0)
    assert on_network.method is IdentityMethod.IGNORED
    assert decide(DashboardSettings(), listens_on_loopback_only=True, tables_readable=True, daemon_uid=0).method is (
        IdentityMethod.OFF
    )


# --------------------------------------------------------------------------------------------------------------------
# The kernel's socket table
# --------------------------------------------------------------------------------------------------------------------

TABLE_HEADER = "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n"


def _row(local: str, remote: str, uid: int, *, state: str = "01", inode: int = 4711) -> str:
    return f"   0: {local} {remote} {state} 00000000:00000000 00:00000000 00000000 {uid:5d}        0 {inode} 1 0 20 4\n"


def test_the_socket_owner_is_read_from_the_peers_row_of_the_kernel_table(tmp_path):
    table = tmp_path / "tcp"
    # 127.0.0.1:40001 -> 127.0.0.1:8765 (0x9C41 -> 0x223D), little-endian words; our own row first, owned by us
    table.write_text(
        TABLE_HEADER
        + _row("0100007F:223D", "0100007F:9C41", OTHER_UID)  # the dashboard's socket
        + _row("0100007F:9C41", "0100007F:223D", DAEMON_UID)  # the peer's socket
    )
    assert peer_socket_owner_uid(FROM_SERVE, (table,), byte_order="little") == DAEMON_UID
    assert peer_socket_owner_uid(ConnectionEnds("127.0.0.1", 40002, "127.0.0.1", 8765), (table,)) is None


def test_a_closed_or_waiting_socket_never_passes_for_roots(tmp_path):
    table = tmp_path / "tcp"
    table.write_text(
        TABLE_HEADER
        + _row("0100007F:9C41", "0100007F:223D", 0, state="06", inode=0)  # TIME_WAIT: uid 0, no process
        + _row("0100007F:9C41", "0100007F:223D", 0, state="01", inode=0)  # an orphan
    )
    assert peer_socket_owner_uid(FROM_SERVE, (table,), byte_order="little") is None


def test_the_ipv6_table_and_ipv4_mapped_peers_are_read(tmp_path):
    table = tmp_path / "tcp6"
    loopback_six = "00000000000000000000000001000000"  # ::1 as four little-endian words
    mapped_four = "0000000000000000FFFF00000100007F"  # ::ffff:127.0.0.1
    table.write_text(
        TABLE_HEADER
        + _row(f"{loopback_six}:9C41", f"{loopback_six}:223D", DAEMON_UID)
        + _row(f"{mapped_four}:9C42", "0000000000000000FFFF00000100007F:223D", OTHER_UID)
    )
    assert peer_socket_owner_uid(ConnectionEnds("::1", 40001, "::1", 8765), (table,), byte_order="little") == 0
    mapped = ConnectionEnds("127.0.0.1", 40002, "127.0.0.1", 8765)
    assert peer_socket_owner_uid(mapped, (table,), byte_order="little") == OTHER_UID


def test_a_missing_unreadable_or_malformed_table_answers_none_and_never_raises(tmp_path):
    garbage = tmp_path / "garbage"
    garbage.write_bytes(b"\x00\xff not a table\n 0: zz:zz yy 01 x x x x 0 0 1\n" + b"0: " * 1000)
    for tables in ((tmp_path / "missing",), (garbage,), (tmp_path,)):
        assert peer_socket_owner_uid(FROM_SERVE, tables) is None
    assert peer_socket_owner_uid(ConnectionEnds("not an address", 1, "127.0.0.1", 2), (garbage,)) is None


# --------------------------------------------------------------------------------------------------------------------
# Token sessions and their secret
# --------------------------------------------------------------------------------------------------------------------


def _signed_in(tmp_path: Path) -> tuple[OperatorAuthenticator, str, str]:
    create_operator_token(tmp_path / "operator_token.json")
    authenticator = _authenticator(tmp_path, logins=())
    credentials = read_operator_credentials(tmp_path / "operator_token.json")
    assert credentials is not None
    cookie_value, claims = sign_new_session(credentials.session_key, int((START + timedelta(hours=1)).timestamp()))
    return authenticator, cookie_value, derive_anti_forgery_token(credentials.session_key, f"session:{claims.nonce}")


def test_a_session_cookie_without_its_secret_is_a_viewer(tmp_path):
    authenticator, cookie_value, secret = _signed_in(tmp_path)
    cookie = f"paperwatch_session={cookie_value}"
    assert authenticator.viewer_for(FROM_SERVE, _headers(Cookie=cookie, X_Paperwatch_Csrf=secret)).is_operator
    # what a service on another port of this host receives: the cookie, never the page's sessionStorage
    stolen = authenticator.viewer_for(FROM_SERVE, _headers(Cookie=cookie))
    assert not stolen.is_operator and stolen.csrf_token is None and stolen.identity_secret_offer is None


def test_sign_out_ends_the_session_wherever_its_cookie_and_secret_are(tmp_path):
    authenticator, cookie_value, secret = _signed_in(tmp_path)
    headers = _headers(Cookie=f"paperwatch_session={cookie_value}", X_Paperwatch_Csrf=secret)
    viewer = authenticator.viewer_for(FROM_SERVE, headers)
    authenticator.sign_out(viewer)
    assert not authenticator.viewer_for(FROM_SERVE, headers).is_operator


def test_an_expired_or_forged_session_is_not_an_operator(tmp_path):
    _now_authenticator, cookie_value, secret = _signed_in(tmp_path)
    headers = _headers(Cookie=f"paperwatch_session={cookie_value}", X_Paperwatch_Csrf=secret)
    later = _authenticator(tmp_path, logins=(), now=START + timedelta(hours=2))
    assert not later.viewer_for(FROM_SERVE, headers).is_operator
    credentials = read_operator_credentials(tmp_path / "operator_token.json")
    assert credentials is not None
    expires, nonce, signature = cookie_value.split(".")
    for forged in (f"{int(expires) + 999999}.{nonce}.{signature}", f"{expires}.{nonce}.{'0' * 64}", ""):
        assert verify_session(credentials.session_key, forged, START.timestamp()) is None
    assert verify_session(b"k" * 32, cookie_value, START.timestamp()) is None


# --------------------------------------------------------------------------------------------------------------------
# Sign-in throttle
# --------------------------------------------------------------------------------------------------------------------


def test_the_throttle_delays_wrong_tokens_only_and_caps_concurrent_checks():
    slept: list[float] = []
    throttle = FailedSignInThrottle(delay_seconds=0.5, maximum_concurrent=1, sleep=slept.append)
    assert throttle.verify(lambda: True) and slept == []
    assert not throttle.verify(lambda: False) and slept == [0.5]
    inside = threading.Event()
    release = threading.Event()

    def slow_check() -> bool:
        inside.set()
        release.wait(5)
        return True

    first = threading.Thread(target=throttle.verify, args=(slow_check,))
    first.start()
    assert inside.wait(5)
    second_done = threading.Event()

    def second_check() -> None:
        throttle.verify(lambda: True)
        second_done.set()

    threading.Thread(target=second_check).start()
    time.sleep(0.1)
    assert not second_done.is_set()  # waits for the one slot
    release.set()
    assert second_done.wait(5)
    first.join(5)
