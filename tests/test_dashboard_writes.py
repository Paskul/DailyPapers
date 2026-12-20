"""The dashboard's write path: who may write, every refusal (before the body is read), the request inbox, and
applying its requests once, in order, through the command line's functions."""

from __future__ import annotations

import http.client
import json
import socket
import stat
import threading
import time

import pytest
from conftest import EXAMPLE_TOPIC_TOML, apply_test_topics, build_in_process_app, open_existing_test_database
from test_dashboard_api import start_server
from test_dashboard_snapshot import run_one_full_day

from paperwatch.app.operator_requests import (
    ThrottledOperatorRequestApplier,
    apply_operator_requests,
    apply_pending_operator_requests,
    operator_request_settings,
)
from paperwatch.config.sections.dashboard import operator_token_path, request_inbox_path
from paperwatch.interfaces.dashboard import operator_identity
from paperwatch.interfaces.dashboard.operator_token_file import (
    create_operator_token,
    end_every_session,
    read_operator_credentials,
    remove_operator_token,
)
from paperwatch.storage.request_inbox import (
    OperatorRequestStatus,
    append_operator_request,
    load_operator_request_page,
    open_request_inbox,
)

OPERATOR_LOGIN = "op@example.com"


class Dashboard:
    """A running dashboard on loopback with an operator token, and helpers to send exact requests to it."""

    def __init__(self, app) -> None:
        self.app = app
        self.token = create_operator_token(operator_token_path(app.config.state_dir))
        self.server = start_server(app)
        self.port = self.server.server_port
        self.origin = f"http://127.0.0.1:{self.port}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def headers(self, **extra: str) -> dict[str, str]:
        return {
            "Host": f"127.0.0.1:{self.port}",
            "Origin": self.origin,
            "Content-Type": "application/json",
            "X-Paperwatch-Request": "1",
            "Sec-Fetch-Site": "same-origin",
            **extra,
        }

    def send(self, method: str, path: str, body: bytes | None = None, headers: dict[str, str] | None = None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        payload = response.read()
        connection.close()
        return response, (json.loads(payload) if payload.startswith(b"{") else payload)

    def post(self, path: str, document: object, **extra: str):
        return self.send("POST", path, json.dumps(document).encode(), self.headers(**extra))

    def sign_in(self) -> tuple[str, str]:
        """(cookie header value, anti-forgery token) of a new token session."""
        response, body = self.post("/api/v1/session", {"token": self.token})
        assert response.status == 200, body
        cookie = response.getheader("Set-Cookie").split(";")[0]
        secret = body["csrf_token"]
        _, session = self.send(
            "GET",
            "/api/v1/session",
            headers={"Host": f"127.0.0.1:{self.port}", "Cookie": cookie, "X-Paperwatch-Csrf": secret},
        )
        assert session["may_write"] and session["csrf_token"] is None  # given once, in the sign-in answer only
        return cookie, secret

    def post_request(self, kind: str, payload: dict, cookie: str, csrf: str):
        return self.post(
            "/api/v1/requests", {"kind": kind, "payload": payload}, Cookie=cookie, **{"X-Paperwatch-Csrf": csrf}
        )


@pytest.fixture
def dashboard(tmp_path, monkeypatch):
    monkeypatch.setattr(operator_identity, "FAILED_SIGN_IN_DELAY_SECONDS", 0.05)
    app = build_in_process_app(tmp_path / "home")
    run_one_full_day(app)
    running = Dashboard(app)
    yield running
    running.close()
    app.close()


def inbox_rows(app) -> list:
    inbox = open_request_inbox(request_inbox_path(app.config.state_dir), create=False)
    if inbox is None:
        return []
    try:
        return load_operator_request_page(inbox, status=None, before_request_id=None, limit=500)
    finally:
        inbox.close()


def topic_status(app, topic_key: str) -> str:
    return app.connection.execute(
        "SELECT status FROM topics WHERE topic_key = ? AND status != 'archived'", (topic_key,)
    ).fetchone()[0]


# --------------------------------------------------------------------------------------------------------------------
# The whole path
# --------------------------------------------------------------------------------------------------------------------


def test_a_signed_in_operator_request_waits_in_the_inbox_and_the_pipeline_applies_it(dashboard):
    cookie, csrf = dashboard.sign_in()
    response, answer = dashboard.post_request("topic_pause", {"topic_key": "team-safety"}, cookie, csrf)
    assert response.status == 202 and answer["request"]["status"] == "pending"
    assert answer["request"]["requested_by"] == "dashboard:token"
    assert topic_status(dashboard.app, "team-safety") == "active"  # the dashboard never writes the main database
    applied = apply_operator_requests(dashboard.app)
    assert [(item.kind, item.status) for item in applied] == [("topic_pause", OperatorRequestStatus.APPLIED)]
    assert topic_status(dashboard.app, "team-safety") == "paused"
    _, listed = dashboard.send(
        "GET",
        "/api/v1/requests",
        headers={"Host": f"127.0.0.1:{dashboard.port}", "Cookie": cookie, "X-Paperwatch-Csrf": csrf},
    )
    assert listed["items"][0]["status"] == "applied" and "paused" in listed["items"][0]["result_message"]
    inbox_path = request_inbox_path(dashboard.app.config.state_dir)
    assert stat.S_IMODE(inbox_path.stat().st_mode) == 0o660
    assert stat.S_IMODE(inbox_path.parent.stat().st_mode) == 0o770


def test_the_dashboard_process_opens_the_main_database_read_only(dashboard):
    cookie, csrf = dashboard.sign_in()
    dashboard.app.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    database_path = dashboard.app.config.database_path
    before = database_path.read_bytes()
    dashboard.post_request("topic_pause", {"topic_key": "team-safety"}, cookie, csrf)
    dashboard.post_request("topic_pause", {"topic_key": "missing-topic"}, cookie, csrf)
    assert database_path.read_bytes() == before


def test_sign_out_ends_the_session_cookie_and_sign_out_everywhere_ends_every_session(dashboard):
    cookie, csrf = dashboard.sign_in()
    response, _ = dashboard.post("/api/v1/session/sign-out", {}, Cookie=cookie, **{"X-Paperwatch-Csrf": csrf})
    assert response.status == 200 and "Max-Age=0" in response.getheader("Set-Cookie")
    other_cookie, other_csrf = dashboard.sign_in()
    assert end_every_session(operator_token_path(dashboard.app.config.state_dir))
    response, answer = dashboard.post_request("topic_pause", {"topic_key": "team-safety"}, other_cookie, other_csrf)
    assert response.status == 401 and answer["error"]["code"] == "not_signed_in"
    remove_operator_token(operator_token_path(dashboard.app.config.state_dir))
    response, answer = dashboard.post("/api/v1/session", {"token": dashboard.token})
    assert response.status == 403 and answer["error"]["code"] == "token_sign_in_off"


def test_the_session_cookie_is_http_only_same_site_strict_and_carries_no_request_data(dashboard):
    response, _ = dashboard.post("/api/v1/session", {"token": dashboard.token})
    cookie_header = response.getheader("Set-Cookie")
    assert "HttpOnly" in cookie_header and "SameSite=Strict" in cookie_header and "Path=/" in cookie_header
    assert dashboard.token not in cookie_header
    credentials = read_operator_credentials(operator_token_path(dashboard.app.config.state_dir))
    assert dashboard.token not in json.dumps(credentials.__dict__, default=str)  # only a salted hash is stored
    token_file = operator_token_path(dashboard.app.config.state_dir)
    assert stat.S_IMODE(token_file.stat().st_mode) == 0o600


# --------------------------------------------------------------------------------------------------------------------
# Refusals: a hostile page in the operator's browser, a forged identity, a guessed token, bad bodies
# --------------------------------------------------------------------------------------------------------------------


def test_every_missing_or_wrong_write_header_is_refused(dashboard):
    cookie, csrf = dashboard.sign_in()
    body = json.dumps({"kind": "topic_pause", "payload": {"topic_key": "team-safety"}}).encode()
    good = dashboard.headers(Cookie=cookie, **{"X-Paperwatch-Csrf": csrf})
    cases = {
        "wrong_content_type": {"Content-Type": "text/plain"},
        "wrong_origin": {"Origin": "https://attacker.example"},
        "missing_request_header": {"X-Paperwatch-Request": "0"},
        "cross_site": {"Sec-Fetch-Site": "cross-site"},
        # without the session's secret the cookie alone is not a session at all
        "not_signed_in": {"X-Paperwatch-Csrf": "x" * 64},
    }
    for expected_code, change in cases.items():
        response, answer = dashboard.send("POST", "/api/v1/requests", body, {**good, **change})
        assert answer["error"]["code"] == expected_code, (change, answer)
        assert response.getheader("Connection") == "close"
    for missing in ("Origin", "X-Paperwatch-Request", "X-Paperwatch-Csrf", "Content-Type"):
        headers = {name: value for name, value in good.items() if name != missing}
        response, _ = dashboard.send("POST", "/api/v1/requests", body, headers)
        assert response.status in (401, 403, 415), missing
    response, answer = dashboard.send("POST", "/api/v1/requests", body, {**good, "Cookie": "paperwatch_session=1.x.y"})
    assert answer["error"]["code"] == "not_signed_in"
    response, answer = dashboard.send("POST", "/api/v1/requests", body, {**good, "Host": "attacker.example"})
    assert response.status == 421
    assert inbox_rows(dashboard.app) == []


def test_a_refused_write_is_answered_before_its_body_is_read(dashboard):
    """A slow or oversized client is answered at once: the server does not wait for a body it refuses."""
    for headers in (
        "Content-Length: 16384\r\nOrigin: https://attacker.example\r\n",
        "Content-Length: 99999999\r\nOrigin: {origin}\r\nX-Paperwatch-Request: 1\r\n",
        "Transfer-Encoding: chunked\r\nOrigin: {origin}\r\nX-Paperwatch-Request: 1\r\n",
        "Content-Length: 16384\r\nOrigin: {origin}\r\nX-Paperwatch-Request: 1\r\n",  # not signed in
    ):
        with socket.create_connection(("127.0.0.1", dashboard.port), timeout=5) as raw:
            raw.sendall(
                (
                    f"POST /api/v1/requests HTTP/1.1\r\nHost: 127.0.0.1:{dashboard.port}\r\n"
                    "Content-Type: application/json\r\n" + headers.format(origin=dashboard.origin) + "\r\n"
                ).encode()
            )
            reply = raw.recv(4096).decode()  # no body was sent; a server waiting for one would time out here
        status = int(reply.split(" ", 2)[1])
        assert status in (401, 403, 411, 413), reply


def test_an_oversized_malformed_or_unknown_request_is_refused(dashboard):
    cookie, csrf = dashboard.sign_in()
    extra = {"Cookie": cookie, "X-Paperwatch-Csrf": csrf}
    response, answer = dashboard.send(
        "POST", "/api/v1/requests", b"{" + b" " * 20000 + b"}", dashboard.headers(**extra)
    )
    assert response.status == 413
    for body, code in (
        (b"not json", "malformed_body"),
        (b"[1]", "malformed_body"),
        (b"[" * 5000 + b"]" * 5000, "malformed_body"),
        (b'{"kind": "topic_pause", "payload": {}, "extra": 1}', "malformed_body"),
        (b'{"kind": "shell", "payload": {}}', "unknown_kind"),
        (b'{"kind": "topic_pause", "payload": {"topic_key": "no-such-topic"}}', "invalid_request"),
        (b'{"kind": "topic_pause", "payload": {"topic_key": "team-safety", "x": 1}}', "invalid_request"),
        (
            b'{"kind": "paper_feedback", "payload": {"paper_id": "p_0000000000000000", "verdict": "relevant"}}',
            "invalid_request",
        ),
        (
            b'{"kind": "phrase_approve", "payload": {"topic_key": "team-safety", "phrase": "never suggested"}}',
            "invalid_request",
        ),
        (
            b'{"kind": "topic_add", "payload": {"topic_key": "../etc", "question": "A long enough question?"}}',
            "invalid_request",
        ),
    ):
        response, answer = dashboard.send("POST", "/api/v1/requests", body, dashboard.headers(**extra))
        assert answer["error"]["code"] == code, (body[:80], answer)
    assert inbox_rows(dashboard.app) == []


def test_wrong_tokens_are_slowed_down_and_never_lock_out_the_right_one(dashboard):
    for _ in range(12):  # more than any lockout would allow
        started = time.monotonic()
        response, answer = dashboard.post("/api/v1/session", {"token": "guess"})
        assert response.status == 401 and answer["error"]["code"] == "wrong_token"
        assert time.monotonic() - started >= operator_identity.FAILED_SIGN_IN_DELAY_SECONDS
    response, answer = dashboard.post("/api/v1/session", {"token": dashboard.token})
    assert response.status == 200 and answer["may_write"]
    for bad_body in ({"token": 1}, {"token": "x", "extra": 1}, {}):
        assert dashboard.post("/api/v1/session", bad_body)[0].status in (400, 401)


def test_a_hostile_origin_cannot_reach_the_sign_in_either(dashboard):
    response, _answer = dashboard.post("/api/v1/session", {"token": dashboard.token}, Origin="https://evil.example")
    assert response.status == 403 and response.getheader("Set-Cookie") is None


def test_other_methods_and_paths_are_refused(dashboard):
    for method in ("PUT", "DELETE", "PATCH", "OPTIONS"):
        assert dashboard.send(method, "/api/v1/requests", b"{}", dashboard.headers())[0].status == 405
    assert dashboard.send("POST", "/api/v1/topics", b"{}", dashboard.headers())[0].status == 405
    assert dashboard.send("POST", "/api/snapshot", b"{}", dashboard.headers())[0].status == 405


def test_a_viewer_who_is_not_signed_in_sees_requests_without_their_payload(dashboard):
    cookie, csrf = dashboard.sign_in()
    note = "a private note about this paper"
    paper_id = dashboard.app.connection.execute("SELECT MIN(paper_id) FROM papers").fetchone()[0]
    response, _ = dashboard.post_request(
        "paper_feedback", {"paper_id": paper_id, "verdict": "relevant", "note": note}, cookie, csrf
    )
    assert response.status == 202
    _, anonymous = dashboard.send("GET", "/api/v1/requests", headers={"Host": f"127.0.0.1:{dashboard.port}"})
    assert anonymous["items"] and note not in json.dumps(anonymous)
    _, operator = dashboard.send(
        "GET",
        "/api/v1/requests",
        headers={"Host": f"127.0.0.1:{dashboard.port}", "Cookie": cookie, "X-Paperwatch-Csrf": csrf},
    )
    assert note in json.dumps(operator)


# --------------------------------------------------------------------------------------------------------------------
# Applying: once, in order, failures do not block
# --------------------------------------------------------------------------------------------------------------------


def _append(app, kind: str, payload: dict, uid: str) -> int:
    inbox = open_request_inbox(request_inbox_path(app.config.state_dir), create=True)
    assert inbox is not None
    try:
        return append_operator_request(
            inbox,
            request_uid=uid,
            requested_at="2026-06-01T00:00:00Z",
            requested_by="dashboard:test",
            kind=kind,
            payload_json=json.dumps(payload),
        ).request_id
    finally:
        inbox.close()


def test_requests_apply_in_order_once_and_a_refused_one_does_not_block_the_next(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    _append(app, "topic_pause", {"topic_key": "team-safety"}, "a" * 32)
    _append(app, "topic_add", {"topic_key": "team-safety", "question": "Is this one already here, really?"}, "b" * 32)
    _append(app, "topic_set_priority", {"topic_key": "missing"}, "c" * 32)  # malformed now: rejected
    _append(app, "topic_resume", {"topic_key": "team-safety"}, "d" * 32)
    applied = apply_operator_requests(app)
    assert [item.status for item in applied] == [
        OperatorRequestStatus.APPLIED,
        OperatorRequestStatus.REJECTED,
        OperatorRequestStatus.REJECTED,
        OperatorRequestStatus.APPLIED,
    ]
    assert topic_status(app, "team-safety") == "active"
    assert apply_operator_requests(app) == []  # nothing is applied twice
    assert app.connection.execute("SELECT COUNT(*) FROM applied_operator_requests").fetchone()[0] == 2
    app.close()


def test_a_request_applied_before_a_crash_is_not_applied_again(tmp_path):
    """The main database records each applied request in the change's own transaction; if the inbox could not be
    updated afterwards, the next pass marks it applied without making the change again."""
    app = build_in_process_app(tmp_path / "home")
    uid = "e" * 32
    _append(app, "topic_pause", {"topic_key": "team-safety"}, uid)
    apply_operator_requests(app)
    inbox = open_request_inbox(request_inbox_path(app.config.state_dir), create=False)
    assert inbox is not None
    with inbox:
        inbox.execute("UPDATE operator_requests SET status = 'pending', applied_at = NULL")  # the crash
    inbox.close()
    app.connection.execute("UPDATE topics SET status = 'active' WHERE topic_key = 'team-safety'")  # tell-tale
    (again,) = apply_operator_requests(app)
    assert again.status == OperatorRequestStatus.APPLIED and topic_status(app, "team-safety") == "active"
    app.close()


def test_two_appliers_never_apply_the_same_request_at_once(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    for index in range(30):
        _append(app, "topic_set_priority", {"topic_key": "team-safety", "priority": 1 + index / 10}, f"{index:032x}")
    settings = operator_request_settings(app)
    results: list[list] = []

    def apply_with_own_connection() -> None:
        connection = open_existing_test_database(app.config.database_path)
        try:
            results.append(apply_pending_operator_requests(connection, settings))
        finally:
            connection.close()

    threads = [threading.Thread(target=apply_with_own_connection) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    applied_ids = [item.request_id for result in results for item in result]
    assert len(applied_ids) == len(set(applied_ids))
    apply_operator_requests(app)
    assert all(row.status is OperatorRequestStatus.APPLIED for row in inbox_rows(app))
    assert app.connection.execute("SELECT COUNT(*) FROM applied_operator_requests").fetchone()[0] == 30
    app.close()


def test_read_next_refuses_a_paper_that_was_already_read_and_points_to_reread(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    run_one_full_day(app)
    (read_paper_id,) = app.connection.execute("SELECT paper_id FROM reviews LIMIT 1").fetchone()
    _append(app, "paper_read_next", {"paper_id": read_paper_id}, "f" * 32)
    (applied,) = apply_operator_requests(app)
    assert applied.status is OperatorRequestStatus.REJECTED and "reread" in applied.result_message
    app.close()


def test_a_damaged_inbox_never_stops_the_pipeline(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    inbox_path = request_inbox_path(app.config.state_dir)
    inbox_path.parent.mkdir(parents=True)
    inbox_path.write_bytes(b"not a database at all" * 100)
    assert apply_operator_requests(app) == []
    app.close()


def test_the_scheduler_applies_requests_at_most_every_few_seconds(monkeypatch):
    import paperwatch.app.operator_requests as operator_requests_module

    calls: list[float] = []
    clock = [0.0]

    def count_pass(_connection: object, _settings: object) -> list:
        calls.append(clock[0])
        return []

    monkeypatch.setattr(operator_requests_module, "apply_pending_operator_requests", count_pass)
    applier = ThrottledOperatorRequestApplier(
        connection=None,  # type: ignore[arg-type]
        settings=None,  # type: ignore[arg-type]
        monotonic=lambda: clock[0],
    )
    for moment in (0.0, 1.0, 2.9, 3.0, 3.5, 7.0):
        clock[0] = moment
        applier()
    assert calls == [0.0, 3.0, 7.0]


# --------------------------------------------------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------------------------------------------------


def test_requests_list_and_apply_and_dashboard_token_commands(initialized_home):
    from paperwatch.app.context import AppContext

    initialized_home.run_cli(
        "topic", "add", "team-safety", "--question", "Is a long enough question here?", "--arxiv-category", "cs.RO"
    )
    result = initialized_home.run_cli("requests", "list")
    assert result.exit_code == 0 and "no requests" in result.stdout
    app = AppContext.load(initialized_home.home_dir)
    apply_test_topics(app.connection, EXAMPLE_TOPIC_TOML)
    _append(app, "topic_pause", {"topic_key": "team-safety"}, "9" * 32)
    app.close()
    listed = initialized_home.run_cli("requests", "list", "--status", "pending")
    assert listed.exit_code == 0 and "topic_pause [pending]" in listed.stdout
    applied = initialized_home.run_cli("requests", "apply")
    assert applied.exit_code == 0 and "applied" in applied.stdout, applied.stderr
    token = initialized_home.run_cli("dashboard", "token")
    assert token.exit_code == 0 and len(token.stdout.splitlines()[1]) >= 40
    assert initialized_home.run_cli("dashboard", "sign-out-everywhere").exit_code == 0
    assert initialized_home.run_cli("dashboard", "token-off").exit_code == 0
    assert initialized_home.run_cli("dashboard", "sign-out-everywhere").exit_code == 1
    alias = initialized_home.run_cli("monitor", "--json")
    assert alias.exit_code == 0 and "now `dashboard`" in alias.stderr


def test_every_request_kind_applies_through_the_command_line_functions(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    run_one_full_day(app)
    (paper_id,) = app.connection.execute("SELECT MIN(paper_id) FROM papers").fetchone()
    question = "Which planners keep a shared corridor clear for people walking through?"
    steps: list[tuple[str, dict]] = [
        (
            "topic_add",
            {
                "topic_key": "corridors",
                "question": question,
                "arxiv_categories": ["cs.RO"],
                "public_queries": ["corridor clearance planning"],
                "priority": 2.0,
            },
        ),
        ("topic_edit", {"topic_key": "corridors", "question": question + " In warehouses?"}),
        ("topic_set_priority", {"topic_key": "corridors", "priority": 0.5}),
        ("topic_set_expiry", {"topic_key": "corridors", "expires_on": "2099-01-01"}),
        ("phrase_add", {"topic_key": "corridors", "phrase": "human aware navigation"}),
        ("phrase_retire", {"topic_key": "corridors", "phrase": "human aware navigation"}),
        ("paper_feedback", {"paper_id": paper_id, "verdict": "relevant", "topic_key": "team-safety", "note": "good"}),
        (
            "topic_replace",
            {
                "topic_key": "corridors",
                "question": question,
                "arxiv_categories": ["cs.RO"],
                "new_topic_key": "corridors-2",
            },
        ),
        ("topic_archive", {"topic_key": "corridors-2"}),
    ]
    for index, (kind, payload) in enumerate(steps):
        _append(app, kind, payload, f"{index:032x}")
    applied = apply_operator_requests(app)
    assert [(item.kind, item.status.value) for item in applied] == [(kind, "applied") for kind, _ in steps], [
        item.result_message for item in applied
    ]
    assert tuple(
        app.connection.execute(
            "SELECT verdict, given_by FROM paper_feedback WHERE paper_id = ?", (paper_id,)
        ).fetchone()
    ) == ("relevant", "dashboard:test")
    assert (
        app.connection.execute(
            "SELECT COUNT(*) FROM topics WHERE topic_key IN ('corridors', 'corridors-2') AND status != 'archived'"
        ).fetchone()[0]
        == 0
    )
    app.close()


def test_a_request_payload_is_checked_field_by_field():
    from paperwatch.app.operator_request_kinds import OperatorRequestRefused, parse_operator_request

    for kind, payload in (
        ("topic_add", {"topic_key": "Bad Key!", "question": "A long enough question?"}),
        ("topic_add", {"topic_key": "valid-key", "question": "A long enough question?\x00"}),
        ("topic_edit", {"topic_key": "valid-key"}),
        ("topic_set_priority", {"topic_key": "valid-key", "priority": "high"}),
        ("topic_set_expiry", {"topic_key": "valid-key", "expires_on": "tomorrow"}),
        ("paper_feedback", {"paper_id": "p_1", "verdict": "relevant"}),
        ("paper_feedback", {"paper_id": "p_0000000000000000", "verdict": "love it"}),
        ("phrase_add", {"topic_key": "valid-key", "phrase": ""}),
        ("topic_pause", "not an object"),
        ("topic_pause", {"topic_key": "valid-key", "change_note": "x" * 5000}),
    ):
        with pytest.raises(OperatorRequestRefused):
            parse_operator_request(kind, payload)


def test_the_deployment_keeps_other_local_accounts_off_the_dashboard_port_and_shares_the_inbox():
    from pathlib import Path

    deploy_dir = Path(__file__).resolve().parents[1] / "deploy"
    rules = (deploy_dir / "nftables" / "paperwatch-dashboard-ingress.nft").read_text()
    active = [line.strip() for line in rules.splitlines() if line.strip() and not line.strip().startswith("#")]
    accept_index = next(index for index, line in enumerate(active) if line.startswith("meta skuid"))
    drop_lines = [line for line in active if "dport @DASHBOARD_PORT@" in line]
    assert '"@DASHBOARD_ACCOUNT@", "root"' in active[accept_index] and active[accept_index].endswith("accept")
    assert len(drop_lines) == 2 and all("drop" in line for line in drop_lines)
    assert all(active.index(line) > accept_index for line in drop_lines)
    egress = (deploy_dir / "nftables" / "paperwatch-egress.nft").read_text()
    assert "127.0.0.0/8" in egress  # the collector is already kept off loopback; the worker only reaches the model
    setup = (deploy_dir / "setup_service_accounts.sh").read_text()
    assert 'chmod 2770 "$INBOX_DIR"' in setup
    apply_script = (deploy_dir / "apply_egress_rules.sh").read_text()
    assert "--dashboard-port) DASHBOARD_PORT=" in apply_script and "paperwatch-dashboard-ingress.nft" in apply_script
