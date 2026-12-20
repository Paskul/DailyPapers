"""What a dashboard viewer who is not signed in must never receive: a path on this machine, the operator's login, a
request's result message, or a topic question; and the server's own robustness at its edges (text that is not valid
Unicode, error texts, the request log)."""

from __future__ import annotations

import http.client
import json
import logging
import socket
import threading
from typing import Any

import pytest
from conftest import build_in_process_app
from test_dashboard_api import (
    LIST_ENDPOINTS,
    PRIVATE_QUESTION,
    _every_answer,
    get,
    get_json,
    start_server,
    tailscale_operator_headers,
)
from test_dashboard_snapshot import NO_SCHEDULE, run_one_full_day
from test_dashboard_writes import Dashboard

from paperwatch.app.operator_requests import apply_operator_requests
from paperwatch.interfaces.dashboard.dashboard_server import SnapshotProvider, create_dashboard_server
from paperwatch.interfaces.dashboard.private_text import (
    ANONYMOUS_DASHBOARD_AUTHOR,
    snapshot_for_viewer,
    without_local_paths,
)

OPERATOR_LOGIN = "someone.private@example.com"
FEEDBACK_NOTE = "my own note on why this matters"


def _operator_headers(port: int, csrf: str | None = None) -> dict[str, str]:
    headers = {
        "Host": f"127.0.0.1:{port}",
        "Origin": f"http://127.0.0.1:{port}",
        "Content-Type": "application/json",
        "X-Paperwatch-Request": "1",
        "Tailscale-User-Login": OPERATOR_LOGIN,
    }
    if csrf is not None:
        headers["X-Paperwatch-Csrf"] = csrf
    return headers


def _post(port: int, path: str, document: object, headers: dict[str, str]) -> tuple[int, dict]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    connection.request("POST", path, body=json.dumps(document).encode(), headers=headers)
    response = connection.getresponse()
    body = json.loads(response.read() or b"{}")
    connection.close()
    return response.status, body


@pytest.fixture(scope="module")
def steered_server(tmp_path_factory):
    """A day of work, then requests by a Tailscale operator, applied: authors, result messages, a rejected request."""
    app = build_in_process_app(
        tmp_path_factory.mktemp("privacy") / "home",
        config_replacements={
            "tailscale_logins = []": f'tailscale_logins = ["{OPERATOR_LOGIN}"]',
            "trust_tailscale_header_from_any_local_process = false": (
                "trust_tailscale_header_from_any_local_process = true"
            ),
        },
    )
    run_one_full_day(app)
    home = str(app.config.home_dir)
    # A failure whose text names a file in the home, as a real error message can.
    app.connection.execute(
        "UPDATE jobs SET last_error = ? WHERE job_id = (SELECT MIN(job_id) FROM jobs)",
        (f"cannot open {home}/state/cache/source.pdf: permission denied",),
    )
    server = start_server(app)
    port = server.server_port
    csrf = tailscale_operator_headers(server, OPERATOR_LOGIN)["X-Paperwatch-Csrf"]
    paper_id = app.connection.execute("SELECT MIN(paper_id) FROM papers").fetchone()[0]
    for kind, payload in (
        ("paper_feedback", {"paper_id": paper_id, "verdict": "relevant", "note": FEEDBACK_NOTE}),
        ("phrase_add", {"topic_key": "team-safety", "phrase": "shared workspace monitors"}),
        ("topic_set_priority", {"topic_key": "team-safety", "priority": 3}),
        ("paper_read_next", {"paper_id": paper_id}),  # already read: rejected, with a message
    ):
        status, answer = _post(
            port, "/api/v1/requests", {"kind": kind, "payload": payload}, _operator_headers(port, csrf)
        )
        assert status == 202, answer
    applied = apply_operator_requests(app)
    assert len(applied) == 4 and all(outcome.result_message for outcome in applied)
    yield server, app, [outcome.result_message for outcome in applied]
    server.shutdown()
    server.server_close()
    app.close()


def _every_viewer_answer(server) -> list[str]:
    answers = _every_answer(server)
    answers.append(get(server, "/api/snapshot")[1].decode("utf-8"))
    answers.append(get(server, "/api/snapshot?hours=48")[1].decode("utf-8"))
    _, requests = get_json(server, "requests")
    for item in requests["items"]:
        answers.append(get(server, f"/api/v1/requests/{item['request_id']}")[1].decode("utf-8"))
    return answers


def test_no_path_login_result_message_or_question_reaches_a_viewer(steered_server):
    server, app, result_messages = steered_server
    home = str(app.config.home_dir)
    answers = _every_viewer_answer(server)
    assert len(answers) > len(LIST_ENDPOINTS)
    for answer in answers:
        assert home not in answer and json.dumps(home)[1:-1] not in answer
        assert OPERATOR_LOGIN not in answer
        assert PRIVATE_QUESTION not in answer and FEEDBACK_NOTE not in answer
        for message in result_messages:
            assert json.dumps(message)[1:-1] not in answer, message
    _, requests = get_json(server, "requests")
    assert requests["items"] and all(item["requested_by"] == ANONYMOUS_DASHBOARD_AUTHOR for item in requests["items"])
    assert all("result_message" not in item and "payload" not in item for item in requests["items"])
    _, jobs = get_json(server, "activity/jobs?limit=200")
    assert any(item["last_error"] == "cannot open source.pdf: permission denied" for item in jobs["items"])
    snapshot = json.loads(get(server, "/api/snapshot")[1])
    assert "home" not in snapshot["meta"]


def test_an_operator_still_sees_the_login_the_result_messages_and_the_paths(steered_server):
    server, app, result_messages = steered_server
    operator = tailscale_operator_headers(server, OPERATOR_LOGIN)
    _, requests = get_json(server, "requests", headers=operator)
    assert {item["requested_by"] for item in requests["items"]} == {f"dashboard:{OPERATOR_LOGIN}"}
    assert {item["result_message"] for item in requests["items"]} == set(result_messages)
    _, jobs = get_json(server, "activity/jobs?limit=200", headers=operator)
    assert any(str(app.config.home_dir) in (item["last_error"] or "") for item in jobs["items"])
    _, paper_list = get_json(server, "papers?limit=200", headers=operator)
    given_by = set()
    for item in paper_list["items"]:
        _, detail = get_json(server, f"papers/{item['paper_id']}", headers=operator)
        given_by |= {feedback["given_by"] for feedback in detail["feedback"]}
    assert f"dashboard:{OPERATOR_LOGIN}" in given_by


def test_paths_are_cut_to_their_file_name_and_dashboard_authors_are_anonymous():
    directories = ["/srv/paperwatch", "/home/someone"]
    answer = {
        "error": "cannot read /srv/paperwatch/state/x.sqlite3: locked; see /home/someone",
        "other": "/srv/paperwatch2/file stays, so does /srv/paperwatchers",
        "created_by": "dashboard:someone@example.com",
        "note": "dashboard:someone@example.com in free text is left alone",
        "list": ["/srv/paperwatch/output/daily/2026-12-19.md"],
    }
    shown = without_local_paths(answer, directories)
    assert shown["error"] == "cannot read x.sqlite3: locked; see [path]"
    assert shown["other"] == answer["other"]
    assert shown["created_by"] == ANONYMOUS_DASHBOARD_AUTHOR and shown["note"] == answer["note"]
    assert shown["list"] == ["2026-12-19.md"]
    latest = {"report_date": "2026-12-19", "output_path": "/srv/paperwatch/output/daily/2026-12-19.md"}
    snapshot: dict[str, Any] = {
        "meta": {"home": "/srv/paperwatch", "version": "1"},
        "now": {"report": {"latest": latest}},
    }
    shown_snapshot = snapshot_for_viewer(snapshot)
    assert shown_snapshot["meta"] == {"version": "1"}
    assert shown_snapshot["now"]["report"]["latest"]["output_path"] == "2026-12-19.md"
    assert snapshot["meta"]["home"] == "/srv/paperwatch" and latest["output_path"].startswith("/srv")  # a copy


def test_a_token_that_is_not_valid_unicode_is_an_ordinary_wrong_token(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    dashboard = Dashboard(app)
    try:
        body = b'{"token": "\\ud800"}'
        response, answer = dashboard.send("POST", "/api/v1/session", body, dashboard.headers())
        assert response.status == 401 and answer["error"]["code"] == "wrong_token"
        for _ in range(4):  # slowed like any wrong guess, and never a reason to turn the right token away
            dashboard.send("POST", "/api/v1/session", body, dashboard.headers())
        response, answer = dashboard.post("/api/v1/session", {"token": dashboard.token})
        assert response.status == 200 and answer["may_write"]
    finally:
        dashboard.close()
        app.close()


def test_a_request_whose_text_is_not_valid_unicode_is_refused_with_an_answer(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    run_one_full_day(app)
    dashboard = Dashboard(app)
    try:
        cookie, csrf = dashboard.sign_in()
        extra = {"Cookie": cookie, "X-Paperwatch-Csrf": csrf}
        for body in (
            b'{"kind": "phrase_add", "payload": {"topic_key": "team-safety", "phrase": "a \\udfff b"}}',
            b'{"kind": "paper_feedback", "payload": {"paper_id": "p_\\ud800", "verdict": "relevant"}}',
            b'{"kind": "\\ud800", "payload": {}}',
            b'{"kind": "topic_pause", "payload": {"\\ud800": 1}}',
        ):
            response, answer = dashboard.send("POST", "/api/v1/requests", body, dashboard.headers(**extra))
            assert response.status == 400 and answer["error"]["code"] == "malformed_body", (body, answer)
        # A secret header that is not ASCII is just a wrong one: the cookie alone is no session.
        response, answer = dashboard.send(
            "POST",
            "/api/v1/requests",
            b'{"kind": "topic_pause", "payload": {"topic_key": "team-safety"}}',
            {**dashboard.headers(Cookie=cookie), "X-Paperwatch-Csrf": "\xe9\xff"},
        )
        assert response.status == 401 and answer["error"]["code"] == "not_signed_in"
    finally:
        dashboard.close()
        app.close()


def test_a_failing_snapshot_answers_a_fixed_message_and_logs_the_detail(tmp_path, caplog):
    app = build_in_process_app(tmp_path / "home")
    secret = f"secret detail {app.config.home_dir}"

    class BrokenSnapshotProvider(SnapshotProvider):
        def build(self, history_hours: float) -> dict:
            raise RuntimeError(secret)

    provider = BrokenSnapshotProvider(app.config, default_history_hours=24, read_schedule=lambda **_window: NO_SCHEDULE)
    server = create_dashboard_server(app.config, port=0, snapshot_provider=provider)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with caplog.at_level(logging.ERROR):
            response, body = get(server, "/api/snapshot")
        assert response.status == 500
        assert b"secret detail" not in body and str(app.config.home_dir).encode() not in body
        assert json.loads(body)["error"]["code"] == "snapshot_failed"
        assert secret in caplog.text
    finally:
        server.shutdown()
        server.server_close()
        app.close()


def test_the_request_log_shows_control_characters_as_visible_escapes(tmp_path, caplog):
    app = build_in_process_app(tmp_path / "home")
    server = start_server(app)
    try:
        with (
            caplog.at_level(logging.DEBUG, logger="paperwatch.interfaces.dashboard.dashboard_server"),
            socket.create_connection(("127.0.0.1", server.server_port), timeout=10) as raw,
        ):
            raw.sendall(b"GET /x\x1b[31mred\x07 HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
            while raw.recv(4096):
                pass
        logged = "\n".join(record.getMessage() for record in caplog.records)
        assert "\\x1b[31mred\\x07" in logged
        assert "\x1b" not in logged and "\x07" not in logged
    finally:
        server.shutdown()
        server.server_close()
        app.close()
