"""What a visitor who is not signed in may read at each `[dashboard] viewer_access` level, crawled over every route;
that the private seeds and examples never reach a viewer; and the server's limits on what a viewer can make it do
(the snapshot cache, slow and numerous connections, malformed requests, host names)."""

from __future__ import annotations

import dataclasses
import http.client
import json
import logging
import select
import socket
import threading
import time
from datetime import UTC, datetime

import pytest
from conftest import build_in_process_app
from test_dashboard_api import PRIVATE_QUESTION, get, get_json
from test_dashboard_snapshot import NO_SCHEDULE, run_one_full_day
from test_ranking_signals_and_fusion import catalogue_candidates

from paperwatch.config import load_app_config
from paperwatch.config.sections.dashboard import ViewerAccess, operator_token_path
from paperwatch.interfaces.dashboard import dashboard_api, dashboard_server
from paperwatch.interfaces.dashboard.api_values import ANONYMOUS_VIEWER
from paperwatch.interfaces.dashboard.dashboard_api import DashboardApi
from paperwatch.interfaces.dashboard.dashboard_server import (
    HISTORY_HOURS_CHOICES,
    ConnectionSlots,
    SnapshotProvider,
    build_allowed_host_names,
    create_dashboard_server,
)
from paperwatch.interfaces.dashboard.operator_token_file import create_operator_token
from paperwatch.interfaces.dashboard.page_version import compute_page_version
from paperwatch.interfaces.dashboard.private_text import without_private_papers
from paperwatch.interfaces.dashboard.viewer_access import LOWEST_LEVEL_BY_ROUTE, SNAPSHOT_ROUTE, viewer_may_read
from paperwatch.storage.database import write_transaction

SEED_ROUTE = "zotero-seed:LIBRARYKEY"


def _serve(app, viewer_access: ViewerAccess = ViewerAccess.RESULTS, *, banner: str | None = None, **dashboard_changes):
    base = load_app_config(app.config.home_dir)
    app_config = dataclasses.replace(
        base,
        dashboard=dataclasses.replace(base.dashboard, viewer_access=viewer_access.value, **dashboard_changes),
    )
    if banner is not None:
        app_config = dataclasses.replace(app_config, display=dataclasses.replace(app_config.display, banner=banner))
    provider = SnapshotProvider(app_config, default_history_hours=24, read_schedule=lambda **_window: NO_SCHEDULE)
    server = create_dashboard_server(app_config, port=0, snapshot_provider=provider)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _stop(server) -> None:
    server.shutdown()
    server.server_close()


@pytest.fixture(scope="module")
def private_seed_app(tmp_path_factory):
    """A day of work over more candidates, three of them private: one from the seed library, one a topic example,
    one marked `seed`; a phrase suggested from the example paper; and an operator token."""
    app = build_in_process_app(tmp_path_factory.mktemp("seeds") / "home")
    paper_ids = catalogue_candidates(app, routes_by_number={4: [SEED_ROUTE]})
    run_one_full_day(app)
    connection = app.connection
    library_paper, example_paper, marked_paper = paper_ids[4], paper_ids[3], paper_ids[2]
    (topic_id,) = connection.execute("SELECT topic_id FROM topics WHERE topic_key = 'team-safety'").fetchone()
    with write_transaction(connection):
        connection.execute(
            "INSERT INTO topic_seed_papers (topic_id, identifier, added_at, added_by) "
            "VALUES (?, 'fixture:candidate-3', '2026-06-01T00:00:00Z', 'cli')",
            (topic_id,),
        )
        connection.execute(
            "INSERT INTO paper_feedback (paper_id, topic_id, verdict, note, given_by, given_at) "
            "VALUES (?, ?, 'seed', NULL, 'cli', '2026-06-01T00:00:00Z')",
            (marked_paper, topic_id),
        )
        connection.execute(
            "INSERT INTO topic_queries (query_id, topic_id, phrase, origin, status, suggestion_reason, "
            "suggested_from_paper_id, created_at) VALUES ('tqp_seedsuggested', ?, 'plan monitors for teams', "
            "'suggested', 'proposed', 'close to an example', ?, '2026-06-01T00:00:00Z')",
            (topic_id, example_paper),
        )
    token = create_operator_token(operator_token_path(app.config.state_dir))
    yield app, (library_paper, example_paper, marked_paper), token
    app.close()


def _sign_in(server, token: str) -> dict[str, str]:
    port = server.server_port
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    connection.request(
        "POST",
        "/api/v1/session",
        body=json.dumps({"token": token}).encode(),
        headers={
            "Host": f"127.0.0.1:{port}",
            "Origin": f"http://127.0.0.1:{port}",
            "Content-Type": "application/json",
            "X-Paperwatch-Request": "1",
        },
    )
    response = connection.getresponse()
    body = json.loads(response.read())
    connection.close()
    cookie = response.getheader("Set-Cookie")
    assert cookie is not None and body["csrf_token"]
    return {"Cookie": cookie.split(";")[0], "X-Paperwatch-Csrf": body["csrf_token"]}


def _route_samples(server, operator: dict[str, str]) -> dict[str, list[str]]:
    """route name -> the paths that exercise it (every item of each list, as the operator lists them)."""
    _, papers = get_json(server, "papers?limit=200", headers=operator)
    _, topics = get_json(server, "topics?include_archived=1", headers=operator)
    _, reports = get_json(server, "reports", headers=operator)
    _, requests = get_json(server, "requests", headers=operator)
    samples = {route: [route] for route in LOWEST_LEVEL_BY_ROUTE if not route.endswith("/*")}
    samples["papers"] = ["papers?limit=200"]
    samples["activity/jobs"] = ["activity/jobs?limit=200"]
    samples["papers/*"] = [f"papers/{item['paper_id']}" for item in papers["items"]]
    samples["topics/*"] = [f"topics/{item['topic_id']}" for item in topics["items"]]
    samples["topics/*"] += [f"topics/{item['topic_key']}" for item in topics["items"]]
    samples["reports/*"] = [f"reports/{item['report_date']}" for item in reports["items"]]
    samples["requests/*"] = [f"requests/{item['request_id']}" for item in requests["items"]] or ["requests/1"]
    samples[SNAPSHOT_ROUTE] = ["/api/snapshot", "/api/snapshot?hours=168"]
    return samples


def _path(sample: str) -> str:
    return sample if sample.startswith("/") else "/api/v1/" + sample


def _api(app, server):
    return DashboardApi(
        load_app_config(app.config.home_dir),
        authenticator=server.authenticator,
        snapshot=dict,
        clock=lambda: datetime.now(UTC),
    )


def test_every_route_has_a_viewer_access_level_and_an_unlisted_one_is_for_the_operator_only(private_seed_app):
    app, _private, _token = private_seed_app
    server = _serve(app)
    try:
        routes = set(_api(app, server).route_names()) | {SNAPSHOT_ROUTE}
        assert routes == set(LOWEST_LEVEL_BY_ROUTE), routes ^ set(LOWEST_LEVEL_BY_ROUTE)
        assert not viewer_may_read("a/new/endpoint", ANONYMOUS_VIEWER, ViewerAccess.RESULTS)
    finally:
        _stop(server)


@pytest.mark.parametrize("viewer_access", list(ViewerAccess))
def test_each_viewer_access_level_answers_exactly_its_routes_over_every_route(private_seed_app, viewer_access):
    app, _private, token = private_seed_app
    server = _serve(app, viewer_access)
    try:
        operator = _sign_in(server, token)
        for route, samples in _route_samples(server, operator).items():
            for sample in samples:
                response, body = get(server, _path(sample))
                readable = {
                    ViewerAccess.NONE: route == "session",
                    ViewerAccess.STATUS: route in ("session", "status"),
                    ViewerAccess.RESULTS: True,
                }[viewer_access]
                if readable:
                    assert response.status in (200, 404), (route, sample, body[:200])
                else:
                    assert response.status == 401, (viewer_access, sample, body[:200])
                    assert json.loads(body)["error"]["code"] == "sign_in_required"
                    assert response.getheader("Content-Security-Policy")
                # the operator reads everything at every level
                operator_response, _ = get(server, _path(sample), headers=operator)
                assert operator_response.status in (200, 404), (route, sample)
        for page_path in ("/", "/js/main.js", "/css/dashboard.css", "/healthz"):
            assert get(server, page_path)[0].status == 200
        _, session = get_json(server, "session")
        assert session["viewer_access"] == viewer_access.value and session["csrf_token"] is None
    finally:
        _stop(server)


def test_the_status_answer_holds_no_title_topic_key_question_or_report_text(private_seed_app):
    app, _private, _token = private_seed_app
    server = _serve(app, ViewerAccess.STATUS)
    try:
        response, body = get(server, "/api/v1/status")
        assert response.status == 200
        text = body.decode("utf-8")
        status = json.loads(text)
        assert status["parts"]["worker"]["state"] and "funnel" in status and "spend" in status
        titles = [row[0] for row in app.connection.execute("SELECT title FROM papers")]
        keys = [row[0] for row in app.connection.execute("SELECT topic_key FROM topics")]
        paper_ids = [row[0] for row in app.connection.execute("SELECT paper_id FROM papers")]
        for forbidden in [*titles, *keys, *paper_ids, PRIVATE_QUESTION]:
            assert json.dumps(forbidden)[1:-1] not in text, forbidden
        for (output_path,) in app.connection.execute("SELECT output_path FROM reports"):
            assert output_path not in text
        assert "synthesis" not in text and "headline" not in text and "title" not in text
    finally:
        _stop(server)


def _viewer_crawl(server) -> list[str]:
    """Every answer a viewer can get: every route, every listed item, every review, both snapshot windows."""
    answers = []
    for route, samples in _route_samples(server, {}).items():
        for sample in samples:
            answers.append(get(server, _path(sample))[1].decode("utf-8"))
            if route == "papers/*":
                detail = json.loads(answers[-1])
                for review in detail.get("reviews", []):
                    answers.append(get(server, f"{_path(sample)}?review_id={review['review_id']}")[1].decode())
    return answers


def test_a_viewer_never_learns_which_papers_are_seeds_or_examples(private_seed_app):
    app, private_papers, token = private_seed_app
    server = _serve(app)
    try:
        answers = _viewer_crawl(server)
        assert len(answers) > 20
        for answer in answers:
            for paper_id in private_papers:
                assert paper_id not in answer, answer[max(0, answer.find(paper_id) - 300) : answer.find(paper_id) + 80]
            assert SEED_ROUTE not in answer and "LIBRARYKEY" not in answer
            assert '"verdict": "seed"' not in answer
            assert "relevance_sha256" not in answer and "change_note" not in answer
        for paper_id in private_papers:
            assert get_json(server, f"papers/{paper_id}")[0] == 404
        _, topic = get_json(server, "topics/team-safety")
        suggested = next(phrase for phrase in topic["phrases"] if phrase["query_id"] == "tqp_seedsuggested")
        assert suggested["suggested_from_paper_id"] is None and suggested["suggested_from_title"] is None
        assert get_json(server, f"papers?route={SEED_ROUTE}")[1]["items"] == []
        # the operator still sees all of it
        operator = _sign_in(server, token)
        _, listed = get_json(server, "papers?limit=200", headers=operator)
        assert set(private_papers) <= {item["paper_id"] for item in listed["items"]}
        assert SEED_ROUTE in listed["routes"]
        _, detail = get_json(server, f"papers/{private_papers[2]}", headers=operator)
        assert any(entry["verdict"] == "seed" for entry in detail["feedback"])
    finally:
        _stop(server)


def test_a_private_paper_is_dropped_from_lists_and_references_to_it_are_cleared():
    private = frozenset({"p_seed"})
    answer = {
        "items": [{"paper_id": "p_seed", "title": "Seed"}, {"paper_id": "p_open", "title": "Open"}],
        "matches": [{"other_paper_id": "p_seed"}],
        "phrase": {"suggested_from_paper_id": "p_seed", "suggested_from_title": "Seed", "phrase": "x"},
        "exclusion": {"related_paper_id": "p_seed", "kind": "possible_copy"},
    }
    shown = without_private_papers(answer, private)
    assert shown["items"] == [{"paper_id": "p_open", "title": "Open"}] and shown["matches"] == []
    assert shown["phrase"] == {"suggested_from_paper_id": None, "suggested_from_title": None, "phrase": "x"}
    assert shown["exclusion"] == {"related_paper_id": None, "kind": "possible_copy"}


def test_a_session_cookie_without_its_secret_reads_what_a_viewer_reads(private_seed_app):
    app, _private, token = private_seed_app
    server = _serve(app, ViewerAccess.NONE)
    try:
        operator = _sign_in(server, token)
        assert get_json(server, "topics/team-safety", headers=operator)[1]["question"] == PRIVATE_QUESTION
        cookie_only = {"Cookie": operator["Cookie"]}
        status, answer = get_json(server, "topics/team-safety", headers=cookie_only)
        assert status == 401 and answer["error"]["code"] == "sign_in_required"
        _, session = get_json(server, "session", headers=cookie_only)
        assert session["viewer"] == "viewer" and session["csrf_token"] is None
    finally:
        _stop(server)


@pytest.mark.parametrize(
    ("viewer_access", "visitor_sees_banner"),
    [(ViewerAccess.NONE, False), (ViewerAccess.STATUS, True), (ViewerAccess.RESULTS, True)],
)
def test_a_visitor_at_viewer_access_none_gets_no_banner_and_the_operator_always_does(
    private_seed_app, viewer_access, visitor_sees_banner
):
    app, _private, token = private_seed_app
    server = _serve(app, viewer_access, banner="Lab dashboard: internal")
    try:
        _, visitor_session = get_json(server, "session")
        assert visitor_session["banner"] == ("Lab dashboard: internal" if visitor_sees_banner else None)
        _, operator_session = get_json(server, "session", headers=_sign_in(server, token))
        assert operator_session["viewer"] == "operator" and operator_session["banner"] == "Lab dashboard: internal"
        assert visitor_session["page_version"] == operator_session["page_version"] == compute_page_version()
    finally:
        _stop(server)


# --------------------------------------------------------------------------------------------------------------------
# What a viewer can make the server do
# --------------------------------------------------------------------------------------------------------------------


def test_the_snapshot_cache_holds_at_most_one_entry_per_offered_window(private_seed_app):
    app, _private, _token = private_seed_app
    provider = SnapshotProvider(app.config, default_history_hours=24, read_schedule=lambda **_window: NO_SCHEDULE)
    built: list[float] = []

    def build(history_hours: float) -> dict[str, float]:
        built.append(history_hours)
        return {"hours": history_hours}

    provider.build = build  # type: ignore[method-assign]
    for index in range(300):
        provider.snapshot_json(6 + index * 0.37)
    provider.snapshot_json(float("nan"))
    provider.snapshot_json(1e300)
    assert len(provider._cache) <= len(HISTORY_HOURS_CHOICES) + 1
    assert set(built) <= set(HISTORY_HOURS_CHOICES)


def test_connections_are_limited_per_client_address_and_in_total():
    slots = ConnectionSlots(total=4, per_address=2)
    assert slots.acquire("10.0.0.1") and slots.acquire("10.0.0.1")
    assert not slots.acquire("10.0.0.1")  # one address may not take every slot
    assert slots.acquire("127.0.0.1") and slots.acquire("127.0.0.1")
    assert not slots.acquire("10.0.0.9")  # all four taken
    slots.release("10.0.0.1")
    assert slots.acquire("10.0.0.9")


def test_a_client_that_sends_its_request_slowly_is_dropped_at_the_whole_request_deadline(private_seed_app, monkeypatch):
    monkeypatch.setattr(dashboard_server, "REQUEST_DEADLINE_SECONDS", 1.0)
    app, _private, _token = private_seed_app
    server = _serve(app)
    try:
        slow = socket.create_connection(("127.0.0.1", server.server_port), timeout=10)
        slow.sendall(b"GET /healthz HTTP/1.0\r\n")
        started = time.monotonic()
        dropped_after = None
        for _ in range(24):  # one header byte every 0.25 s: each read is quick, the whole request is not
            time.sleep(0.25)
            try:
                if select.select([slow], [], [], 0)[0] and slow.recv(1024) == b"":
                    dropped_after = time.monotonic() - started
                    break
                slow.sendall(b"X")
            except OSError:
                dropped_after = time.monotonic() - started
                break
        slow.close()
        assert dropped_after is not None and dropped_after < 2.5
        assert get(server, "/healthz")[0].status == 200
    finally:
        _stop(server)


def test_malformed_requests_get_a_short_answer_with_the_security_headers_and_one_log_line(private_seed_app, caplog):
    app, _private, _token = private_seed_app
    server = _serve(app)
    port = server.server_port
    try:
        for request_line in (b"TRACE / HTTP/1.0\r\n\r\n", b"GET / HTTP/9.9\r\n\r\n", b"GARBAGE\r\n\r\n"):
            raw = socket.create_connection(("127.0.0.1", port), timeout=10)
            raw.sendall(request_line)
            answer = b""
            while chunk := raw.recv(65536):
                answer += chunk
            raw.close()
            head = answer.split(b"\r\n\r\n", 1)[0].decode("latin-1")
            assert head.startswith(("HTTP/1.0 4", "HTTP/1.0 5")), head
            assert "Content-Security-Policy:" in head and "Cross-Origin-Opener-Policy: same-origin" in head
        cursor = "WzEwMDAwMDAwMDAwMDAwMDAwMDAwMDAwMDAwXQ=="  # [100000000000000000000000000]
        assert get_json(server, f"requests?cursor={cursor}")[0] == 400
        with caplog.at_level(logging.DEBUG, logger="paperwatch.interfaces.dashboard"):
            hangup = socket.create_connection(("127.0.0.1", port), timeout=10)
            hangup.sendall(b"GET /api/v1/overview HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n")
            hangup.close()
            time.sleep(0.5)
        assert not [record for record in caplog.records if record.exc_info and record.levelno >= logging.WARNING]
    finally:
        _stop(server)


def test_a_body_length_that_is_not_ascii_digits_is_refused():
    from email.message import Message

    from paperwatch.interfaces.dashboard.api_values import ApiRefusal
    from paperwatch.interfaces.dashboard.write_requests import check_write_headers

    for length in ("\u00b2", "\u0663", "+5", "1e3"):
        headers = Message()
        for name, value in {
            "Content-Type": "application/json",
            "Origin": "http://h",
            "X-Paperwatch-Request": "1",
            "Content-Length": length,
        }.items():
            headers[name] = value
        with pytest.raises(ApiRefusal):
            check_write_headers(headers, expected_origin="http://h")


def test_a_view_that_fails_unexpectedly_answers_500_with_one_log_line(private_seed_app, monkeypatch, caplog):
    app, _private, _token = private_seed_app
    server = _serve(app)
    try:

        def failing_view(_request):
            raise OverflowError("Python int too large to convert to SQLite INTEGER")

        monkeypatch.setattr(dashboard_api, "build_model_usage", failing_view)
        with caplog.at_level(logging.WARNING, logger="paperwatch.interfaces.dashboard.dashboard_api"):
            answer = _api(app, server).answer_get("/api/v1/models", "", ANONYMOUS_VIEWER)
        assert answer.status == 500 and answer.body["error"]["code"] == "internal_error"
        assert "SQLite" not in json.dumps(answer.body)
        assert len(caplog.records) == 1 and "OverflowError" in caplog.records[0].getMessage()
    finally:
        _stop(server)


def test_only_loopback_names_the_listen_address_and_the_operators_names_are_allowed_hosts(private_seed_app):
    machine_name = socket.gethostname().lower()
    allowed = build_allowed_host_names("127.0.0.1", ("Dash.Example.ts.net.",))
    assert allowed == {"localhost", "127.0.0.1", "::1", "dash.example.ts.net"}
    assert machine_name not in allowed and machine_name.split(".")[0] not in allowed
    app, _private, _token = private_seed_app
    server = _serve(app, allowed_host_names=("dash.example.ts.net",))
    try:
        assert get(server, "/api/v1/session", host=f"{machine_name}:{server.server_port}")[0].status == 421
        assert get(server, "/api/v1/session", host="dash.example.ts.net")[0].status == 200
    finally:
        _stop(server)


def test_doctor_names_what_visitors_read_and_how_the_operator_is_recognized(private_seed_app):
    from paperwatch.interfaces.cli.commands.dashboard_sign_in_check import check_dashboard_sign_in

    app, _private, _token = private_seed_app
    results = {result.check_name: result for result in check_dashboard_sign_in(app)}
    assert set(results) == {"viewers", "tailscale identity", "token"}
    assert "papers" in results["viewers"].detail and "viewer_access" in results["viewers"].detail
    assert (
        results["tailscale identity"].verdict == "PASS"
        and "no Tailscale login is configured" in results["tailscale identity"].detail
    )
    assert "paperwatch dashboard token" in results["token"].detail
