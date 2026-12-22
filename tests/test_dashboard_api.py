"""The dashboard's read API: every endpoint against a database after one full day, paging, the Host check, the
privacy of topic questions and seeds, untrusted titles as data, and that reading never writes."""

from __future__ import annotations

import hashlib
import http.client
import json
import threading
import urllib.parse

import pytest
from conftest import EXAMPLE_TOPIC_TOML, build_in_process_app
from test_dashboard_snapshot import NO_SCHEDULE, run_one_full_day

from paperwatch.config import load_app_config
from paperwatch.interfaces.dashboard.api_values import decode_cursor, encode_cursor
from paperwatch.interfaces.dashboard.dashboard_server import SnapshotProvider, create_dashboard_server
from paperwatch.interfaces.dashboard.private_text import without_private_text

PRIVATE_QUESTION = "Can a runtime monitor reject a joint robot plan before it blocks a human exit?"
HOSTILE_TITLE = '</script><img src=x onerror=alert(1)>\r\nSet-Cookie: stolen=1 "quoted" \u202e'
LIST_ENDPOINTS = (
    "overview",
    "reports",
    "papers",
    "topics",
    "topics?include_archived=1",
    "activity",
    "activity/log",
    "activity/jobs",
    "activity/jobs?status=waiting_for_batch",
    "activity/providers",
    "models",
    "quality",
    "requests",
    "session",
)

assert PRIVATE_QUESTION in EXAMPLE_TOPIC_TOML
# A Tailscale operator in tests: the header is believed from any local connection (the peer check needs Linux and
# tailscaled; tests of the check itself fake the socket owner).
TAILSCALE_OPERATOR_CONFIG = {
    "tailscale_logins = []": 'tailscale_logins = ["op@example.com"]',
    "trust_tailscale_header_from_any_local_process = false": "trust_tailscale_header_from_any_local_process = true",
}


def tailscale_operator_headers(server, login: str = "op@example.com") -> dict[str, str]:
    """The headers of a Tailscale operator's page: the login, and the secret its session answer offered."""
    _, session = get_json(server, "session", headers={"Tailscale-User-Login": login})
    assert session["viewer"] == "viewer" and session["csrf_token"], session  # offered, not yet an operator
    return {"Tailscale-User-Login": login, "X-Paperwatch-Csrf": session["csrf_token"]}


def start_server(app, **server_options):
    provider = SnapshotProvider(
        load_app_config(app.config.home_dir), default_history_hours=24, read_schedule=lambda **_window: NO_SCHEDULE
    )
    server = create_dashboard_server(
        load_app_config(app.config.home_dir), port=0, snapshot_provider=provider, **server_options
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def get(server, path: str, *, host: str | None = None, headers: dict[str, str] | None = None):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    connection.request("GET", path, headers={"Host": host or f"127.0.0.1:{server.server_port}", **(headers or {})})
    response = connection.getresponse()
    body = response.read()
    connection.close()
    return response, body


def get_json(server, path: str, **options):
    response, body = get(server, "/api/v1/" + path, **options)
    return response.status, json.loads(body)


@pytest.fixture(scope="module")
def day_server(tmp_path_factory):
    app = build_in_process_app(tmp_path_factory.mktemp("dashboard") / "home")
    run_one_full_day(app)
    app.connection.execute(  # an untrusted title, as a provider could send it
        "UPDATE papers SET title = ? WHERE paper_id = (SELECT MIN(paper_id) FROM papers)", (HOSTILE_TITLE,)
    )
    server = start_server(app)
    yield server, app
    server.shutdown()
    server.server_close()
    app.close()


def test_every_endpoint_answers_json_with_the_strict_headers(day_server):
    server, _app = day_server
    for endpoint in LIST_ENDPOINTS:
        response, body = get(server, "/api/v1/" + endpoint)
        assert response.status == 200, (endpoint, body[:300])
        assert response.getheader("Content-Type") == "application/json; charset=utf-8"
        assert "default-src 'none'" in response.getheader("Content-Security-Policy", "")
        assert response.getheader("Access-Control-Allow-Origin") is None
        assert isinstance(json.loads(body), dict)


def test_detail_endpoints_answer_for_every_listed_item_and_refuse_unknown_ones(day_server):
    server, _app = day_server
    _, papers = get_json(server, "papers?limit=200")
    paper_ids = [item["paper_id"] for item in papers["items"]]
    assert paper_ids
    read_paper = next(item for item in papers["items"] if item["review_count"])
    status, detail = get_json(server, f"papers/{read_paper['paper_id']}")
    assert status == 200 and detail["review"]["content"]["method"]["statement"]
    assert detail["scores"] and set(detail["scores"][0]["signals"]) >= {"question_similarity", "seed_similarity"}
    assert detail["review"]["topic_assessments"][0]["topic_key"] == "team-safety"
    _, reports = get_json(server, "reports")
    for report in reports["items"]:
        status, report_detail = get_json(server, f"reports/{report['report_date']}")
        assert status == 200 and len(report_detail["items"]) == report["item_count"]
    _, topics = get_json(server, "topics")
    for topic in topics["items"]:
        assert get_json(server, f"topics/{topic['topic_key']}")[0] == 200
        assert get_json(server, f"topics/{topic['topic_id']}")[0] == 200
    for missing in (
        "papers/p_0000000000000000",
        "papers/..%2Fconfig.toml",
        "reports/2001-01-01",
        "topics/nope",
        "requests/1",
        "no-such-endpoint",
    ):
        assert get_json(server, missing)[0] == 404, missing


def test_the_paper_list_pages_with_cursors_and_filters_without_gaps_or_repeats(day_server):
    server, _app = day_server
    _, everything = get_json(server, "papers?limit=200")
    seen: list[str] = []
    cursor = None
    while True:
        query = "papers?limit=2" + (f"&cursor={cursor}" if cursor else "")
        _, page = get_json(server, query)
        seen += [item["paper_id"] for item in page["items"]]
        cursor = page["next_cursor"]
        if cursor is None:
            break
    assert seen == [item["paper_id"] for item in everything["items"]]
    _, by_score = get_json(server, "papers?topic=team-safety&sort=raw_score&limit=200")
    scores = [item["raw_score"] for item in by_score["items"]]
    assert scores == sorted(scores, reverse=True) and scores
    _, searched = get_json(server, "papers?q=%25")  # a LIKE wildcard is searched for literally
    assert all("%" in item["title"] for item in searched["items"])
    for bad_query in (
        "papers?limit=0",
        "papers?limit=x",
        "papers?cursor=bm90IGEgY3Vyc29y",
        "papers?sort=raw_score",
        "papers?status=nonsense",
        "papers?from=2026-13-40",
        "papers?topic=missing",
        f"papers?cursor={encode_cursor([1.5, 'p'])}",
    ):
        assert get_json(server, bad_query)[0] == 400, bad_query


def test_a_cursor_is_opaque_data_and_a_forged_one_is_refused():
    assert decode_cursor(encode_cursor(["2026-01-01T00:00:00Z", "p_1"])) == ["2026-01-01T00:00:00Z", "p_1"]
    with pytest.raises(Exception, match="cursor"):
        decode_cursor(encode_cursor([{"nested": "object"}]))


def test_a_hostile_title_round_trips_as_plain_json_data(day_server):
    server, _app = day_server
    response, body = get(server, "/api/v1/papers?limit=200")
    titles = [item["title"] for item in json.loads(body)["items"]]
    assert HOSTILE_TITLE in titles  # exactly as stored: escaping is the page's textContent, not the server's
    assert response.getheader("Set-Cookie") is None
    assert response.getheader("X-Content-Type-Options") == "nosniff"  # the markup stays JSON text, never HTML
    assert all("stolen" not in value for _, value in response.getheaders())
    hostile_paper = json.loads(body)["items"][titles.index(HOSTILE_TITLE)]
    _, detail = get_json(server, f"papers/{hostile_paper['paper_id']}")
    assert detail["paper"]["title"] == HOSTILE_TITLE
    assert all(link.startswith(("https://arxiv.org/abs/", "https://doi.org/")) for link in detail["links"].values())


def _every_answer(server) -> list[str]:
    """The whole JSON of every endpoint, every detail page, and every review of every paper."""
    answers = []
    for endpoint in LIST_ENDPOINTS:
        answers.append(get(server, "/api/v1/" + endpoint)[1].decode("utf-8"))
    _, papers = get_json(server, "papers?limit=200")
    for item in papers["items"]:
        _, detail = get_json(server, f"papers/{item['paper_id']}")
        answers.append(json.dumps(detail))
        for review in detail["reviews"]:
            answers.append(
                get(server, f"/api/v1/papers/{item['paper_id']}?review_id={review['review_id']}")[1].decode()
            )
    _, topics = get_json(server, "topics?include_archived=1")
    for topic in topics["items"]:
        answers.append(get(server, f"/api/v1/topics/{topic['topic_id']}")[1].decode("utf-8"))
    _, reports = get_json(server, "reports")
    for report in reports["items"]:
        answers.append(get(server, f"/api/v1/reports/{report['report_date']}")[1].decode("utf-8"))
    return answers


def test_the_private_question_never_appears_for_a_viewer_who_is_not_signed_in(day_server):
    server, app = day_server
    # Even a title that quotes the question (a paper can say anything) is shown without it.
    app.connection.execute(
        "UPDATE papers SET title = ? WHERE paper_id = (SELECT MAX(paper_id) FROM papers)",
        (f"On the question: {PRIVATE_QUESTION}",),
    )
    answers = _every_answer(server)
    escaped_question = json.dumps(PRIVATE_QUESTION)[1:-1]
    assert len(answers) > len(LIST_ENDPOINTS)
    for answer in answers:
        assert PRIVATE_QUESTION not in answer and escaped_question not in answer
        assert "closest_seed_ids" not in answer and "example_papers" not in answer


def test_an_operator_sees_the_question_and_the_seeds(tmp_path):
    app = build_in_process_app(tmp_path / "home", config_replacements=TAILSCALE_OPERATOR_CONFIG)
    run_one_full_day(app)
    server = start_server(app)
    try:
        operator = tailscale_operator_headers(server)
        _, topic = get_json(server, "topics/team-safety", headers=operator)
        assert topic["question"] == PRIVATE_QUESTION and "example_papers" in topic
        _, anonymous_topic = get_json(server, "topics/team-safety")
        assert "question" not in anonymous_topic and "example_papers" not in anonymous_topic
        _, session = get_json(server, "session", headers=operator)
        assert session["may_write"] and session["operator"]["sign_in_method"] == "tailscale"
        # the login alone, without the secret (a wall screen, or another page): a viewer's answers
        _, login_only = get_json(server, "topics/team-safety", headers={"Tailscale-User-Login": "op@example.com"})
        assert "question" not in login_only
    finally:
        server.shutdown()
        server.server_close()
        app.close()


def test_the_redaction_guard_replaces_private_text_anywhere_in_an_answer():
    answer = {"a": [f"x {PRIVATE_QUESTION} y"], PRIVATE_QUESTION: 1, "n": 2, "short": "exit"}
    redacted = without_private_text(answer, [PRIVATE_QUESTION, "exit"])
    assert PRIVATE_QUESTION not in json.dumps(redacted) and redacted["short"] == "exit" and redacted["n"] == 2


def test_the_api_refuses_a_foreign_host_name(day_server):
    server, _app = day_server
    response, _ = get(server, "/api/v1/overview", host="attacker.example")
    assert response.status == 421  # a DNS-rebinding page cannot read the API


def test_reading_every_endpoint_never_changes_the_database(day_server):
    server, app = day_server
    database_path = app.config.database_path
    app.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    before = hashlib.sha256(database_path.read_bytes()).hexdigest()
    _every_answer(server)
    assert hashlib.sha256(database_path.read_bytes()).hexdigest() == before
    assert not (app.config.state_dir / "inbox").exists()


def test_the_overview_reports_the_funnel_queue_models_and_spend(day_server):
    server, _app = day_server
    _, overview = get_json(server, "overview")
    assert overview["funnel"]["found"] >= 1 and overview["funnel"]["read"] == 1
    assert overview["funnel"]["triaged"] == 0  # the day's paper was promoted without a rating
    assert overview["models"][0]["name"] == "default" and overview["models"][0]["state"] == "available"
    assert {"today_usd", "may_still_arrive_usd", "daily_limit_usd"} <= set(overview["spend"])
    assert "parked_jobs" in overview["batch_work"]
    assert any(alert["kind"] == "extractor_missing" for alert in overview["alerts"])


def test_paper_list_queries_walk_an_index_not_the_whole_catalog(day_server):
    _server, app = day_server
    rows = app.connection.execute(
        "EXPLAIN QUERY PLAN SELECT paper_id FROM papers AS paper WHERE paper.status = ? "
        "ORDER BY paper.discovered_at DESC, paper.paper_id DESC LIMIT 5",
        ("screened_out",),
    ).fetchall()
    plan_text = " ".join(str(tuple(row)) for row in rows)
    assert "papers_by_status_and_discovery_time" in plan_text and "TEMP B-TREE" not in plan_text
    rows = app.connection.execute(
        "EXPLAIN QUERY PLAN SELECT paper_id FROM papers AS paper ORDER BY paper.discovered_at DESC, "
        "paper.paper_id DESC LIMIT 5"
    ).fetchall()
    assert "papers_by_discovery_time" in " ".join(str(tuple(row)) for row in rows)


def test_query_strings_are_bounded(day_server):
    server, _app = day_server
    assert get_json(server, "papers?q=" + urllib.parse.quote("x" * 500))[0] == 400
    assert get_json(server, "papers?" + "&".join(f"f{index}=1" for index in range(100)))[0] == 400


def test_a_paper_kept_out_of_promotion_shows_its_rule_and_only_an_operator_sees_the_reason(day_server):
    server, app = day_server
    (excluded_id,) = app.connection.execute("SELECT MIN(paper_id) FROM papers").fetchone()
    related_id = "p_" + "0" * 16  # the seed it may copy (a private example paper)
    app.connection.execute(
        "INSERT OR REPLACE INTO paper_promotion_exclusions (paper_id, kind, reason, related_paper_id, recorded_at) "
        "VALUES (?, 'possible_copy', ?, ?, '2026-06-01T00:00:00Z')",
        (excluded_id, f"possible copy of {related_id} (seed or example paper)", None),
    )
    try:
        _, detail = get_json(server, f"papers/{excluded_id}")
        assert detail["exclusion"] == {"kind": "possible_copy", "reason": None, "related_paper_id": None}
        _, overview = get_json(server, "overview")
        assert overview["funnel"]["excluded_by_kind"] == {"possible_copy": 1}
        assert sum(overview["funnel"]["promoted_by_reason"].values()) == overview["funnel"]["promoted"]
        assert related_id not in json.dumps(detail)
    finally:
        app.connection.execute("DELETE FROM paper_promotion_exclusions WHERE paper_id = ?", (excluded_id,))


def test_an_operator_sees_why_a_paper_is_kept_out_of_promotion(tmp_path):
    app = build_in_process_app(tmp_path / "home", config_replacements=TAILSCALE_OPERATOR_CONFIG)
    run_one_full_day(app)
    (paper_id,) = app.connection.execute("SELECT MIN(paper_id) FROM papers").fetchone()
    app.connection.execute(
        "INSERT INTO paper_promotion_exclusions (paper_id, kind, reason, related_paper_id, recorded_at) "
        "VALUES (?, 'work_type_or_language', 'stated language xx is not admitted', NULL, '2026-06-01T00:00:00Z')",
        (paper_id,),
    )
    server = start_server(app)
    try:
        _, detail = get_json(server, f"papers/{paper_id}", headers=tailscale_operator_headers(server))
        assert detail["exclusion"]["reason"] == "stated language xx is not admitted"
    finally:
        server.shutdown()
        server.server_close()
        app.close()
