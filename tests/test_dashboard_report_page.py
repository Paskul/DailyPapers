"""One report as the dashboard's report page gets it: each item's main result, limitation, links and feedback."""

from __future__ import annotations

import json

import pytest
from test_collection import test_clock  # noqa: F401  (pytest fixture)
from test_daily_report import (
    FIRST_REPORT_DATE,
    HOURS_TO_PASS_THE_FIRST_CUTOFF,
    add_reviewed_papers,
    app,  # noqa: F401
    publish,
)
from test_dashboard_writes import Dashboard

from paperwatch.app.operator_requests import apply_operator_requests
from paperwatch.interfaces.dashboard import operator_identity


@pytest.fixture
def reported(app, test_clock, monkeypatch):  # noqa: F811
    monkeypatch.setattr(operator_identity, "FAILED_SIGN_IN_DELAY_SECONDS", 0.05)
    [paper_id] = add_reviewed_papers(app, 1, strong=True)
    review_json = app.connection.execute("SELECT review_json FROM reviews").fetchone()[0]
    content = {
        **json.loads(review_json),
        "results": [{"claim": "Stops 9 of 10 runs", "conditions": "one robot", "passage_id": "A1"}],
        "limitations": [{"statement": "One robot.", "stated_by": "reviewer", "supporting_passage_ids": ["A1"]}],
    }
    app.connection.execute("UPDATE reviews SET review_json = ?", (json.dumps(content),))
    app.connection.execute(
        "INSERT INTO paper_aliases (provider, provider_paper_id, paper_id, asserted_by_route, first_seen_at) "
        "VALUES ('arxiv', '2601.01234', ?, 'test:fixture', '2026-11-16T11:00:00Z')",
        (paper_id,),
    )
    test_clock.advance(hours=HOURS_TO_PASS_THE_FIRST_CUTOFF)
    publish(app, FIRST_REPORT_DATE)
    running = Dashboard(app)
    yield running, paper_id
    running.close()


def report_item(dashboard: Dashboard, session: tuple[str, str] | None = None) -> dict:
    headers = {"Host": f"127.0.0.1:{dashboard.port}"}
    if session:
        headers |= {"Cookie": session[0], "X-Paperwatch-Csrf": session[1]}
    response, answer = dashboard.send("GET", f"/api/v1/reports/{FIRST_REPORT_DATE}", headers=headers)
    assert response.status == 200, answer
    [item] = answer["items"]
    return item


def test_a_report_item_carries_its_highlights_links_and_the_stored_and_waiting_feedback(reported):
    dashboard, paper_id = reported
    session = dashboard.sign_in()
    item = report_item(dashboard, session)
    assert item["main_result"] == {"claim": "Stops 9 of 10 runs", "conditions": "one robot"}
    assert item["limitation"] == {"statement": "One robot.", "inferred_by_reviewer": True}
    assert item["links"] == {"arxiv": "https://arxiv.org/abs/2601.01234"}
    assert item["feedback"] == [] and item["feedback_waiting"] == []
    assert "review_json" not in item

    response, _ = dashboard.post_request("paper_feedback", {"paper_id": paper_id, "verdict": "relevant"}, *session)
    assert response.status == 202
    waiting = report_item(dashboard, session)
    assert waiting["feedback"] == []
    assert waiting["feedback_waiting"] == [{"verdict": "relevant", "topic_key": None}]
    # which paper a feedback request concerns is the operator's only
    assert report_item(dashboard)["feedback_waiting"] == []

    apply_operator_requests(dashboard.app)
    stored = report_item(dashboard, session)
    assert stored["feedback_waiting"] == []
    assert stored["feedback"] and {entry["verdict"] for entry in stored["feedback"]} == {"relevant"}


def test_a_viewer_gets_the_highlights_without_the_private_question(reported):
    dashboard, _paper_id = reported
    question = dashboard.app.connection.execute("SELECT question FROM topic_revisions").fetchone()[0]
    dashboard.app.connection.execute(
        "UPDATE reviews SET review_json = json_set(review_json, '$.results[0].claim', ?)", (f"It answers: {question}",)
    )
    assert report_item(dashboard)["main_result"]["claim"] == "It answers: [private]"
