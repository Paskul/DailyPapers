"""The dashboard API's abstract triage (overview, topics, the papers list and the paper view), today's notes, the
parts of hosted spend, the report time zone for the page, and the notice that says where a topic's text goes."""

from __future__ import annotations

import json
import sqlite3
from types import SimpleNamespace

import pytest
from conftest import build_in_process_app
from test_dashboard_api import TAILSCALE_OPERATOR_CONFIG, get_json, start_server, tailscale_operator_headers
from test_dashboard_snapshot import run_one_full_day
from test_ranking_signals_and_fusion import catalogue_candidates

from paperwatch.core.abstract_triage import ShortlistInclusion
from paperwatch.core.clock import format_utc_timestamp, utc_now
from paperwatch.interfaces.dashboard.api_topics import describe_where_text_goes
from paperwatch.interfaces.dashboard.api_triage import current_relevance_json, describe_triage_overview
from paperwatch.storage.abstract_triage_store import (
    ShortlistEntry,
    TopicTriageRun,
    TriageRatingRecord,
    record_triage_answers,
    replace_topic_shortlist,
    store_topic_triage_run,
)
from paperwatch.storage.dashboard_triage_queries import count_abstracts_rated_between, load_paper_triage
from paperwatch.storage.database import write_transaction
from paperwatch.storage.title_only_notes import NewTitleOnlyNote, NoteReason, record_title_only_note
from paperwatch.topics.active_topics import load_active_topics

MODEL_REASON = "The abstract studies exactly the monitored hand-over the topic asks about."


def _topic_and_relevance(connection, topic_key: str) -> tuple[str, str]:
    """The topic's id and its effective relevance hash, the one the triage role rates under."""
    topic = next(topic for topic in load_active_topics(connection) if topic.topic_key == topic_key)
    return topic.topic_id, topic.relevance_sha256


@pytest.fixture(scope="module")
def triage_server(tmp_path_factory):
    """One full day, then a short list of three for team-safety: one rated 4, one rated 1, one waiting; and a note."""
    app = build_in_process_app(
        tmp_path_factory.mktemp("triage") / "home",
        config_replacements=TAILSCALE_OPERATOR_CONFIG,
    )
    catalogue_candidates(app)  # more candidates, screened for the topic by the day's collect
    run_one_full_day(app)
    connection = app.connection
    topic_id, relevance = _topic_and_relevance(connection, "team-safety")
    paper_ids = [
        row[0]
        for row in connection.execute(
            "SELECT paper_id FROM candidate_topic_scores WHERE topic_id = ? ORDER BY paper_id LIMIT 4", (topic_id,)
        )
    ]
    assert len(paper_ids) == 4
    moment = format_utc_timestamp(utc_now())
    with write_transaction(connection):
        replace_topic_shortlist(
            connection,
            topic_id,
            relevance,
            [ShortlistEntry(paper_id, ShortlistInclusion.TOP, rank) for rank, paper_id in enumerate(paper_ids[:3], 1)],
            moment,
        )
        record_triage_answers(
            connection,
            topic_id=topic_id,
            relevance_sha256=relevance,
            ratings=[TriageRatingRecord(paper_ids[0], 4, MODEL_REASON), TriageRatingRecord(paper_ids[1], 1, "Off.")],
            unanswered_paper_ids=[],
            model_name="default",
            model_identity="fake",
            job_id=None,
            moment=moment,
        )
        store_topic_triage_run(
            connection,
            TopicTriageRun(
                topic_id,
                moment,
                pool_size=40,
                shortlist_size=3,
                new_release_count=0,
                exploration_count=0,
                empty_slots=2,
                fell_back=False,
            ),
        )
        record_title_only_note(
            connection, NewTitleOnlyNote(paper_ids[3], topic_id, NoteReason.NO_TEXT_TO_READ, rank_in_topic=2), moment
        )
    server = start_server(app)
    yield server, app, paper_ids
    server.shutdown()
    server.server_close()
    app.close()


def test_the_session_tells_the_page_the_report_time_zone(triage_server):
    server, app, _paper_ids = triage_server
    _, session = get_json(server, "session")
    assert session["timezone"] == app.config.report.timezone
    assert session["viewer"] == "viewer"


def test_before_the_first_collect_there_are_no_triage_numbers():
    assert describe_triage_overview({}) is None


def test_the_overview_counts_the_short_lists_todays_ratings_empty_slots_and_notes(triage_server):
    server, _app, _paper_ids = triage_server
    _, overview = get_json(server, "overview")
    funnel = overview["funnel"]
    assert funnel["shortlisted"] == 3 and funnel["triaged"] == 2
    assert funnel["noted"] == 1 and funnel["noted_by_topic"] == {"team-safety": 1}
    triage = overview["triage"]
    assert (triage["listed"], triage["rated"], triage["waiting"], triage["empty_slots"]) == (3, 2, 1, 2)
    [topic_line] = triage["topics"]
    assert topic_line["topic_key"] == "team-safety" and topic_line["rated_by_rating"]["4"] == 1


def test_an_abstract_rated_for_two_topics_counts_once_in_the_funnel_of_the_day():
    connection = sqlite3.connect(":memory:")
    connection.execute("CREATE TABLE abstract_triage_ratings (paper_id TEXT, topic_id TEXT, rated_at TEXT)")
    connection.executemany(
        "INSERT INTO abstract_triage_ratings VALUES (?, ?, '2026-12-01T08:00:00Z')",
        [("p_1", "tpc_a"), ("p_1", "tpc_b"), ("p_2", "tpc_a")],
    )
    assert count_abstracts_rated_between(connection, "2026-12-01T00:00:00Z", "2026-12-02T00:00:00Z") == 2


def test_the_topic_shows_its_short_list_with_ratings_and_its_funnel_counts_notes(triage_server):
    server, _app, paper_ids = triage_server
    _, topic = get_json(server, "topics/team-safety")
    triage = topic["triage"]
    assert [entry["paper_id"] for entry in triage["short_list"]] == paper_ids[:3]
    assert [entry["rating"] for entry in triage["short_list"]] == [4, 1, None]
    assert triage["waiting"] == 1 and triage["empty_slots"] == 2
    assert all(
        set(entry) == {"paper_id", "title", "inclusion", "fused_rank", "rating", "first_shortlisted_at"}
        for entry in triage["short_list"]
    )  # no model reason in the topic view
    _, topics = get_json(server, "topics")
    [listed] = [item for item in topics["items"] if item["topic_key"] == "team-safety"]
    assert (listed["funnel"]["shortlisted"], listed["funnel"]["triaged"], listed["funnel"]["noted_papers"]) == (3, 2, 1)


def test_the_papers_list_filters_and_sorts_by_the_current_abstract_rating(triage_server):
    server, _app, paper_ids = triage_server
    _, rated = get_json(server, "papers?topic=team-safety&triage=rated&limit=200")
    assert {item["paper_id"] for item in rated["items"]} == set(paper_ids[:2])
    _, waiting = get_json(server, "papers?topic=team-safety&triage=waiting")
    assert [item["paper_id"] for item in waiting["items"]] == [paper_ids[2]]
    _, listed = get_json(server, "papers?triage=shortlisted")
    assert {item["paper_id"] for item in listed["items"]} == set(paper_ids[:3])
    _, by_rating = get_json(server, "papers?topic=team-safety&sort=triage_rating&limit=1")
    assert [item["triage_rating"] for item in by_rating["items"]] == [4]
    status, second_page = get_json(
        server, f"papers?topic=team-safety&sort=triage_rating&limit=1&cursor={by_rating['next_cursor']}"
    )
    assert status == 200 and [item["triage_rating"] for item in second_page["items"]] == [1]
    assert second_page["next_cursor"] is None
    assert get_json(server, "papers?sort=triage_rating")[0] == 400  # a rating order needs a topic
    assert get_json(server, "papers?triage=nonsense")[0] == 400
    assert get_json(server, f"papers?topic=team-safety&sort=fused_score&cursor={by_rating['next_cursor']}")[0] == 400


def test_the_paper_view_gives_the_rating_to_everyone_and_the_model_reason_to_the_operator_only(triage_server):
    server, _app, paper_ids = triage_server
    _, detail = get_json(server, f"papers/{paper_ids[0]}")
    [rating] = detail["triage"]
    assert rating["rating"] == 4 and rating["current"] and rating["shortlisted"] and rating["reason"] is None
    _, operator_detail = get_json(server, f"papers/{paper_ids[0]}", headers=tailscale_operator_headers(server))
    assert operator_detail["triage"][0]["reason"] == MODEL_REASON
    _, unrated = get_json(server, f"papers/{paper_ids[2]}")
    assert unrated["triage"][0]["rating"] is None and unrated["triage"][0]["shortlisted"]


def test_a_rating_is_current_only_under_the_topics_present_effective_relevance_hash(triage_server):
    _server, app, paper_ids = triage_server
    topic_id, relevance = _topic_and_relevance(app.connection, "team-safety")
    rated = load_paper_triage(app.connection, paper_ids[0], json.dumps({topic_id: relevance}))
    assert [(entry.rating, entry.current) for entry in rated] == [(4, True)]
    # A marked example paper changes the effective hash, not the revision's: the rating is then stale.
    stale = load_paper_triage(app.connection, paper_ids[0], json.dumps({topic_id: "0" * 64}))
    assert [(entry.rating, entry.current) for entry in stale] == [(4, False)]
    assert json.loads(current_relevance_json(app.connection))[topic_id] == relevance


def test_a_noted_paper_says_whether_it_still_waits_for_a_text(triage_server):
    server, app, paper_ids = triage_server
    _, detail = get_json(server, f"papers/{paper_ids[3]}")
    has_abstract = app.connection.execute(
        "SELECT 1 FROM paper_editions WHERE paper_id = ? AND TRIM(COALESCE(abstract, '')) != ''", (paper_ids[3],)
    ).fetchone()
    assert detail["note"]["still_without_text"] is (has_abstract is None)


def test_hosted_spend_is_split_into_answered_running_and_unknown_parts(triage_server):
    server, _app, _paper_ids = triage_server
    _, overview = get_json(server, "overview")
    spend = overview["spend"]
    for total, parts in (
        (spend["today_usd"], spend["today_parts"]),
        (spend["this_month_usd"], spend["this_month_parts"]),
    ):
        assert set(parts) == {"answered_usd", "running_usd", "unknown_usd"}
        assert sum(parts.values()) == pytest.approx(total)
    _, models = get_json(server, "models")
    assert models["spend"]["today_parts"] == spend["today_parts"]


def test_the_phrase_notice_says_where_the_question_goes_for_the_configured_models(triage_server):
    server, _app, _paper_ids = triage_server
    _, topic = get_json(server, "topics/team-safety")
    assert "never sent to a paper provider" in topic["phrase_notice"]
    assert "no role is routed to a hosted model" in topic["phrase_notice"]
    assert topic["question_reaches_hosted_model"] is False
    hosted_setup = SimpleNamespace(
        role_limits={"reviewer": SimpleNamespace(model="hosted"), "abstract_triage": SimpleNamespace(model="default")},
        models_by_name={"default": SimpleNamespace(is_hosted=False), "hosted": SimpleNamespace(is_hosted=True)},
    )
    notice = describe_where_text_goes(hosted_setup)  # type: ignore[arg-type]
    assert "never sent to a paper provider" in notice and notice.endswith("provider: reviewer.")
    assert "abstract triage" not in notice


def test_nothing_new_in_these_answers_reaches_a_viewer_who_is_not_signed_in(triage_server):
    server, _app, paper_ids = triage_server
    for path in ("overview", "topics/team-safety", f"papers/{paper_ids[0]}", "papers?triage=rated", "session"):
        _, answer = get_json(server, path)
        text = str(answer)
        assert MODEL_REASON not in text and "op@example.com" not in text, path


def _store_run(app, **changes):
    topic_id, _relevance = _topic_and_relevance(app.connection, "team-safety")
    fields = {
        "pool_size": 40,
        "shortlist_size": 3,
        "new_release_count": 0,
        "exploration_count": 0,
        "empty_slots": 2,
        "fell_back": False,
    }
    with write_transaction(app.connection):
        store_topic_triage_run(
            app.connection,
            TopicTriageRun(topic_id, format_utc_timestamp(utc_now()), **{**fields, **changes}),
        )


def test_kept_open_slots_are_their_own_number_beside_the_empty_slots(triage_server):
    server, app, _paper_ids = triage_server
    _, overview = get_json(server, "overview")
    assert overview["triage"]["slots_awaiting_ratings"] == 0
    assert overview["triage"]["topics"][0]["slots_awaiting_ratings"] == 0
    _store_run(app, empty_slots=0, slots_awaiting_ratings=2)
    try:
        _, overview = get_json(server, "overview")
        assert (overview["triage"]["empty_slots"], overview["triage"]["slots_awaiting_ratings"]) == (0, 2)
        _, topic = get_json(server, "topics/team-safety")
        assert topic["triage"]["slots_awaiting_ratings"] == 2 and topic["triage"]["empty_slots"] == 0
    finally:
        _store_run(app)


def test_the_status_line_says_slots_are_kept_open_not_empty(triage_server, capsys):
    _server, app, _paper_ids = triage_server
    from paperwatch.interfaces.cli.commands.triage_status import print_triage_status

    _store_run(app, empty_slots=0, slots_awaiting_ratings=2)
    try:
        print_triage_status(app.connection)
        output = capsys.readouterr().out
        assert "2 slots kept open until the new abstracts are rated" in output and "left empty" not in output
    finally:
        _store_run(app)


def test_a_triage_fallback_is_an_alert_only_while_a_topic_fell_back(triage_server):
    server, app, _paper_ids = triage_server
    _, overview = get_json(server, "overview")
    assert not any(alert["kind"] == "triage_fell_back" for alert in overview["alerts"])
    _store_run(app, fell_back=True)
    try:
        _, overview = get_json(server, "overview")
        [alert] = [alert for alert in overview["alerts"] if alert["kind"] == "triage_fell_back"]
        assert alert["severity"] == "warning" and alert["count"] == 1
        assert "1 topic fell back" in alert["message"] and "max_wait_hours" in alert["message"]
    finally:
        _store_run(app)
