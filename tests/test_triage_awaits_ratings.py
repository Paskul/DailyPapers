"""A collect that searches and knows a follow-up pass will come (`collect --await-ratings`, what `paperwatch run`
passes) keeps a topic's reading slots open while its new short list waits for abstract ratings, so today's
best-rated papers are read today; a collect by hand promotes from the ratings that exist, as before."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from fake_arxiv_html import arxiv_html_paper
from fake_paper_providers import FakePaperProviders
from test_abstract_triage import collect, promoted, work_until_idle
from test_collection import make_gateway
from test_dashboard_writes import _append

from paperwatch.app.collect_run import run_collection
from paperwatch.app.context import AppContext
from paperwatch.app.corpus_loading import load_corpus_into_database
from paperwatch.app.demo_home import create_demo_home
from paperwatch.app.scheduler.scheduler_run import read_run_history
from paperwatch.core.graded_corpus import load_graded_corpus
from paperwatch.core.paper_records import CollectedPaperRecord
from paperwatch.interfaces.cli.commands.collect_command import run_collect_command
from paperwatch.models.types import StructuredRequest
from paperwatch.roles.fake_answers import build_fake_model_client
from paperwatch.storage.abstract_triage_store import load_slots_awaiting_ratings_since
from paperwatch.storage.catalog import record_collected_paper
from paperwatch.storage.database import write_transaction

TITLE_KEY_CHARACTERS = 60
DEFAULT_RATING = 3


def title_key(title: str) -> str:
    return " ".join(title.split())[:TITLE_KEY_CHARACTERS]


class ScriptedRatings:
    """The fake model's abstract ratings: {(topic key, title key): rating}, DEFAULT_RATING for the rest."""

    def __init__(self, default: int = DEFAULT_RATING) -> None:
        self.default = default
        self.by_topic_and_title: dict[tuple[str, str], int] = {}

    def __call__(self, request: StructuredRequest) -> str:
        assert request.role_input is not None
        topic_key = request.role_input["topic"]["topic_key"]
        return json.dumps(
            {
                "ratings": [
                    {
                        "candidate_id": candidate["candidate_id"],
                        "rating": self.by_topic_and_title.get((topic_key, title_key(candidate["title"])), self.default),
                        "reason": "Scripted test rating.",
                    }
                    for candidate in request.role_input["candidates"]
                ]
            }
        )


def home_with_topics(tmp_path: Path, ratings: ScriptedRatings, topic_count: int, daily_limit: int) -> AppContext:
    """The demo home with its graded corpus, only the first `topic_count` topics active."""
    config = create_demo_home(tmp_path / "home")
    loader = AppContext.load(config.home_dir, model_backend=build_fake_model_client())
    load_corpus_into_database(loader.connection, load_graded_corpus())
    loader.close()
    app = AppContext.load(config.home_dir, model_backend=build_fake_model_client({"abstract_triage": ratings}))
    app.config = replace(app.config, screening=replace(app.config.screening, daily_promotion_limit=daily_limit))
    topic_rows = app.connection.execute(
        "SELECT topic_id FROM topics WHERE status = 'active' ORDER BY topic_key"
    ).fetchall()
    with write_transaction(app.connection):
        for row in topic_rows[topic_count:]:
            app.connection.execute("UPDATE topics SET status = 'archived' WHERE topic_id = ?", (row["topic_id"],))
    return app


def topics(app: AppContext) -> list[tuple[str, str]]:
    return [
        (row["topic_id"], row["topic_key"])
        for row in app.connection.execute(
            "SELECT topic_id, topic_key FROM topics WHERE status = 'active' ORDER BY topic_key"
        )
    ]


def shortlist(app: AppContext, topic_id: str) -> list[tuple[str, str]]:
    """The topic's top short-list entries, best fused rank first, as (paper id, title key)."""
    return [
        (row["paper_id"], title_key(row["title"]))
        for row in app.connection.execute(
            """SELECT shortlist.paper_id, papers.title FROM abstract_triage_shortlist AS shortlist
               JOIN papers ON papers.paper_id = shortlist.paper_id
               WHERE shortlist.topic_id = ? AND shortlist.inclusion = 'top' ORDER BY shortlist.fused_rank""",
            (topic_id,),
        )
    ]


def forget_ratings(app: AppContext, topic_id: str, paper_ids: list[str]) -> None:
    """Make these papers newcomers of the topic: on its short list, never rated."""
    with write_transaction(app.connection):
        app.connection.executemany(
            "DELETE FROM abstract_triage_ratings WHERE topic_id = ? AND paper_id = ?",
            [(topic_id, paper_id) for paper_id in paper_ids],
        )


def searching_collect(app: AppContext, tmp_path: Path, *, await_ratings: bool) -> list[str]:
    """A collect that runs its search stage (an empty recorded replay stands in for the live searches)."""
    empty_replay = tmp_path / "no_new_records.json"
    empty_replay.write_text("[]")
    lines: list[str] = []
    failure = run_collection(
        app,
        fixture_paths=[empty_replay],
        run_live_searches=False,
        run_mode="fixture",
        report_line=lines.append,
        await_ratings=await_ratings,
    )
    assert failure is None
    return lines


def triage_line(lines: list[str]) -> str:
    return next(line for line in lines if line.startswith("Abstract triage:"))


def topic_run(app: AppContext, topic_id: str) -> dict[str, Any]:
    row = app.connection.execute("SELECT * FROM abstract_triage_topic_runs WHERE topic_id = ?", (topic_id,)).fetchone()
    return dict(row)


def second_day(tmp_path: Path) -> tuple[AppContext, ScriptedRatings, list[str], list[str]]:
    """Yesterday's ratings left two papers rated 3 (fewer than the day's 4 slots) and the rest below the minimum;
    three papers near the top are new today and unrated. Returns the app, the ratings, the leftovers, the newcomers."""
    ratings = ScriptedRatings(default=1)
    app = home_with_topics(tmp_path, ratings, topic_count=1, daily_limit=4)
    [(topic_id, topic_key)] = topics(app)
    collect(app)  # day one: nothing rated yet, the short list is marked and sent to the model
    listed = shortlist(app, topic_id)
    leftovers, newcomers = listed[:2], listed[2:5]
    for _paper_id, key in leftovers:
        ratings.by_topic_and_title[(topic_key, key)] = 3
    work_until_idle(app)
    forget_ratings(app, topic_id, [paper_id for paper_id, _key in newcomers])
    for _paper_id, key in newcomers:
        ratings.by_topic_and_title[(topic_key, key)] = 4  # what the model will say about them today
    return app, ratings, [paper_id for paper_id, _ in leftovers], [paper_id for paper_id, _ in newcomers]


def test_awaiting_ratings_reads_todays_best_rated_newcomers_before_yesterdays_leftovers(tmp_path):
    app, _ratings, leftovers, newcomers = second_day(tmp_path)
    [(topic_id, _key)] = topics(app)
    lines = searching_collect(app, tmp_path, await_ratings=True)
    assert promoted(app) == []
    assert "4 slots kept open for the follow-up pass: 1 topic waits for the ratings of new papers" in triage_line(lines)
    assert topic_run(app, topic_id)["slots_awaiting_ratings"] == 4
    assert load_slots_awaiting_ratings_since(app.connection) is not None
    assert read_run_history(app.connection).slots_awaiting_ratings_since is not None  # the scheduler sees it
    work_until_idle(app)  # the rating step: the newcomers are rated 4
    collect(app)  # the follow-up pass, without searches: it never waits
    chosen = [row["paper_id"] for row in promoted(app)]
    assert set(newcomers) <= set(chosen) and len(chosen) == 4
    assert len(set(chosen) & set(leftovers)) == 1  # the 4s first, then the best 3 for the last slot
    assert load_slots_awaiting_ratings_since(app.connection) is None
    app.close()


def test_without_the_option_a_searching_collect_promotes_the_leftovers_at_once(tmp_path):
    app, _ratings, leftovers, newcomers = second_day(tmp_path)
    lines = searching_collect(app, tmp_path, await_ratings=False)
    assert {row["paper_id"] for row in promoted(app)} == set(leftovers)  # yesterday's ratings: the documented lag
    assert "kept open" not in triage_line(lines)
    work_until_idle(app)
    collect(app)
    chosen = [row["paper_id"] for row in promoted(app)]
    assert len(chosen) == 4 and len(set(chosen) & set(newcomers)) == 2  # one newcomer rated 4 waits a day
    app.close()


def two_topics_one_with_newcomers(tmp_path: Path) -> tuple[AppContext, str, str, list[str]]:
    """Topic A's short list is fully rated; three papers of topic B's short list that A does not list are new and
    unrated. Returns the app, A, B and B's newcomers."""
    ratings = ScriptedRatings()
    app = home_with_topics(tmp_path, ratings, topic_count=2, daily_limit=30)
    (topic_a, _), (topic_b, _) = topics(app)
    collect(app)
    work_until_idle(app)
    listed_by_a = {paper_id for paper_id, _key in shortlist(app, topic_a)}
    newcomers = [paper_id for paper_id, _key in shortlist(app, topic_b) if paper_id not in listed_by_a][:3]
    assert len(newcomers) == 3
    forget_ratings(app, topic_b, newcomers)
    return app, topic_a, topic_b, newcomers


def test_only_the_topic_with_unrated_newcomers_waits_and_the_fully_rated_one_is_promoted_at_once(tmp_path):
    app, topic_a, topic_b, _newcomers = two_topics_one_with_newcomers(tmp_path)
    lines = searching_collect(app, tmp_path, await_ratings=True)
    promotions = promoted(app)
    assert promotions and {row["topic_id"] for row in promotions} == {topic_a}
    assert len(promotions) == 15  # A's share; B's share and every spare slot wait for the follow-up pass
    assert topic_run(app, topic_a)["slots_awaiting_ratings"] == 0
    assert topic_run(app, topic_b)["slots_awaiting_ratings"] == 15
    assert "15 slots kept open for the follow-up pass: 1 topic waits" in triage_line(lines)
    app.close()


def test_a_topic_in_fallback_is_promoted_by_the_fallback_rule_even_when_awaiting_ratings(tmp_path):
    app, _topic_a, topic_b, _newcomers = two_topics_one_with_newcomers(tmp_path)
    with write_transaction(app.connection):  # B's newcomers have waited longer than max_wait_hours
        app.connection.execute(
            "UPDATE abstract_triage_shortlist SET first_shortlisted_at = '2000-01-01T00:00:00Z' WHERE topic_id = ?",
            (topic_b,),
        )
    lines = searching_collect(app, tmp_path, await_ratings=True)
    assert len(promoted(app)) == 30
    assert any(row["topic_id"] == topic_b for row in promoted(app))
    assert topic_run(app, topic_b)["slots_awaiting_ratings"] == 0 and topic_run(app, topic_b)["fell_back"]
    assert "waited too long" in triage_line(lines) and "kept open" not in triage_line(lines)
    app.close()


def test_an_operators_read_next_is_queued_in_a_collect_that_awaits_ratings(tmp_path):
    app, _topic_a, topic_b, newcomers = two_topics_one_with_newcomers(tmp_path)
    _append(app, "paper_read_next", {"paper_id": newcomers[0]}, "a" * 32)
    empty_replay = tmp_path / "no_new_records.json"
    empty_replay.write_text("[]")
    arguments = argparse.Namespace(fixture_paths=[empty_replay], skip_searches=False, await_ratings=True)
    assert run_collect_command(app, arguments) == 0
    assert topic_run(app, topic_b)["slots_awaiting_ratings"] > 0  # the topic waits ...
    reading = app.connection.execute(
        "SELECT status FROM jobs WHERE kind != 'abstract_triage' AND paper_id = ?",
        (newcomers[0],),
    ).fetchone()
    assert reading is not None  # ... and the operator's request does not


def test_a_collect_without_searches_never_waits_even_with_the_option(tmp_path):
    app, _topic_a, topic_b, _newcomers = two_topics_one_with_newcomers(tmp_path)
    lines: list[str] = []
    run_collection(
        app,
        fixture_paths=[],
        run_live_searches=False,
        run_mode="skip_searches",
        report_line=lines.append,
        await_ratings=True,
    )
    assert len(promoted(app)) == 30 and "kept open" not in triage_line(lines)
    assert topic_run(app, topic_b)["slots_awaiting_ratings"] == 0
    app.close()


def test_the_scheduler_sees_when_the_last_collect_used_up_the_days_slots(tmp_path):
    app = home_with_topics(tmp_path, ScriptedRatings(), topic_count=1, daily_limit=4)
    searching_collect(app, tmp_path, await_ratings=True)
    assert read_run_history(app.connection).reading_slots_used_up_at is None  # kept open for the ratings
    work_until_idle(app)
    collect(app)
    assert len(promoted(app)) == 4
    assert read_run_history(app.connection).reading_slots_used_up_at is not None
    app.close()


def test_a_share_that_other_topics_used_is_not_counted_as_empty(tmp_path):
    ratings = ScriptedRatings()
    app = home_with_topics(tmp_path, ratings, topic_count=2, daily_limit=30)
    (topic_a, key_a), (topic_b, _key_b) = topics(app)
    titles = [title_key(row["title"]) for row in app.connection.execute("SELECT title FROM papers")]
    ratings.by_topic_and_title = {(key_a, title): 0 for title in titles}  # nothing is worth reading for topic A
    collect(app)
    work_until_idle(app)
    collect(app)
    by_topic = app.connection.execute("SELECT topic_id, COUNT(*) FROM paper_promotions GROUP BY topic_id").fetchall()
    assert [tuple(row) for row in by_topic] == [(topic_b, 30)]  # its own 15 slots and the 15 of topic A
    assert topic_run(app, topic_a)["empty_slots"] == topic_run(app, topic_b)["empty_slots"] == 0
    assert read_run_history(app.connection).reading_slots_used_up_at is not None
    app.close()


def test_a_paper_promoted_in_the_follow_up_pass_is_read_in_full(tmp_path):
    """The follow-up pass promotes the day's papers, so it is the one that must fetch their text: if it asked no
    provider, each of them would be read from its abstract."""
    ratings = ScriptedRatings(default=0)
    app = home_with_topics(tmp_path, ratings, topic_count=1, daily_limit=10)
    [topic] = app.load_active_topics()
    ratings.by_topic_and_title[(topic.topic_key, title_key(topic.question))] = 4
    paper = CollectedPaperRecord(
        provider="arxiv",
        provider_paper_id="2612.00001v1",
        title=topic.question,
        authors=("A. Synthetic",),
        abstract=f"SYNTHETIC abstract. {topic.question}",
        first_published_date="2026-12-01",
        latest_revision_date=None,
        source_version="v1",
        discovery_route="arxiv-feed:cs.IR",
    )
    paper_id = record_collected_paper(app.connection, paper).paper_id
    collect(app)
    work_until_idle(app)
    assert promoted(app) == []

    providers = FakePaperProviders(arxiv_html_pages={"2612.00001v1": arxiv_html_paper()})
    arguments = argparse.Namespace(fixture_paths=None, skip_searches=True)
    assert run_collect_command(app, arguments, build_gateway=lambda: make_gateway(app, providers)) == 0
    assert [row["paper_id"] for row in promoted(app)] == [paper_id]
    assert [request.url.path for request in providers.sent_requests] == ["/html/2612.00001v1"]
    work_until_idle(app)
    [review] = app.connection.execute("SELECT coverage FROM reviews WHERE paper_id = ?", (paper_id,)).fetchall()
    assert review["coverage"] == "full_text"
    app.close()
