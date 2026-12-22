"""The short list of abstract triage keeps moving: a paper the model rated below the minimum, or gave up on, leaves
its topic's list and the next best papers are asked about, at most two short lists of papers per topic and day."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from test_abstract_triage import collect, promoted, work_until_idle
from test_triage_awaits_ratings import (
    ScriptedRatings,
    home_with_topics,
    searching_collect,
    shortlist,
    title_key,
    topic_run,
    topics,
    triage_line,
)

from paperwatch.app.context import AppContext
from paperwatch.config import TriageSettings
from paperwatch.core.abstract_triage import MAXIMUM_UNANSWERED_OFFERS, ShortlistInclusion
from paperwatch.core.clock import utc_now
from paperwatch.core.publication_dates import ReleaseClass, classify_release
from paperwatch.models.types import StructuredRequest
from paperwatch.pipeline.screening.triage_shortlist import (
    SHORT_LISTS_OFFERED_PER_DAY,
    TopicShortlist,
    TopicTriageProgress,
    mark_topic_shortlist,
)
from paperwatch.storage.abstract_triage_store import load_triage_state_by_topic
from paperwatch.storage.database import write_transaction

RANKED = [f"p{rank:03d}" for rank in range(1, 201)]
DAY = date(2026, 12, 1)
NEXT_DAY = date(2026, 12, 2)
SIZE = 30  # 3 x 10 daily slots


def mark(progress: TopicTriageProgress, new_releases: frozenset[str] = frozenset(), day: date = DAY) -> TopicShortlist:
    return mark_topic_shortlist("t", RANKED, new_releases, 10, TriageSettings(), day, progress)


def listed(short_list: TopicShortlist, inclusion: ShortlistInclusion) -> list[str]:
    return [entry.paper_id for entry in short_list.entries if entry.inclusion == inclusion]


# The list as a pure function


def test_a_closed_paper_gets_no_place_and_the_next_best_papers_move_up_at_their_own_rank():
    closed = frozenset({"p001", "p007", "p050"})
    short_list = mark(TopicTriageProgress(closed, closed), new_releases=frozenset({"p050", "p051"}))
    assert not closed & {entry.paper_id for entry in short_list.entries}
    assert listed(short_list, ShortlistInclusion.TOP) == [p for p in RANKED[:32] if p not in closed]
    assert short_list.entries[0].fused_rank == 2 and short_list.entries[SIZE - 1].fused_rank == 32
    assert listed(short_list, ShortlistInclusion.NEW_RELEASE) == ["p051"]


def test_a_sampled_paper_that_is_rated_low_is_not_replaced_by_another_one_the_same_day():
    sample = listed(mark(TopicTriageProgress()), ShortlistInclusion.EXPLORATION)
    assert len(sample) == 5
    rated_low = frozenset(sample[:4])
    later = mark(TopicTriageProgress(rated_low, rated_low, rated_low))
    assert listed(later, ShortlistInclusion.EXPLORATION) == sample[4:]
    tomorrow = mark(TopicTriageProgress(rated_low, rated_low), day=NEXT_DAY)
    assert set(listed(tomorrow, ShortlistInclusion.EXPLORATION)) - set(sample)


def test_a_topic_sends_the_model_at_most_two_short_lists_of_papers_a_day_and_its_new_releases():
    allowed = SHORT_LISTS_OFFERED_PER_DAY * SIZE
    offered = frozenset(RANKED[: allowed - 10])  # today: all of them rated low, but three
    well_rated = frozenset({"p003", "p020", "p040"})
    answered = TopicTriageProgress(offered - well_rated, offered, offered)
    short_list = mark(answered, new_releases=frozenset({"p075"}))
    top = listed(short_list, ShortlistInclusion.TOP)
    assert set(top) >= well_rated and "p075" in top
    unrated = [paper_id for paper_id in top if paper_id not in well_rated]
    assert unrated == RANKED[50:60] + ["p075"]  # the best ten of the rest, and a new release beyond the day's number
    assert listed(short_list, ShortlistInclusion.EXPLORATION) == [] and short_list.left_for_tomorrow > 0

    all_used = frozenset(RANKED[:allowed])
    nothing_left = mark(TopicTriageProgress(all_used - well_rated, all_used, all_used))
    assert {entry.paper_id for entry in nothing_left.entries} == well_rated
    tomorrow = mark(TopicTriageProgress(all_used - well_rated, all_used), day=NEXT_DAY)
    assert listed(tomorrow, ShortlistInclusion.TOP) == [*sorted(well_rated), *RANKED[60:87]]
    assert tomorrow.left_for_tomorrow == 0


def test_a_paper_offered_today_without_an_answer_keeps_its_place_when_the_days_offers_are_used_up():
    offered = frozenset(RANKED[: SHORT_LISTS_OFFERED_PER_DAY * SIZE])
    settled = offered - {"p005"}
    short_list = mark(TopicTriageProgress(settled, settled, offered))
    assert [entry.paper_id for entry in short_list.entries] == ["p005"]


# With the collector and the worker


def test_papers_rated_low_make_room_for_papers_the_model_was_never_asked_about(tmp_path: Path):
    ratings = ScriptedRatings(default=1)
    app = home_with_topics(tmp_path, ratings, topic_count=1, daily_limit=4)
    [(topic_id, topic_key)] = topics(app)
    collect(app)
    first = {paper_id for paper_id, _key in shortlist(app, topic_id)}
    work_until_idle(app)  # the whole list is rated 1
    collect(app)
    assert promoted(app) == []
    refill = shortlist(app, topic_id)
    assert refill and not first & {paper_id for paper_id, _key in refill}
    for _paper_id, key in refill:
        ratings.by_topic_and_title[(topic_key, key)] = 3
    work_until_idle(app)
    collect(app)
    assert len(promoted(app)) == 4
    assert {row["paper_id"] for row in promoted(app)} <= {paper_id for paper_id, _key in refill}
    state = load_triage_state_by_topic(app.connection)[topic_id]  # what `status` and the dashboard show
    assert state.rated_count_by_rating[0] == state.rated_count_by_rating[1] == 0
    assert state.listed_count == state.waiting_count + sum(state.rated_count_by_rating.values())
    app.close()


def test_the_older_papers_of_a_pool_are_still_read_after_the_first_days(tmp_path: Path):
    """Every third paper is worth reading. While the papers rated low held their places, the list was full of them
    after a few days and only a new exploration sample was ever rated."""
    ratings = ScriptedRatings(default=1)
    app = home_with_topics(tmp_path, ratings, topic_count=1, daily_limit=2)
    [(_topic_id, topic_key)] = topics(app)
    rows = app.connection.execute("SELECT paper_id, title FROM papers ORDER BY title").fetchall()
    for row in rows[::3]:
        ratings.by_topic_and_title[(topic_key, title_key(row["title"]))] = 4
    promoted_per_day: list[int] = []
    for _day in range(6):
        collect(app)
        work_until_idle(app)
        collect(app)
        work_until_idle(app)
        promoted_per_day.append(len(promoted(app)) - sum(promoted_per_day))
        with write_transaction(app.connection):  # the next day: everything so far happened a day earlier
            for table, column in (("paper_promotions", "promoted_at"), ("abstract_triage_ratings", "last_offered_at")):
                app.connection.execute(
                    f"UPDATE {table} SET {column} = strftime('%Y-%m-%dT%H:%M:%SZ', {column}, '-1 day')"  # noqa: S608
                )
    assert promoted_per_day == [2] * 6
    app.close()


def test_a_collect_says_when_a_topic_has_sent_the_model_all_a_day_allows(tmp_path: Path):
    app = home_with_topics(tmp_path, ScriptedRatings(default=0), topic_count=1, daily_limit=2)
    [(topic_id, _key)] = topics(app)
    lines: list[str] = []
    for _pass in range(4):
        lines = collect(app)
        work_until_idle(app)
    offered_older_papers = [
        row
        for row in app.connection.execute("SELECT papers.* FROM abstract_triage_ratings JOIN papers USING (paper_id)")
        if classify_release(row["first_published_date"], utc_now()) != ReleaseClass.NEW_RELEASE
    ]
    assert len(offered_older_papers) == SHORT_LISTS_OFFERED_PER_DAY * 3 * 2  # 3 x the topic's 2 daily slots
    assert "1 topic sent the model as many papers as a day allows" in triage_line(lines)
    assert load_triage_state_by_topic(app.connection)[topic_id].waiting_count == 0
    app.close()


# Papers without a usable answer


class AnswersExceptFor:
    """Rates every paper 1, but any call that holds one of the `poisoned` titles gets no usable answer; with
    `broken`, no call does."""

    def __init__(self) -> None:
        self.poisoned: set[str] = set()
        self.broken = False

    def __call__(self, request: StructuredRequest) -> str:
        assert request.role_input is not None
        candidates = request.role_input["candidates"]
        if self.broken or any(title_key(candidate["title"]) in self.poisoned for candidate in candidates):
            return '{"ratings": [{"candidate_id": "c999", "rating": 4}]}'
        return json.dumps(
            {"ratings": [{"candidate_id": item["candidate_id"], "rating": 1, "reason": "r"} for item in candidates]}
        )


def given_up_paper_ids(app: AppContext) -> set[str]:
    return {
        row[0]
        for row in app.connection.execute(
            "SELECT paper_id FROM abstract_triage_ratings WHERE rating IS NULL AND unanswered_offers >= ?",
            (MAXIMUM_UNANSWERED_OFFERS,),
        )
    }


def test_a_paper_the_model_gave_up_on_leaves_the_list_and_its_topic_does_not_wait_for_it(tmp_path: Path):
    model = AnswersExceptFor()
    app = home_with_topics(tmp_path, model, topic_count=1, daily_limit=4)  # type: ignore[arg-type]
    [(topic_id, _key)] = topics(app)
    collect(app)
    poisoned_id, poisoned_title = shortlist(app, topic_id)[0]
    model.poisoned.add(poisoned_title)
    for _offer in range(MAXIMUM_UNANSWERED_OFFERS):
        work_until_idle(app)
        collect(app)
    assert given_up_paper_ids(app) == {poisoned_id}
    work_until_idle(app)
    # Offered after the latest rating, it keeps its place (the model may be what fails), and nothing waits for it. Once
    # the model has rated another paper since, it leaves.
    for last_offered_at, keeps_its_place in (("2099-01-01T00:00:00Z", True), ("2026-01-01T00:00:00Z", False)):
        with write_transaction(app.connection):
            app.connection.execute(
                "UPDATE abstract_triage_ratings SET last_offered_at = ? WHERE paper_id = ?",
                (last_offered_at, poisoned_id),
            )
        searching_collect(app, tmp_path, await_ratings=True)
        assert (poisoned_id in {paper_id for paper_id, _key in shortlist(app, topic_id)}) is keeps_its_place
        assert topic_run(app, topic_id)["slots_awaiting_ratings"] == 0
    app.close()


def test_a_model_that_answers_nothing_does_not_use_up_the_pool_and_the_list_moves_on_once_it_works(tmp_path: Path):
    model = AnswersExceptFor()
    model.broken = True
    app = home_with_topics(tmp_path, model, topic_count=1, daily_limit=4)  # type: ignore[arg-type]
    [(topic_id, _key)] = topics(app)
    collect(app)
    first = {paper_id for paper_id, _key in shortlist(app, topic_id)}
    for _pass in range(MAXIMUM_UNANSWERED_OFFERS + 2):
        work_until_idle(app)
        collect(app)
    assert {paper_id for paper_id, _key in shortlist(app, topic_id)} == first <= given_up_paper_ids(app)
    state = load_triage_state_by_topic(app.connection)[topic_id]
    assert state.given_up_count == state.listed_count > 0  # `status` keeps showing what went wrong
    assert topic_run(app, topic_id)["slots_awaiting_ratings"] == 0

    model.broken = False
    with write_transaction(app.connection):  # one other paper is offered again and rated: the model works
        app.connection.execute(
            """UPDATE abstract_triage_ratings SET unanswered_offers = 0
               WHERE paper_id = (SELECT MIN(paper_id) FROM abstract_triage_shortlist)"""
        )
        app.connection.execute(
            "UPDATE abstract_triage_ratings SET last_offered_at = '2026-01-01T00:00:00Z' WHERE unanswered_offers > 0"
        )
    collect(app)
    work_until_idle(app)
    collect(app)
    refill = {paper_id for paper_id, _key in shortlist(app, topic_id)}
    assert refill and not refill & first
    app.close()
