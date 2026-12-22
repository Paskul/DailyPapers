"""Abstract triage in promotion: what promotion reads before choosing, and what it marks after.

Before choosing (inside promotion's write transaction): the current ratings of every topic (rated under the topic's
present relevance hash and the role's present prompt version) and the topics in FALLBACK, whose short-listed papers
have waited for a rating longer than `max_wait_hours`. After choosing: each topic's new short list among the papers
still promotable (triage_shortlist.py), its run summary, and one `abstract_triage` job for each topic whose list holds
a paper without a current rating. The choice itself is rated_promotion_selection.py.

What leaves the short list: a paper rated below `minimum_rating` for the topic, and a paper the model gave up on. Their
places go to the next best papers, so every run asks about papers it has not asked about. A given-up paper leaves only
once the model has rated another paper of the topic since: a model that answers nothing must not use up the pool, best
papers first. Until it rates one again, the papers it gave up on hold their places, and `status` shows them.

Awaiting ratings (`collect --await-ratings`, what the scheduler passes to the collect that searches, because a
follow-up pass without searches comes after the rating step): a topic whose new short list holds a paper that this run
sends to the model spends none of its share now, and no spare slot is spent either, so that the follow-up pass fills
them from every rating, the newcomers' included, best first. Without it a run promotes from the ratings that exist,
which are the previous run's: its newcomers are read a pass later. A topic in fallback never waits (the fallback rule
already bounds how long a slow model may delay promotion), nor does a topic whose short list is fully rated.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from paperwatch.config import ScreeningSettings, TriageSettings
from paperwatch.core.abstract_triage import ShortlistInclusion
from paperwatch.core.clock import day_start_timestamp_at, format_utc_timestamp, parse_utc_timestamp
from paperwatch.core.plurals import count_noun
from paperwatch.pipeline.screening.abstract_triage import queue_abstract_triage_jobs
from paperwatch.pipeline.screening.candidate_ranking import CandidateRanking
from paperwatch.pipeline.screening.promotion_selection import PromotionCandidate, PromotionDecision, SlotsAvailable
from paperwatch.pipeline.screening.rated_promotion_selection import TriageSelectionRules
from paperwatch.pipeline.screening.triage_shortlist import TopicShortlist, TopicTriageProgress, mark_topic_shortlist
from paperwatch.storage.abstract_triage_store import (
    GivenUpPapers,
    TopicTriageRun,
    clear_shortlists_except,
    load_current_ratings,
    load_earliest_waiting_since,
    load_given_up_papers,
    load_paper_ids_offered_since,
    load_waiting_shortlist,
    replace_topic_shortlist,
    store_topic_triage_run,
)


@dataclass(frozen=True)
class TriageInputs:
    ratings: dict[str, dict[str, int]]  # {paper id: {topic id: current rating}}
    rules: TriageSelectionRules
    # {topic id: papers no longer offered to the model under the topic's present relevance (no rating will come)}
    given_up_by_topic_id: Mapping[str, GivenUpPapers]
    offered_today_by_topic_id: Mapping[str, frozenset[str]]
    today: date  # in the report timezone: the day of the exploration sample

    def progress_of_topic(self, topic_id: str) -> TopicTriageProgress:
        """What the model already answered for the topic, as its short list needs it."""
        rating_by_paper_id = {
            paper_id: by_topic[topic_id] for paper_id, by_topic in self.ratings.items() if topic_id in by_topic
        }
        given_up = self.given_up_by_topic_id.get(topic_id, GivenUpPapers())
        rated_too_low = frozenset(
            paper_id for paper_id, rating in rating_by_paper_id.items() if rating < self.rules.minimum_rating
        )
        return TopicTriageProgress(
            closed_paper_ids=rated_too_low | given_up.model_rated_others_since,
            settled_paper_ids=given_up.paper_ids.union(rating_by_paper_id),
            offered_today_paper_ids=self.offered_today_by_topic_id.get(topic_id, frozenset()),
        )


def load_triage_inputs(
    connection: sqlite3.Connection,
    relevance_by_topic_id: Mapping[str, str],
    triage_settings: TriageSettings,
    moment: datetime,
    report_timezone: ZoneInfo,
) -> TriageInputs:
    deadline = moment - timedelta(hours=triage_settings.max_wait_hours)
    fallback = frozenset(
        topic_id
        for topic_id, waiting_since in load_earliest_waiting_since(connection, relevance_by_topic_id).items()
        if parse_utc_timestamp(waiting_since) <= deadline
    )
    return TriageInputs(
        load_current_ratings(connection, relevance_by_topic_id),
        TriageSelectionRules(triage_settings.minimum_rating, fallback),
        load_given_up_papers(connection, relevance_by_topic_id),
        load_paper_ids_offered_since(
            connection, relevance_by_topic_id, day_start_timestamp_at(moment, report_timezone)
        ),
        moment.astimezone(report_timezone).date(),
    )


@dataclass
class TriageRunSummary:
    """What this run's triage marking did, for `collect`'s summary line."""

    shortlisted: int = 0
    rated: int = 0  # short-listed papers already rated (current)
    waiting: int = 0
    jobs_queued: int = 0
    empty_slots: int = 0
    fallback_topic_ids: list[str] = field(default_factory=list)
    awaiting_topic_count: int = 0  # topics whose slots were kept open for the follow-up pass
    slots_awaiting_ratings: int = 0  # ... and how many slots (their shares and the spare slots)
    topics_out_of_offers: int = 0  # topics that sent the model all the papers they may send it in a day

    def describe(self) -> str:
        line = (
            f"Abstract triage: {count_noun(self.shortlisted, 'paper')} on the short lists, {self.rated} rated, {self.waiting} "
            f"waiting for a rating ({count_noun(self.jobs_queued, 'triage job')} queued); {count_noun(self.empty_slots, 'slot')} left empty"
        )
        if self.fallback_topic_ids:
            line += (
                f"; {count_noun(len(self.fallback_topic_ids), 'topic')} waited too long for ratings and were promoted by fused "
                "score"
            )
        if self.awaiting_topic_count:
            line += (
                f"; {count_noun(self.slots_awaiting_ratings, 'slot')} kept open for the follow-up pass: "
                f"{count_noun(self.awaiting_topic_count, 'topic')} {'waits' if self.awaiting_topic_count == 1 else 'wait'} "
                "for the ratings of new papers"
            )
        if self.topics_out_of_offers:
            line += (
                f"; {count_noun(self.topics_out_of_offers, 'topic')} sent the model as many papers as a day allows; "
                "the next ones go tomorrow"
            )
        return line


RatedSelector = Callable[[SlotsAvailable], list[PromotionDecision]]
"""The rated selection (rated_promotion_selection.py) over the given slots."""


@dataclass(frozen=True)
class RatedChoice:
    decisions: list[PromotionDecision]
    awaiting_topic_ids: frozenset[str] = frozenset()
    slots_awaiting_ratings: int = 0  # slots kept open for the follow-up pass


def choose_rated_promotions(
    select: RatedSelector,
    *,
    ranking: CandidateRanking,
    candidates: Sequence[PromotionCandidate],
    slots: SlotsAvailable,
    inputs: TriageInputs,
    screening_settings: ScreeningSettings,
    triage_settings: TriageSettings,
    is_near_duplicate: Callable[[str], bool],
    await_ratings: bool,
) -> RatedChoice:
    """Today's rated promotions. Without `await_ratings`: one selection from the ratings that exist. With it: the
    topics whose short list, as this run would mark it if it promoted nothing, holds a paper waiting for a rating
    (topics in fallback excepted) are left out of the selection, which may then fill only the other topics' shares.

    The list before promotion is the one that tells: the list a topic marks after promoting refills with papers from
    below it that were never offered, and those are not what this run's slots should wait for. A paper another topic
    takes in this run may still make a topic wait for its rating; the follow-up pass then fills it."""
    if not await_ratings:
        return RatedChoice(select(slots))
    shortlists = plan_topic_shortlists(
        ranking=ranking,
        candidates=candidates,
        decisions=(),
        slots=slots,
        inputs=inputs,
        screening_settings=screening_settings,
        triage_settings=triage_settings,
        is_near_duplicate=is_near_duplicate,
    )
    awaiting = topics_awaiting_ratings(shortlists, inputs)
    if not awaiting:
        return RatedChoice(select(slots))
    selection_slots = withhold_slots_of_topics(slots, awaiting)
    return RatedChoice(
        select(selection_slots),
        awaiting,
        slots.remaining_slots - selection_slots.remaining_slots,
    )


def topics_awaiting_ratings(shortlists: Mapping[str, TopicShortlist], inputs: TriageInputs) -> frozenset[str]:
    """The topics, not in fallback, whose short list holds a paper without a current rating that is still offered."""
    return frozenset(
        topic_id
        for topic_id, shortlist in shortlists.items()
        if topic_id not in inputs.rules.fallback_topic_ids
        and any(
            topic_id not in inputs.ratings.get(entry.paper_id, {})
            and entry.paper_id not in inputs.given_up_by_topic_id.get(topic_id, GivenUpPapers()).paper_ids
            for entry in shortlist.entries
        )
    )


def withhold_slots_of_topics(slots: SlotsAvailable, topic_ids: frozenset[str]) -> SlotsAvailable:
    """The slots with the shares of `topic_ids` taken out, and no spare slot: only the other topics' shares remain."""
    shares = {
        topic_id: share for topic_id, share in slots.remaining_share_by_topic_id.items() if topic_id not in topic_ids
    }
    return replace(
        slots,
        remaining_share_by_topic_id=shares,
        remaining_slots=min(slots.remaining_slots, sum(shares.values())),
        remaining_new_release_by_topic_id={
            topic_id: reserved
            for topic_id, reserved in slots.remaining_new_release_by_topic_id.items()
            if topic_id not in topic_ids
        },
    )


def plan_topic_shortlists(
    *,
    ranking: CandidateRanking,
    candidates: Sequence[PromotionCandidate],
    decisions: Sequence[PromotionDecision],
    slots: SlotsAvailable,
    inputs: TriageInputs,
    screening_settings: ScreeningSettings,
    triage_settings: TriageSettings,
    is_near_duplicate: Callable[[str], bool],
) -> dict[str, TopicShortlist]:
    """{topic id: its short list} among the papers still promotable after `decisions`. Stores nothing. A rated paper
    that `is_near_duplicate` of a paper already taken is skipped by every selection, so it gets no place. Only papers
    that would get one are compared: the caller holds the write lock."""
    promoted = {decision.paper_id for decision in decisions}
    by_id = {candidate.paper_id: candidate for candidate in candidates}
    shortlists: dict[str, TopicShortlist] = {}
    for topic_id, topic_ranking in ranking.topics.items():

        def promotable(paper_id: str, topic: str = topic_id) -> bool:
            candidate = by_id.get(paper_id)
            return (
                candidate is not None
                and paper_id not in promoted
                and candidate.score_by_topic_id.get(topic, -1.0) >= screening_settings.minimum_screening_score
                and (
                    screening_settings.minimum_unnormalized_score <= 0
                    or candidate.unnormalized_score_by_topic_id.get(topic, 0.0)
                    >= screening_settings.minimum_unnormalized_score
                )
            )

        fused = topic_ranking.fused_scores()
        ranked_paper_ids = [
            paper_id
            for paper_id in sorted(fused, key=lambda paper_id: (-fused[paper_id], paper_id))
            if promotable(paper_id)
        ]
        progress = inputs.progress_of_topic(topic_id)
        while True:
            shortlist = mark_topic_shortlist(
                topic_id,
                ranked_paper_ids,
                frozenset(paper_id for paper_id in ranked_paper_ids if by_id[paper_id].is_new_release),
                slots.daily_share_by_topic_id.get(topic_id, 0),
                triage_settings,
                inputs.today,
                progress,
            )
            near_duplicates = {
                entry.paper_id
                for entry in shortlist.entries
                if topic_id in inputs.ratings.get(entry.paper_id, {}) and is_near_duplicate(entry.paper_id)
            }
            if not near_duplicates:
                break
            progress = replace(progress, closed_paper_ids=progress.closed_paper_ids | near_duplicates)
        shortlists[topic_id] = shortlist
    return shortlists


def mark_shortlists_and_queue_triage(
    connection: sqlite3.Connection,
    *,
    ranking: CandidateRanking,
    candidates: Sequence[PromotionCandidate],
    choice: RatedChoice,
    slots: SlotsAvailable,
    inputs: TriageInputs,
    relevance_by_topic_id: Mapping[str, str],
    screening_settings: ScreeningSettings,
    triage_settings: TriageSettings,
    is_near_duplicate: Callable[[str], bool],
    max_attempts_per_job: int,
    moment: datetime,
) -> TriageRunSummary:
    """Mark every ranked topic's short list among the papers still promotable, store its run summary, and queue a
    triage job where a listed paper waits for a rating. Call inside promotion's write transaction. `choice`: what this
    run promoted, and the slots it kept open for the follow-up pass (recorded per topic, so the scheduler knows one is
    owed)."""
    summary = TriageRunSummary(fallback_topic_ids=sorted(inputs.rules.fallback_topic_ids))
    decisions, held_slots = choice.decisions, choice.slots_awaiting_ratings
    marked_at = format_utc_timestamp(moment)
    promoted_count_by_topic: dict[str, int] = {}
    for decision in decisions:
        promoted_count_by_topic[decision.selecting_topic_id] = (
            promoted_count_by_topic.get(decision.selecting_topic_id, 0) + 1
        )
    shortlists = plan_topic_shortlists(
        ranking=ranking,
        candidates=candidates,
        decisions=decisions,
        slots=slots,
        inputs=inputs,
        screening_settings=screening_settings,
        triage_settings=triage_settings,
        is_near_duplicate=is_near_duplicate,
    )
    topics_to_queue: list[tuple[str, str]] = []
    summary.empty_slots = unused_slots = max(0, slots.remaining_slots - len(decisions) - held_slots)
    for topic_id, topic_ranking in ranking.topics.items():
        relevance = relevance_by_topic_id[topic_id]
        shortlist = shortlists[topic_id]
        replace_topic_shortlist(connection, topic_id, relevance, shortlist.entries, marked_at)
        waiting = len(load_waiting_shortlist(connection, topic_id, relevance))
        current = sum(topic_id in inputs.ratings.get(entry.paper_id, {}) for entry in shortlist.entries)
        open_share = max(
            0, slots.remaining_share_by_topic_id.get(topic_id, 0) - promoted_count_by_topic.get(topic_id, 0)
        )
        topic_awaits = topic_id in choice.awaiting_topic_ids
        # What other topics took of this one's share is used, not empty.
        empty_slots = 0 if topic_awaits else min(open_share, unused_slots)
        unused_slots -= empty_slots
        store_topic_triage_run(
            connection,
            TopicTriageRun(
                topic_id=topic_id,
                marked_at=marked_at,
                pool_size=topic_ranking.pool_size,
                shortlist_size=shortlist.count(ShortlistInclusion.TOP),
                new_release_count=shortlist.count(ShortlistInclusion.NEW_RELEASE),
                exploration_count=shortlist.count(ShortlistInclusion.EXPLORATION),
                empty_slots=empty_slots,
                fell_back=topic_id in inputs.rules.fallback_topic_ids,
                # At least one: the scheduler reads "a follow-up is owed" from it, also when only spare slots wait.
                slots_awaiting_ratings=max(1, open_share) if topic_awaits and held_slots else 0,
            ),
        )
        summary.shortlisted += len(shortlist.entries)
        summary.rated += current
        summary.waiting += waiting
        summary.topics_out_of_offers += shortlist.left_for_tomorrow > 0
        if waiting:
            topics_to_queue.append((topic_id, relevance))
    clear_shortlists_except(connection, ranking.topics)
    summary.awaiting_topic_count = len(choice.awaiting_topic_ids) if held_slots else 0
    summary.slots_awaiting_ratings = held_slots
    summary.jobs_queued = queue_abstract_triage_jobs(
        connection, topics_to_queue, max_attempts_per_job=max_attempts_per_job, moment=moment
    )
    return summary
