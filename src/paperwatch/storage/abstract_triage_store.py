"""Abstract triage in SQLite: each topic's short list, the model's ratings, and the last run's summary per topic.

A rating belongs to (paper, topic) and is CURRENT only while it was made under the topic's present relevance hash and
the role's present prompt version (paperwatch.core.abstract_triage.ABSTRACT_TRIAGE_PROMPT_VERSION); a stale rating
counts as no rating, and the paper may be offered again. A row may also record offers that got no usable rating
(`unanswered_offers`): after MAXIMUM_UNANSWERED_OFFERS the paper is no longer offered under that definition.

The short list of a topic is replaced by every promotion run (`replace_topic_shortlist`); a paper that stays on it
keeps the time it was first short-listed, which is how long it has waited for a rating. Ratings and reasons are model
output about untrusted text: they are stored bounded (the schema checks the reason's length) and never sent anywhere.

`load_triage_state_by_topic` is the one read the dashboard and `status` use: plain values per topic, as of the last
promotion run.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from paperwatch.core.abstract_triage import (
    ABSTRACT_TRIAGE_JOB_KIND,
    ABSTRACT_TRIAGE_PROMPT_VERSION,
    MAXIMUM_TRIAGE_RATING,
    MAXIMUM_TRIAGE_REASON_CHARACTERS,
    MAXIMUM_UNANSWERED_OFFERS,
    MINIMUM_TRIAGE_RATING,
    ShortlistInclusion,
)


@dataclass(frozen=True)
class ShortlistEntry:
    paper_id: str
    inclusion: ShortlistInclusion
    fused_rank: int  # 1 = the best fused score of the topic's pool


@dataclass(frozen=True)
class WaitingTriageCandidate:
    """A short-listed paper without a current rating that may still be offered."""

    paper_id: str
    inclusion: ShortlistInclusion
    fused_rank: int
    unanswered_offers: int  # under the current definition and prompt
    first_shortlisted_at: str


@dataclass(frozen=True)
class TriageRatingRecord:
    paper_id: str
    rating: int
    reason: str


@dataclass(frozen=True)
class StoredTriageRating:
    paper_id: str
    topic_id: str
    rating: int
    reason: str
    model_name: str | None
    model_identity: str | None
    rated_at: str
    prompt_version: str


@dataclass(frozen=True)
class TopicTriageRun:
    """What one promotion run did for one topic's triage."""

    topic_id: str
    marked_at: str
    pool_size: int
    shortlist_size: int
    new_release_count: int
    exploration_count: int
    empty_slots: int
    fell_back: bool
    # Slots of the topic's share this run left for the follow-up pass: its new short list waits for ratings.
    slots_awaiting_ratings: int = 0


@dataclass(frozen=True)
class TopicTriageState:
    """A topic's triage as of the last promotion run, in plain values (for `status` and the dashboard)."""

    topic_id: str
    topic_key: str
    marked_at: str
    pool_size: int
    shortlist_size: int  # the "top" part of the list
    new_release_count: int
    exploration_count: int
    listed_count: int  # every short-listed paper (top, new releases, exploration)
    rated_count_by_rating: dict[int, int] = field(default_factory=dict)  # current ratings of listed papers, 0..4
    waiting_count: int = 0  # listed, no current rating, still offered
    waiting_since: str | None = None  # the earliest first_shortlisted_at among the waiting
    given_up_count: int = 0  # listed, offered MAXIMUM_UNANSWERED_OFFERS times without a rating
    empty_slots: int = 0
    slots_awaiting_ratings: int = 0  # reading slots the last collect kept open for the follow-up pass
    fell_back: bool = False
    last_fallback_at: str | None = None
    triage_job_open: bool = False  # a triage job of the topic is queued, running or waiting for a batch


def replace_topic_shortlist(
    connection: sqlite3.Connection,
    topic_id: str,
    relevance_sha256: str,
    entries: Sequence[ShortlistEntry],
    marked_at: str,
) -> None:
    """Make `entries` the topic's short list. A paper already listed under the same relevance hash keeps its
    `first_shortlisted_at`. Call inside a write transaction."""
    earlier_first_listing = {
        row["paper_id"]: row["first_shortlisted_at"]
        for row in connection.execute(
            """SELECT paper_id, first_shortlisted_at FROM abstract_triage_shortlist
               WHERE topic_id = ? AND topic_relevance_sha256 = ?""",
            (topic_id, relevance_sha256),
        )
    }
    connection.execute("DELETE FROM abstract_triage_shortlist WHERE topic_id = ?", (topic_id,))
    connection.executemany(
        """INSERT INTO abstract_triage_shortlist (topic_id, paper_id, inclusion, fused_rank, topic_relevance_sha256,
               first_shortlisted_at, marked_at) VALUES (?, ?, ?, ?, ?, ?, ?)""",
        [
            (
                topic_id,
                entry.paper_id,
                entry.inclusion.value,
                entry.fused_rank,
                relevance_sha256,
                earlier_first_listing.get(entry.paper_id, marked_at),
                marked_at,
            )
            for entry in entries
        ],
    )


def clear_shortlists_except(connection: sqlite3.Connection, kept_topic_ids: Iterable[str]) -> None:
    """Drop the short lists (and run summaries) of topics no longer ranked: paused, archived or without input."""
    kept = sorted(set(kept_topic_ids))
    placeholders = ", ".join("?" * len(kept))
    for table_name in ("abstract_triage_shortlist", "abstract_triage_topic_runs"):
        connection.execute(
            f"DELETE FROM {table_name} WHERE topic_id NOT IN ({placeholders})",  # noqa: S608  # fixed table names
            tuple(kept),
        )


_CURRENT_RATING_SQL = """rating.rating IS NOT NULL AND rating.topic_relevance_sha256 = shortlist.topic_relevance_sha256
                         AND rating.prompt_version = :prompt_version"""
_CURRENT_OFFERS_SQL = """CASE WHEN rating.topic_relevance_sha256 = shortlist.topic_relevance_sha256
                              AND rating.prompt_version = :prompt_version
                         THEN rating.unanswered_offers ELSE 0 END"""


def load_waiting_shortlist(
    connection: sqlite3.Connection, topic_id: str, relevance_sha256: str
) -> list[WaitingTriageCandidate]:
    """The topic's short-listed papers that have no current rating and may still be offered, best fused rank first.
    Only a list marked under `relevance_sha256` counts (a list from an earlier definition waits for the next run)."""
    return [
        WaitingTriageCandidate(
            paper_id=row["paper_id"],
            inclusion=ShortlistInclusion(row["inclusion"]),
            fused_rank=row["fused_rank"],
            unanswered_offers=row["offers"],
            first_shortlisted_at=row["first_shortlisted_at"],
        )
        for row in connection.execute(
            f"""SELECT shortlist.paper_id, shortlist.inclusion, shortlist.fused_rank, shortlist.first_shortlisted_at,
                       {_CURRENT_OFFERS_SQL} AS offers
                FROM abstract_triage_shortlist AS shortlist
                LEFT JOIN abstract_triage_ratings AS rating
                       ON rating.paper_id = shortlist.paper_id AND rating.topic_id = shortlist.topic_id
                WHERE shortlist.topic_id = :topic_id AND shortlist.topic_relevance_sha256 = :relevance_sha256
                  AND NOT COALESCE({_CURRENT_RATING_SQL}, 0)
                  AND {_CURRENT_OFFERS_SQL} < :maximum_offers
                ORDER BY shortlist.fused_rank, shortlist.paper_id""",  # noqa: S608  # module constants only
            {
                "topic_id": topic_id,
                "relevance_sha256": relevance_sha256,
                "prompt_version": ABSTRACT_TRIAGE_PROMPT_VERSION,
                "maximum_offers": MAXIMUM_UNANSWERED_OFFERS,
            },
        )
    ]


def load_earliest_waiting_since(
    connection: sqlite3.Connection, relevance_by_topic_id: Mapping[str, str]
) -> dict[str, str]:
    """{topic id: the earliest first_shortlisted_at of its papers that still wait for a rating}; topics without a
    waiting paper are absent."""
    earliest: dict[str, str] = {}
    for topic_id, relevance_sha256 in relevance_by_topic_id.items():
        waiting = load_waiting_shortlist(connection, topic_id, relevance_sha256)
        if waiting:
            earliest[topic_id] = min(candidate.first_shortlisted_at for candidate in waiting)
    return earliest


def record_triage_answers(
    connection: sqlite3.Connection,
    *,
    topic_id: str,
    relevance_sha256: str,
    ratings: Sequence[TriageRatingRecord],
    unanswered_paper_ids: Sequence[str],
    model_name: str | None,
    model_identity: str | None,
    job_id: str | None,
    moment: str,
) -> None:
    """Store the ratings of one model call, and count one more unanswered offer for each paper it left unrated. A
    paper that already has a current rating keeps it when it is reported unanswered. Call inside a write
    transaction. The values were checked by the role's host checks; the schema checks them again."""
    for record in ratings:
        if not MINIMUM_TRIAGE_RATING <= record.rating <= MAXIMUM_TRIAGE_RATING:
            raise ValueError(
                f"triage rating {record.rating} is outside {MINIMUM_TRIAGE_RATING}-{MAXIMUM_TRIAGE_RATING}"
            )
    connection.executemany(
        """INSERT INTO abstract_triage_ratings (paper_id, topic_id, topic_relevance_sha256, prompt_version, rating,
               reason, model_name, model_identity, job_id, rated_at, unanswered_offers, last_offered_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
           ON CONFLICT (paper_id, topic_id) DO UPDATE SET
               topic_relevance_sha256 = excluded.topic_relevance_sha256, prompt_version = excluded.prompt_version,
               rating = excluded.rating, reason = excluded.reason, model_name = excluded.model_name,
               model_identity = excluded.model_identity, job_id = excluded.job_id, rated_at = excluded.rated_at,
               unanswered_offers = 0, last_offered_at = excluded.last_offered_at""",
        [
            (
                record.paper_id,
                topic_id,
                relevance_sha256,
                ABSTRACT_TRIAGE_PROMPT_VERSION,
                record.rating,
                record.reason[:MAXIMUM_TRIAGE_REASON_CHARACTERS],
                model_name,
                model_identity,
                job_id,
                moment,
                moment,
            )
            for record in ratings
        ],
    )
    connection.executemany(
        """INSERT INTO abstract_triage_ratings (paper_id, topic_id, topic_relevance_sha256, prompt_version,
               unanswered_offers, last_offered_at) VALUES (?, ?, ?, ?, 1, ?)
           ON CONFLICT (paper_id, topic_id) DO UPDATE SET
               unanswered_offers = CASE WHEN topic_relevance_sha256 = excluded.topic_relevance_sha256
                                         AND prompt_version = excluded.prompt_version
                                        THEN unanswered_offers + 1 ELSE 1 END,
               rating = NULL, reason = NULL, model_name = NULL, model_identity = NULL, job_id = NULL, rated_at = NULL,
               topic_relevance_sha256 = excluded.topic_relevance_sha256, prompt_version = excluded.prompt_version,
               last_offered_at = excluded.last_offered_at
           WHERE NOT (rating IS NOT NULL AND topic_relevance_sha256 = excluded.topic_relevance_sha256
                      AND prompt_version = excluded.prompt_version)""",
        [
            (paper_id, topic_id, relevance_sha256, ABSTRACT_TRIAGE_PROMPT_VERSION, moment)
            for paper_id in unanswered_paper_ids
        ],
    )


def load_current_ratings(
    connection: sqlite3.Connection, relevance_by_topic_id: Mapping[str, str]
) -> dict[str, dict[str, int]]:
    """{paper id: {topic id: rating}} of every current rating of the given topics (at their present relevance)."""
    ratings: dict[str, dict[str, int]] = {}
    for topic_id, relevance_sha256 in sorted(relevance_by_topic_id.items()):
        for row in connection.execute(
            """SELECT paper_id, rating FROM abstract_triage_ratings
               WHERE topic_id = ? AND topic_relevance_sha256 = ? AND prompt_version = ? AND rating IS NOT NULL""",
            (topic_id, relevance_sha256, ABSTRACT_TRIAGE_PROMPT_VERSION),
        ):
            ratings.setdefault(row["paper_id"], {})[topic_id] = row["rating"]
    return ratings


@dataclass(frozen=True)
class GivenUpPapers:
    """A topic's papers offered MAXIMUM_UNANSWERED_OFFERS times without a current rating: they are offered no more
    under the topic's present relevance, so a short list holding them waits for nothing."""

    paper_ids: frozenset[str] = frozenset()
    # Of them, those last offered no later than the topic's latest rating: the model works, these papers do not. The
    # rest may be the model's failure (it has rated nothing since).
    model_rated_others_since: frozenset[str] = frozenset()


def load_given_up_papers(
    connection: sqlite3.Connection, relevance_by_topic_id: Mapping[str, str]
) -> dict[str, GivenUpPapers]:
    """{topic id: its given-up papers} for every given topic (at its present relevance) that has one."""
    given_up: dict[str, GivenUpPapers] = {}
    for topic_id, relevance_sha256 in sorted(relevance_by_topic_id.items()):
        definition = (topic_id, relevance_sha256, ABSTRACT_TRIAGE_PROMPT_VERSION)
        rows = connection.execute(
            """SELECT paper_id, last_offered_at FROM abstract_triage_ratings
               WHERE topic_id = ? AND topic_relevance_sha256 = ? AND prompt_version = ? AND rating IS NULL
                 AND unanswered_offers >= ?""",
            (*definition, MAXIMUM_UNANSWERED_OFFERS),
        ).fetchall()
        if not rows:
            continue
        latest_rating_at = connection.execute(
            """SELECT COALESCE(MAX(rated_at), '') FROM abstract_triage_ratings
               WHERE topic_id = ? AND topic_relevance_sha256 = ? AND prompt_version = ? AND rating IS NOT NULL""",
            definition,
        ).fetchone()[0]
        given_up[topic_id] = GivenUpPapers(
            frozenset(row["paper_id"] for row in rows),
            frozenset(row["paper_id"] for row in rows if row["last_offered_at"] <= latest_rating_at),
        )
    return given_up


def load_paper_ids_offered_since(
    connection: sqlite3.Connection, relevance_by_topic_id: Mapping[str, str], since: str
) -> dict[str, frozenset[str]]:
    """{topic id: papers sent to the model at or after `since` under the topic's present relevance}, rated or not."""
    return {
        topic_id: frozenset(
            row["paper_id"]
            for row in connection.execute(
                """SELECT paper_id FROM abstract_triage_ratings
                   WHERE topic_id = ? AND topic_relevance_sha256 = ? AND prompt_version = ? AND last_offered_at >= ?""",
                (topic_id, relevance_sha256, ABSTRACT_TRIAGE_PROMPT_VERSION, since),
            )
        )
        for topic_id, relevance_sha256 in relevance_by_topic_id.items()
    }


def load_stored_rating(connection: sqlite3.Connection, paper_id: str, topic_id: str) -> StoredTriageRating | None:
    """The stored rating of a paper for a topic, current or not (the caller compares hash and version); None when
    there is none."""
    row = connection.execute(
        """SELECT paper_id, topic_id, rating, reason, model_name, model_identity, rated_at, prompt_version,
                  topic_relevance_sha256
           FROM abstract_triage_ratings WHERE paper_id = ? AND topic_id = ? AND rating IS NOT NULL""",
        (paper_id, topic_id),
    ).fetchone()
    if row is None:
        return None
    return StoredTriageRating(
        paper_id=row["paper_id"],
        topic_id=row["topic_id"],
        rating=row["rating"],
        reason=row["reason"],
        model_name=row["model_name"],
        model_identity=row["model_identity"],
        rated_at=row["rated_at"],
        prompt_version=row["prompt_version"],
    )


def load_rating_relevance_sha256(connection: sqlite3.Connection, paper_id: str, topic_id: str) -> str | None:
    row = connection.execute(
        "SELECT topic_relevance_sha256 FROM abstract_triage_ratings WHERE paper_id = ? AND topic_id = ?",
        (paper_id, topic_id),
    ).fetchone()
    return None if row is None else str(row[0])


@dataclass(frozen=True)
class ShortlistPlace:
    """Where a paper stands on its topic's short list (for `explain`)."""

    inclusion: ShortlistInclusion
    fused_rank: int
    first_shortlisted_at: str
    unanswered_offers: int


def load_shortlist_place(connection: sqlite3.Connection, paper_id: str, topic_id: str) -> ShortlistPlace | None:
    row = connection.execute(
        f"""SELECT shortlist.inclusion, shortlist.fused_rank, shortlist.first_shortlisted_at,
                   {_CURRENT_OFFERS_SQL} AS offers
            FROM abstract_triage_shortlist AS shortlist
            LEFT JOIN abstract_triage_ratings AS rating
                   ON rating.paper_id = shortlist.paper_id AND rating.topic_id = shortlist.topic_id
            WHERE shortlist.paper_id = :paper_id AND shortlist.topic_id = :topic_id""",  # noqa: S608  # constants only
        {"paper_id": paper_id, "topic_id": topic_id, "prompt_version": ABSTRACT_TRIAGE_PROMPT_VERSION},
    ).fetchone()
    if row is None:
        return None
    return ShortlistPlace(
        inclusion=ShortlistInclusion(row["inclusion"]),
        fused_rank=row["fused_rank"],
        first_shortlisted_at=row["first_shortlisted_at"],
        unanswered_offers=row["offers"] or 0,
    )


def store_topic_triage_run(connection: sqlite3.Connection, run: TopicTriageRun) -> None:
    """Replace the topic's run summary; the time of the latest fallback is kept across runs. Inside a transaction."""
    connection.execute(
        """INSERT INTO abstract_triage_topic_runs (topic_id, marked_at, pool_size, shortlist_size, new_release_count,
               exploration_count, empty_slots, fell_back, slots_awaiting_ratings, last_fallback_at)
           VALUES (:topic_id, :marked_at, :pool_size, :shortlist_size, :new_release_count, :exploration_count,
                   :empty_slots, :fell_back, :slots_awaiting_ratings, CASE WHEN :fell_back THEN :marked_at END)
           ON CONFLICT (topic_id) DO UPDATE SET
               marked_at = excluded.marked_at, pool_size = excluded.pool_size,
               shortlist_size = excluded.shortlist_size, new_release_count = excluded.new_release_count,
               exploration_count = excluded.exploration_count, empty_slots = excluded.empty_slots,
               fell_back = excluded.fell_back, slots_awaiting_ratings = excluded.slots_awaiting_ratings,
               last_fallback_at = COALESCE(excluded.last_fallback_at, abstract_triage_topic_runs.last_fallback_at)""",
        {
            "topic_id": run.topic_id,
            "marked_at": run.marked_at,
            "pool_size": run.pool_size,
            "shortlist_size": run.shortlist_size,
            "new_release_count": run.new_release_count,
            "exploration_count": run.exploration_count,
            "empty_slots": run.empty_slots,
            "fell_back": int(run.fell_back),
            "slots_awaiting_ratings": run.slots_awaiting_ratings,
        },
    )


def load_slots_awaiting_ratings_since(connection: sqlite3.Connection) -> str | None:
    """When the last promotion run that left slots open for a follow-up pass marked its lists (None: the last run
    left none). Every promotion run rewrites every ranked topic's summary, so a follow-up pass clears it."""
    row = connection.execute(
        "SELECT MAX(marked_at) AS marked_at FROM abstract_triage_topic_runs WHERE slots_awaiting_ratings > 0"
    ).fetchone()
    return str(row["marked_at"]) if row["marked_at"] is not None else None


def load_reading_slots_used_up_at(connection: sqlite3.Connection) -> str | None:
    """When the last promotion run marked its lists, if it left no reading slot of its day (None: it left some, kept
    open for ratings or empty because too few papers were rated well enough, or no run is on record)."""
    row = connection.execute(
        """SELECT MAX(marked_at) AS marked_at, MAX(slots_awaiting_ratings + empty_slots) AS most_slots_left
           FROM abstract_triage_topic_runs"""
    ).fetchone()
    return str(row["marked_at"]) if row["most_slots_left"] == 0 else None


def topic_has_open_triage_job(connection: sqlite3.Connection, topic_id: str) -> bool:
    """A triage job of the topic is queued, running or parked: a second one must not be queued."""
    return (
        connection.execute(
            """SELECT 1 FROM jobs WHERE kind = ? AND json_extract(input_json, '$.topic_id') = ?
                   AND status IN ('queued', 'running', 'waiting_for_batch') LIMIT 1""",
            (ABSTRACT_TRIAGE_JOB_KIND, topic_id),
        ).fetchone()
        is not None
    )


def load_triage_state_by_topic(connection: sqlite3.Connection) -> dict[str, TopicTriageState]:
    """{topic id: TopicTriageState} for every active topic with a run summary, as of the last promotion run. A rating
    counts when it was made under the relevance hash the list was marked with and the present prompt version."""
    states: dict[str, TopicTriageState] = {}
    for run_row in connection.execute(
        """SELECT run.*, topics.topic_key FROM abstract_triage_topic_runs AS run
           JOIN topics ON topics.topic_id = run.topic_id
           WHERE topics.status = 'active' ORDER BY topics.topic_key"""
    ):
        topic_id = run_row["topic_id"]
        rating_counts: dict[int, int] = dict.fromkeys(range(MINIMUM_TRIAGE_RATING, MAXIMUM_TRIAGE_RATING + 1), 0)
        listed = waiting = given_up = 0
        waiting_since: str | None = None
        for row in connection.execute(
            f"""SELECT shortlist.first_shortlisted_at,
                       CASE WHEN {_CURRENT_RATING_SQL} THEN rating.rating END AS current_rating,
                       {_CURRENT_OFFERS_SQL} AS offers
                FROM abstract_triage_shortlist AS shortlist
                LEFT JOIN abstract_triage_ratings AS rating
                       ON rating.paper_id = shortlist.paper_id AND rating.topic_id = shortlist.topic_id
                WHERE shortlist.topic_id = :topic_id""",  # noqa: S608  # module constants only
            {"topic_id": topic_id, "prompt_version": ABSTRACT_TRIAGE_PROMPT_VERSION},
        ):
            listed += 1
            if row["current_rating"] is not None:
                rating_counts[row["current_rating"]] += 1
            elif (row["offers"] or 0) >= MAXIMUM_UNANSWERED_OFFERS:
                given_up += 1
            else:
                waiting += 1
                if waiting_since is None or row["first_shortlisted_at"] < waiting_since:
                    waiting_since = row["first_shortlisted_at"]
        states[topic_id] = TopicTriageState(
            topic_id=topic_id,
            topic_key=run_row["topic_key"],
            marked_at=run_row["marked_at"],
            pool_size=run_row["pool_size"],
            shortlist_size=run_row["shortlist_size"],
            new_release_count=run_row["new_release_count"],
            exploration_count=run_row["exploration_count"],
            listed_count=listed,
            rated_count_by_rating=rating_counts,
            waiting_count=waiting,
            waiting_since=waiting_since,
            given_up_count=given_up,
            empty_slots=run_row["empty_slots"],
            slots_awaiting_ratings=run_row["slots_awaiting_ratings"],
            fell_back=bool(run_row["fell_back"]),
            last_fallback_at=run_row["last_fallback_at"],
            triage_job_open=topic_has_open_triage_job(connection, topic_id),
        )
    return states
