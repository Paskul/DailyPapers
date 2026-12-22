"""Read models for the dashboard's abstract triage and title-only notes: a topic's short list with its ratings, one
paper's ratings per topic, the ratings made in a period, and the notes per topic.

A rating is CURRENT when it was made under the present prompt version of the triage role and under its topic's
present effective relevance hash (paperwatch.topics.active_topics computes it; the caller passes them as a JSON
object {topic id: hash}, bound as one parameter); a stale rating is shown as stale, never as the paper's rating. On
a short list, as in paperwatch.storage.abstract_triage_store, a rating counts when it was made under the hash the
list was marked with. Ratings and reasons are model output about untrusted abstracts: values only.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

from paperwatch.core.abstract_triage import ABSTRACT_TRIAGE_PROMPT_VERSION, MAXIMUM_UNANSWERED_OFFERS
from paperwatch.storage.title_only_notes import load_noted_paper_ids_without_text

if not re.fullmatch(r"[a-z0-9.-]+", ABSTRACT_TRIAGE_PROMPT_VERSION):  # it is written into SQL below as a literal
    raise ValueError("the triage prompt version must be lowercase letters, digits, '.' and '-'")

# SQL conditions over a row `rating` of abstract_triage_ratings. Only module constants are interpolated.
CURRENT_PROMPT_SQL = f"rating.prompt_version = '{ABSTRACT_TRIAGE_PROMPT_VERSION}'"
# One `?`: the JSON object {topic id: present relevance hash}. Topic ids are 'tpc_' and hex, valid JSON path keys.
CURRENT_RELEVANCE_SQL = "rating.topic_relevance_sha256 = json_extract(?, '$.' || rating.topic_id)"
CURRENT_RATING_SQL = f"rating.rating IS NOT NULL AND {CURRENT_PROMPT_SQL} AND {CURRENT_RELEVANCE_SQL}"
# A short-list row `shortlist` whose paper has no current rating and may still be offered (it waits for a rating).
WAITING_ON_SHORTLIST_SQL = f"""NOT EXISTS (
        SELECT 1 FROM abstract_triage_ratings AS rating
        WHERE rating.paper_id = shortlist.paper_id AND rating.topic_id = shortlist.topic_id
          AND {CURRENT_PROMPT_SQL} AND rating.topic_relevance_sha256 = shortlist.topic_relevance_sha256
          AND (rating.rating IS NOT NULL OR rating.unanswered_offers >= {MAXIMUM_UNANSWERED_OFFERS}))"""  # noqa: S608


@dataclass(frozen=True)
class ShortlistedPaper:
    """One paper of a topic's short list. `title` is untrusted text."""

    paper_id: str
    title: str
    inclusion: str  # top | new_release | exploration
    fused_rank: int
    rating: int | None  # the current rating for the topic, or None while it waits
    first_shortlisted_at: str


@dataclass(frozen=True)
class PaperTriageRating:
    """A paper's stored rating for one topic (current or stale) and its place on that topic's short list."""

    topic_id: str
    topic_key: str
    rating: int | None
    reason: str | None  # model text; the caller decides who may see it
    rated_at: str | None
    model_identity: str | None
    current: bool
    shortlisted: bool
    inclusion: str | None
    fused_rank: int | None


def load_topic_shortlist(connection: sqlite3.Connection, topic_id: str) -> list[ShortlistedPaper]:
    """The topic's short list as marked by the last promotion run, best fused rank first."""
    return [
        ShortlistedPaper(
            paper_id=row["paper_id"],
            title=row["title"],
            inclusion=row["inclusion"],
            fused_rank=int(row["fused_rank"]),
            rating=row["current_rating"],
            first_shortlisted_at=row["first_shortlisted_at"],
        )
        for row in connection.execute(
            f"""SELECT shortlist.paper_id, paper.title, shortlist.inclusion, shortlist.fused_rank,
                       shortlist.first_shortlisted_at,
                       (SELECT rating.rating FROM abstract_triage_ratings AS rating
                        WHERE rating.paper_id = shortlist.paper_id AND rating.topic_id = shortlist.topic_id
                          AND rating.rating IS NOT NULL AND {CURRENT_PROMPT_SQL}
                          AND rating.topic_relevance_sha256 = shortlist.topic_relevance_sha256) AS current_rating
                FROM abstract_triage_shortlist AS shortlist
                JOIN papers AS paper ON paper.paper_id = shortlist.paper_id
                WHERE shortlist.topic_id = ?
                ORDER BY shortlist.fused_rank, shortlist.paper_id""",  # noqa: S608  # module constants only
            (topic_id,),
        )
    ]


def load_paper_triage(
    connection: sqlite3.Connection, paper_id: str, current_relevance_json: str
) -> list[PaperTriageRating]:
    """Every topic that rated the paper or lists it, by topic key. `current_relevance_json`: module docstring."""
    return [
        PaperTriageRating(
            topic_id=row["topic_id"],
            topic_key=row["topic_key"],
            rating=row["rating"],
            reason=row["reason"],
            rated_at=row["rated_at"],
            model_identity=row["model_identity"],
            current=bool(row["is_current"]),
            shortlisted=row["inclusion"] is not None,
            inclusion=row["inclusion"],
            fused_rank=row["fused_rank"],
        )
        for row in connection.execute(
            f"""WITH involved(topic_id) AS (
                    SELECT topic_id FROM abstract_triage_ratings WHERE paper_id = :paper_id AND rating IS NOT NULL
                    UNION SELECT topic_id FROM abstract_triage_shortlist WHERE paper_id = :paper_id)
                SELECT involved.topic_id, topic.topic_key, rating.rating, rating.reason, rating.rated_at,
                       rating.model_identity,
                       COALESCE({CURRENT_RATING_SQL.replace("?", ":relevance")}, 0) AS is_current,
                       shortlist.inclusion, shortlist.fused_rank
                FROM involved
                JOIN topics AS topic ON topic.topic_id = involved.topic_id
                LEFT JOIN abstract_triage_ratings AS rating
                       ON rating.paper_id = :paper_id AND rating.topic_id = involved.topic_id
                      AND rating.rating IS NOT NULL
                LEFT JOIN abstract_triage_shortlist AS shortlist
                       ON shortlist.paper_id = :paper_id AND shortlist.topic_id = involved.topic_id
                ORDER BY topic.topic_key""",  # noqa: S608  # module constants only
            {"paper_id": paper_id, "relevance": current_relevance_json},
        )
    ]


def count_abstracts_rated_between(connection: sqlite3.Connection, start_timestamp: str, end_timestamp: str) -> int:
    """Papers whose abstract the model rated in [start, end), for one topic or several, current or not (a scan of the
    ratings table)."""
    row = connection.execute(
        "SELECT COUNT(DISTINCT paper_id) FROM abstract_triage_ratings WHERE rated_at >= ? AND rated_at < ?",
        (start_timestamp, end_timestamp),
    ).fetchone()
    return int(row[0])


def count_shortlists_by_topic(connection: sqlite3.Connection) -> dict[str, tuple[int, int]]:
    """{topic id: (papers on its short list, of them with a current rating)} for every topic with a short list."""
    return {
        row["topic_id"]: (int(row["listed"]), int(row["rated"]))
        for row in connection.execute(
            f"""SELECT shortlist.topic_id, COUNT(*) AS listed,
                       SUM(EXISTS (SELECT 1 FROM abstract_triage_ratings AS rating
                                   WHERE rating.paper_id = shortlist.paper_id AND rating.topic_id = shortlist.topic_id
                                     AND rating.rating IS NOT NULL AND {CURRENT_PROMPT_SQL}
                                     AND rating.topic_relevance_sha256 = shortlist.topic_relevance_sha256)) AS rated
                FROM abstract_triage_shortlist AS shortlist GROUP BY shortlist.topic_id"""  # noqa: S608  # constants
        )
    }


def count_notes_by_topic(connection: sqlite3.Connection) -> dict[str, int]:
    """{topic id: papers noted, not read, by that topic's selection} over all time."""
    return {
        str(row[0]): int(row[1])
        for row in connection.execute(
            "SELECT topic_id, COUNT(*) FROM title_only_notes WHERE topic_id IS NOT NULL GROUP BY topic_id"
        )
    }


def count_notes_by_topic_key_between(
    connection: sqlite3.Connection, start_timestamp: str, end_timestamp: str
) -> dict[str, int]:
    """{topic key: papers noted in [start, end)}; a note without a topic counts under the key ''."""
    return {
        str(row[0]): int(row[1])
        for row in connection.execute(
            """SELECT COALESCE(topic.topic_key, ''), COUNT(*) FROM title_only_notes AS note
               LEFT JOIN topics AS topic ON topic.topic_id = note.topic_id
               WHERE note.noted_at >= ? AND note.noted_at < ? GROUP BY 1 ORDER BY 1""",
            (start_timestamp, end_timestamp),
        )
    }


def is_noted_paper_still_without_text(connection: sqlite3.Connection, paper_id: str) -> bool | None:
    """Whether a noted paper still has neither an abstract nor a usable extracted text (it stays out of the pools);
    None when the paper has no note."""
    if connection.execute("SELECT 1 FROM title_only_notes WHERE paper_id = ?", (paper_id,)).fetchone() is None:
        return None
    return paper_id in load_noted_paper_ids_without_text(connection)
