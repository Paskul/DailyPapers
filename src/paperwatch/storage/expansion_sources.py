"""What the expansion routes start from: a topic's well-rated readings and its seeds, with what may be sent for them.

A paper the user named (a seed of the private library or a topic's example paper) or rated (any verdict in
paper_feedback) is the user's own signal. With collector.allow_lookup_by_seed_identifier = false (the default) no
provider request is built from such a paper, whether or not a public route also found it: it is no lookup target,
no anchor for citing or related works, and no recommendation example, and feedback verdicts neither choose nor
label what is sent. A paper paperwatch found through a public route and judged itself stays usable. The gateway
enforces the rule for every request (providers/provider_gateway.py); this module lets the stages leave such papers
out without asking and say why they are idle.
"""

from __future__ import annotations

import sqlite3

from paperwatch.core.discovery_routes import SEED_DISCOVERY_ROUTE_PREFIXES
from paperwatch.core.scholarly_identifiers import ARXIV_SCHEME, DOI_SCHEME, OPENALEX_SCHEME
from paperwatch.storage.catalog import load_discovery_routes


def paper_was_found_by_a_public_route(connection: sqlite3.Connection, paper_id: str) -> bool:
    """True if some route other than the private seed library found the paper."""
    return any(
        not route.startswith(SEED_DISCOVERY_ROUTE_PREFIXES) for route in load_discovery_routes(connection, paper_id)
    )


def describe_users_own_paper(connection: sqlite3.Connection, paper_id: str) -> str | None:
    """How the paper is the user's own ('a paper of your private seed library', 'a paper you rated'), or None when
    paperwatch found it through public routes only and the user never rated it."""
    if any(route.startswith(SEED_DISCOVERY_ROUTE_PREFIXES) for route in load_discovery_routes(connection, paper_id)):
        return "a paper of your private seed library or an example paper"
    if connection.execute("SELECT 1 FROM paper_feedback WHERE paper_id = ? LIMIT 1", (paper_id,)).fetchone():
        return "a paper you rated"
    return None


def paper_was_named_or_rated_by_the_user(connection: sqlite3.Connection, paper_id: str) -> bool:
    """True if the paper came from the user's seeds or example papers, or the user gave it any feedback verdict."""
    return describe_users_own_paper(connection, paper_id) is not None


def load_openalex_work_id(connection: sqlite3.Connection, paper_id: str) -> str | None:
    """The paper's OpenAlex work id ('W123'), if the catalog knows it."""
    row = connection.execute(
        "SELECT provider_paper_id FROM paper_aliases WHERE paper_id = ? AND provider = ? ORDER BY provider_paper_id",
        (paper_id, OPENALEX_SCHEME),
    ).fetchone()
    return str(row["provider_paper_id"]) if row else None


def load_recommendation_identifiers(connection: sqlite3.Connection, paper_id: str) -> list[str]:
    """'arxiv:...' and 'doi:...' identifiers of the paper that Semantic Scholar accepts as examples, arXiv first."""
    return [
        f"{row['provider']}:{row['provider_paper_id']}"
        for row in connection.execute(
            """SELECT provider, provider_paper_id FROM paper_aliases WHERE paper_id = ? AND provider IN (?, ?)
               ORDER BY provider = ? DESC, provider_paper_id""",
            (paper_id, ARXIV_SCHEME, DOI_SCHEME, ARXIV_SCHEME),
        )
    ]


def list_well_rated_reviewed_papers(
    connection: sqlite3.Connection, topic_id: str, *, minimum_topic_score: int, limit: int
) -> list[str]:
    """Papers whose reading the topic assessor rated at least `minimum_topic_score` (0-100) for this topic, best
    first, then most recently assessed."""
    return [
        row["paper_id"]
        for row in connection.execute(
            """SELECT reviews.paper_id AS paper_id, MAX(assessment.topic_score) AS best_score,
                      MAX(assessment.assessed_at) AS latest
               FROM review_topic_assessments AS assessment JOIN reviews ON reviews.review_id = assessment.review_id
               WHERE assessment.topic_id = ? AND assessment.topic_score >= ?
                 AND reviews.paper_id NOT IN (SELECT paper_id FROM paper_withdrawals)
               GROUP BY reviews.paper_id ORDER BY best_score DESC, latest DESC, reviews.paper_id LIMIT ?""",
            (topic_id, minimum_topic_score, limit),
        )
    ]


def list_negative_example_paper_ids(connection: sqlite3.Connection, topic_id: str) -> list[str]:
    """Papers whose verdict that counts for this topic (the latest given for it or for every topic, as in
    storage/paper_feedback.load_effective_feedback) is `not_relevant`, most recent verdict first, used as negative
    recommendation examples. Only for collector.allow_lookup_by_seed_identifier = true: a verdict is the user's own
    signal (module docstring).

    Only papers a public provider route found: a paper known only from the private seed library is never sent as a
    negative, since a negative verdict on a private paper has no reason to leave the machine. Withdrawn works are
    left out."""
    rows = connection.execute(
        """WITH applicable AS (
               SELECT paper_id, verdict, given_at,
                      ROW_NUMBER() OVER (PARTITION BY paper_id ORDER BY given_at DESC, feedback_id DESC) AS recency
               FROM paper_feedback WHERE topic_id = ? OR topic_id IS NULL)
           SELECT paper_id FROM applicable
           WHERE recency = 1 AND verdict = 'not_relevant'
             AND paper_id NOT IN (SELECT paper_id FROM paper_withdrawals)
           ORDER BY given_at DESC, paper_id""",
        (topic_id,),
    ).fetchall()
    return [row["paper_id"] for row in rows if paper_was_found_by_a_public_route(connection, row["paper_id"])]
