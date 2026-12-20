"""Which catalogued papers are the user's private seeds or examples, for the dashboard to keep from viewers.

A paper is private here when it is, or ever was, one of: a topic's example paper (any topic, any status), a member
of a synced seed library or collection, a seed library item, a paper with a `seed` verdict, or a paper found by a
seed discovery route. Over-including is safe: the dashboard only hides these papers from viewers who are not signed
in. Read-only.
"""

from __future__ import annotations

import sqlite3

from paperwatch.core.discovery_routes import SEED_DISCOVERY_ROUTE_PREFIXES
from paperwatch.core.errors import SourceInputError
from paperwatch.core.scholarly_identifiers import normalize_identifier

_DIRECT_SEED_PAPERS_SQL = """
    SELECT paper_id FROM paper_seed_memberships
    UNION SELECT paper_id FROM seed_items
    UNION SELECT paper_id FROM paper_feedback WHERE verdict = 'seed'
"""


def load_private_seed_paper_ids(connection: sqlite3.Connection) -> frozenset[str]:
    paper_ids = {row[0] for row in connection.execute(_DIRECT_SEED_PAPERS_SQL)}
    for prefix in SEED_DISCOVERY_ROUTE_PREFIXES:
        paper_ids.update(
            row[0]
            for row in connection.execute(
                "SELECT DISTINCT paper_id FROM paper_discoveries WHERE substr(route, 1, ?) = ?", (len(prefix), prefix)
            )
        )
    for (identifier_text,) in connection.execute("SELECT DISTINCT identifier FROM topic_seed_papers"):
        scheme, _, value = str(identifier_text).partition(":")
        try:
            identifier = normalize_identifier(scheme, value)
        except SourceInputError:
            continue
        paper_ids.update(
            row[0]
            for row in connection.execute(
                "SELECT paper_id FROM paper_aliases WHERE provider = ? AND provider_paper_id = ?",
                (identifier.scheme, identifier.value),
            )
        )
    return frozenset(paper_ids)
