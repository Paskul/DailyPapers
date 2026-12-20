"""The core-references route's rows (`reference_list_fetches`, `core_reference_parents`, `core_reference_lookups`) and
the counts read from them and from `citation_edges`.

A parent's reference list is stored as citation edges with provenance `REFERENCE_LIST_PROVENANCE` (the provenance of
the references of reviewed papers, so the reference stage can reuse a stored list). The rules (who is a parent, which
works qualify) live in `paperwatch.pipeline.discovery`; this module reads and writes rows. Call the write helpers
inside a write transaction.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass

from paperwatch.core.discovery_routes import SEED_DISCOVERY_ROUTE_PREFIXES
from paperwatch.core.scholarly_identifiers import OPENALEX_SCHEME

REFERENCE_LIST_PROVENANCE = "openalex:referenced_works"
FETCH_STATUS_FETCHED = "fetched"
FETCH_STATUS_NOT_RETURNED = "not_returned"  # an answer did not hold the work: it is asked for again
FETCH_STATUS_NO_PROVIDER_RECORD = "no_provider_record"
PARENT_KIND_CANDIDATE = "candidate"
PARENT_KIND_SEED = "seed"


@dataclass(frozen=True)
class StoredReferenceList:
    paper_id: str
    openalex_work_id: str
    fetch_status: str
    referenced_work_ids: tuple[str, ...]  # in the order they were stored (the provider's order)


@dataclass(frozen=True)
class CoreReferenceParent:
    paper_id: str
    parent_kind: str  # PARENT_KIND_CANDIDATE | PARENT_KIND_SEED
    parent_rank: int | None


@dataclass(frozen=True)
class CitedWorkCount:
    """One cited OpenAlex work and how many distinct candidate and seed parents of a topic cite it."""

    openalex_work_id: str
    cited_paper_id: str | None  # the catalog paper it resolves to, if any
    citing_candidates: int
    citing_seeds: int

    @property
    def citing_parents(self) -> int:
        return self.citing_candidates + self.citing_seeds


# --------------------------------------------------------------------------------------------------------------------
# Stored reference lists
# --------------------------------------------------------------------------------------------------------------------


def load_paper_ids_with_stored_reference_list(connection: sqlite3.Connection, paper_ids: Iterable[str]) -> set[str]:
    """Of `paper_ids`, those whose reference list is settled: fetched, or OpenAlex had no record for good."""
    return _paper_ids_with_fetch_status(connection, paper_ids, (FETCH_STATUS_FETCHED, FETCH_STATUS_NO_PROVIDER_RECORD))


def load_paper_ids_to_ask_again(connection: sqlite3.Connection, paper_ids: Iterable[str]) -> set[str]:
    """Of `paper_ids`, those an earlier answer left out (`not_returned`), to be asked for again."""
    return _paper_ids_with_fetch_status(connection, paper_ids, (FETCH_STATUS_NOT_RETURNED,))


def _paper_ids_with_fetch_status(
    connection: sqlite3.Connection, paper_ids: Iterable[str], fetch_statuses: tuple[str, ...]
) -> set[str]:
    wanted = list(dict.fromkeys(paper_ids))
    found: set[str] = set()
    for start in range(0, len(wanted), 500):
        chunk = wanted[start : start + 500]
        found.update(
            row["paper_id"]
            for row in connection.execute(
                f"""SELECT paper_id FROM reference_list_fetches
                    WHERE paper_id IN ({", ".join("?" * len(chunk))})
                      AND fetch_status IN ({", ".join("?" * len(fetch_statuses))})""",  # noqa: S608  # only ? placeholders are interpolated
                (*chunk, *fetch_statuses),
            )
        )
    return found


def load_stored_reference_list(connection: sqlite3.Connection, paper_id: str) -> StoredReferenceList | None:
    """The paper's stored list, or None. The ids are its `REFERENCE_LIST_PROVENANCE` edges in insertion order."""
    row = connection.execute(
        "SELECT openalex_work_id, fetch_status FROM reference_list_fetches WHERE paper_id = ?", (paper_id,)
    ).fetchone()
    if row is None:
        return None
    referenced = tuple(
        edge["cited_value"]
        for edge in connection.execute(
            """SELECT cited_value FROM citation_edges
               WHERE citing_paper_id = ? AND provenance = ? AND cited_scheme = ? ORDER BY rowid""",
            (paper_id, REFERENCE_LIST_PROVENANCE, OPENALEX_SCHEME),
        )
    )
    return StoredReferenceList(paper_id, row["openalex_work_id"], row["fetch_status"], referenced)


def record_reference_list_fetch(
    connection: sqlite3.Connection,
    *,
    paper_id: str,
    openalex_work_id: str,
    fetch_status: str,
    referenced_work_count: int,
    fetched_at: str,
) -> None:
    connection.execute(
        """INSERT INTO reference_list_fetches (paper_id, openalex_work_id, fetch_status, referenced_work_count,
               fetched_at) VALUES (?, ?, ?, ?, ?)
           ON CONFLICT (paper_id) DO UPDATE SET openalex_work_id = excluded.openalex_work_id,
               fetch_status = excluded.fetch_status, referenced_work_count = excluded.referenced_work_count,
               fetched_at = excluded.fetched_at""",
        (paper_id, openalex_work_id, fetch_status, referenced_work_count, fetched_at),
    )


def record_reference_list_not_returned(
    connection: sqlite3.Connection,
    *,
    paper_id: str,
    openalex_work_id: str,
    maximum_answers_without_record: int,
    fetched_at: str,
) -> bool:
    """Count one successful answer that did not hold the paper's work. The paper is asked for again on a later run
    (`not_returned`) until `maximum_answers_without_record` such answers, then stored as having no provider record.
    Returns True when it is given up now. Never touches a list that was fetched."""
    connection.execute(
        """INSERT INTO reference_list_fetches (paper_id, openalex_work_id, fetch_status, referenced_work_count,
               answers_without_record, fetched_at) VALUES (?, ?, ?, 0, 1, ?)
           ON CONFLICT (paper_id) DO UPDATE SET openalex_work_id = excluded.openalex_work_id,
               answers_without_record = answers_without_record + 1, fetched_at = excluded.fetched_at
           WHERE fetch_status = ?""",
        (paper_id, openalex_work_id, FETCH_STATUS_NOT_RETURNED, fetched_at, FETCH_STATUS_NOT_RETURNED),
    )
    connection.execute(
        "UPDATE reference_list_fetches SET fetch_status = ? WHERE paper_id = ? AND fetch_status = ? "
        "AND answers_without_record >= ?",
        (FETCH_STATUS_NO_PROVIDER_RECORD, paper_id, FETCH_STATUS_NOT_RETURNED, maximum_answers_without_record),
    )
    row = connection.execute(
        "SELECT fetch_status FROM reference_list_fetches WHERE paper_id = ?", (paper_id,)
    ).fetchone()
    return bool(row is not None and row["fetch_status"] == FETCH_STATUS_NO_PROVIDER_RECORD)


# --------------------------------------------------------------------------------------------------------------------
# Parents
# --------------------------------------------------------------------------------------------------------------------


def is_named_by_the_user_for_any_topic(connection: sqlite3.Connection, paper_id: str) -> bool:
    """True if the paper is an example paper of any topic (active, paused or archived) or came from the seed library:
    such a paper is never a candidate parent, only, with seed lookups allowed, a seed parent of its own topic."""
    seed_route_condition = " OR ".join("route LIKE ?" for _prefix in SEED_DISCOVERY_ROUTE_PREFIXES)
    return (
        connection.execute(
            f"""SELECT 1 FROM topic_seed_papers JOIN paper_aliases AS alias
                    ON topic_seed_papers.identifier = alias.provider || ':' || alias.provider_paper_id
                WHERE alias.paper_id = ?
                UNION ALL
                SELECT 1 FROM paper_discoveries WHERE paper_id = ? AND ({seed_route_condition})
                LIMIT 1""",  # noqa: S608  # only ? placeholders are interpolated
            (paper_id, paper_id, *(f"{prefix}%" for prefix in SEED_DISCOVERY_ROUTE_PREFIXES)),
        ).fetchone()
        is not None
    )


def replace_core_reference_parents(
    connection: sqlite3.Connection, topic_id: str, parents: Iterable[CoreReferenceParent], chosen_at: str
) -> None:
    """The topic's parents become exactly `parents`."""
    connection.execute("DELETE FROM core_reference_parents WHERE topic_id = ?", (topic_id,))
    connection.executemany(
        """INSERT OR IGNORE INTO core_reference_parents (topic_id, paper_id, parent_kind, parent_rank, chosen_at)
           VALUES (?, ?, ?, ?, ?)""",
        [(topic_id, parent.paper_id, parent.parent_kind, parent.parent_rank, chosen_at) for parent in parents],
    )


def load_cited_work_counts(connection: sqlite3.Connection, topic_id: str) -> list[CitedWorkCount]:
    """Every OpenAlex work cited by a parent of the topic whose list is stored, with the number of distinct candidate
    and seed parents citing it. Most citing parents first, then by OpenAlex id."""
    rows = connection.execute(
        """SELECT edge.cited_value AS work_id, MAX(edge.cited_paper_id) AS cited_paper_id,
                  COUNT(DISTINCT CASE WHEN parent.parent_kind = ? THEN parent.paper_id END) AS candidates,
                  COUNT(DISTINCT CASE WHEN parent.parent_kind = ? THEN parent.paper_id END) AS seeds
           FROM core_reference_parents AS parent
           JOIN reference_list_fetches AS fetch ON fetch.paper_id = parent.paper_id
           JOIN citation_edges AS edge ON edge.citing_paper_id = parent.paper_id
               AND edge.provenance = ? AND edge.cited_scheme = ?
           WHERE parent.topic_id = ?
           GROUP BY edge.cited_value""",
        (PARENT_KIND_CANDIDATE, PARENT_KIND_SEED, REFERENCE_LIST_PROVENANCE, OPENALEX_SCHEME, topic_id),
    ).fetchall()
    counts = [
        CitedWorkCount(row["work_id"], row["cited_paper_id"], int(row["candidates"]), int(row["seeds"])) for row in rows
    ]
    return sorted(counts, key=lambda count: (-count.citing_parents, count.openalex_work_id))


@dataclass(frozen=True)
class TopicCoreReferenceCounts:
    """For one topic: M, its candidate parents with a stored list, and k per catalogued paper (how many of them cite
    it). What the discovery-evidence signal and `paperwatch explain` read."""

    parent_count: int
    citing_parents_by_paper: dict[str, int]


def load_core_reference_counts(
    connection: sqlite3.Connection, topic_ids: Iterable[str]
) -> dict[str, TopicCoreReferenceCounts]:
    """{topic id: counts} for the given topics that have candidate parents with a stored, fetched list."""
    result: dict[str, TopicCoreReferenceCounts] = {}
    for topic_id in topic_ids:
        parent_count = connection.execute(
            """SELECT COUNT(*) FROM core_reference_parents AS parent
               JOIN reference_list_fetches AS fetch ON fetch.paper_id = parent.paper_id
                   AND fetch.fetch_status = ?
               WHERE parent.topic_id = ? AND parent.parent_kind = ?""",
            (FETCH_STATUS_FETCHED, topic_id, PARENT_KIND_CANDIDATE),
        ).fetchone()[0]
        if not parent_count:
            continue
        citing = {
            row["paper_id"]: int(row["citing"])
            for row in connection.execute(
                """SELECT edge.cited_paper_id AS paper_id, COUNT(DISTINCT edge.citing_paper_id) AS citing
                   FROM core_reference_parents AS parent
                   JOIN reference_list_fetches AS fetch ON fetch.paper_id = parent.paper_id
                       AND fetch.fetch_status = ?
                   JOIN citation_edges AS edge ON edge.citing_paper_id = parent.paper_id
                       AND edge.provenance = ? AND edge.cited_paper_id IS NOT NULL
                   WHERE parent.topic_id = ? AND parent.parent_kind = ?
                   GROUP BY edge.cited_paper_id""",
                (FETCH_STATUS_FETCHED, REFERENCE_LIST_PROVENANCE, topic_id, PARENT_KIND_CANDIDATE),
            )
        }
        result[topic_id] = TopicCoreReferenceCounts(int(parent_count), citing)
    return result


def load_core_reference_count_of_paper(
    connection: sqlite3.Connection, paper_id: str, topic_id: str
) -> tuple[int, int] | None:
    """(k, M) for one paper and topic: how many of the topic's M candidate parents with a stored list cite it. None
    when the topic has no such parent."""
    counts = load_core_reference_counts(connection, [topic_id]).get(topic_id)
    if counts is None:
        return None
    return counts.citing_parents_by_paper.get(paper_id, 0), counts.parent_count


# --------------------------------------------------------------------------------------------------------------------
# Works asked for
# --------------------------------------------------------------------------------------------------------------------


def load_looked_up_work_ids(connection: sqlite3.Connection, work_ids: Iterable[str]) -> set[str]:
    """Of `work_ids` (OpenAlex ids), those this route asked for before (whatever came of it)."""
    wanted = list(dict.fromkeys(work_ids))
    found: set[str] = set()
    for start in range(0, len(wanted), 500):
        chunk = wanted[start : start + 500]
        found.update(
            row["openalex_work_id"]
            for row in connection.execute(
                f"SELECT openalex_work_id FROM core_reference_lookups WHERE openalex_work_id IN ({', '.join('?' * len(chunk))})",  # noqa: S608  # only ? placeholders are interpolated
                chunk,
            )
        )
    return found


def count_looked_up_works_of_topic(connection: sqlite3.Connection, topic_id: str) -> int:
    return int(
        connection.execute("SELECT COUNT(*) FROM core_reference_lookups WHERE topic_id = ?", (topic_id,)).fetchone()[0]
    )


def record_core_reference_lookups(
    connection: sqlite3.Connection, topic_id: str, citing_parents_by_work: dict[str, int], looked_up_at: str
) -> None:
    connection.executemany(
        """INSERT OR IGNORE INTO core_reference_lookups (openalex_work_id, topic_id, citing_parents, looked_up_at)
           VALUES (?, ?, ?, ?)""",
        [(work_id, topic_id, citing, looked_up_at) for work_id, citing in citing_parents_by_work.items()],
    )
