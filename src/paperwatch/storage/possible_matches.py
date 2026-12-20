"""Pairs of papers that may be one work but were not merged. Flag only; never merge.

A pair is stored once (sorted ids) in paper_possible_matches with its kind and evidence, for the operator (or a later
trusted identifier link) to resolve. Two kinds count as corroborated, one work by the rule of
paperwatch.core.work_identity.pair_is_corroborated (titles agree, and both list authors and the authors agree: the
same first author, or at least two family names in common); only those may keep a paper out of promotion
(storage/promotion_exclusions.py):

  * same_title_shared_author: equal normalized titles, and the authors agree;
  * linked_identifier_corroborated: one record's identifiers point at both papers, and their metadata agrees.

The other kinds are only suspected, listed by `status`, and exclude nothing:

  * same_title: equal normalized titles, but the authors do not agree (one common family name such as "Wang" is not
    agreement, and a side that lists no authors agrees with nothing);
  * linked_identifier_uncorroborated: a record claims an identifier of another paper whose metadata does not agree,
    e.g. an arXiv submission whose author typed someone else's DOI.

Whether two records are joined into one paper is never decided here: storage/catalog.py joins only on trusted
identifier links, never on metadata.

Call these helpers inside the catalog's write transaction.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from paperwatch.core.clock import utc_now_timestamp
from paperwatch.core.work_identity import authors_agree, pair_is_corroborated, shared_family_names

MATCH_REASON_SAME_TITLE = "same_title"
MATCH_REASON_SAME_TITLE_SHARED_AUTHOR = "same_title_shared_author"
MATCH_REASON_LINKED_IDENTIFIER_CORROBORATED = "linked_identifier_corroborated"
MATCH_REASON_LINKED_IDENTIFIER_UNCORROBORATED = "linked_identifier_uncorroborated"
CORROBORATED_MATCH_REASONS = (MATCH_REASON_SAME_TITLE_SHARED_AUTHOR, MATCH_REASON_LINKED_IDENTIFIER_CORROBORATED)
MINIMUM_WORDS_IN_TITLE_MATCH_KEY = 4  # "Introduction" or "Editorial" must not pair unrelated papers


def flag_papers_with_same_title(
    connection: sqlite3.Connection, *, new_paper_id: str, title_match_key: str, author_names: tuple[str, ...]
) -> list[str]:
    """Record a possible match for every other paper whose normalized title equals this one. Returns their ids."""
    if len(title_match_key.split()) < MINIMUM_WORDS_IN_TITLE_MATCH_KEY:
        return []
    flagged_paper_ids: list[str] = []
    for other_paper_row in connection.execute(
        "SELECT paper_id, authors_json FROM papers WHERE title_match_key = ? AND paper_id != ? ORDER BY paper_id",
        (title_match_key, new_paper_id),
    ).fetchall():
        other_author_names = json.loads(other_paper_row["authors_json"])
        shared_names = shared_family_names(author_names, other_author_names)
        match_reason = (
            MATCH_REASON_SAME_TITLE_SHARED_AUTHOR
            if authors_agree(author_names, other_author_names)
            else MATCH_REASON_SAME_TITLE
        )
        record_possible_match(
            connection,
            new_paper_id,
            other_paper_row["paper_id"],
            match_reason,
            {"title_match_key": title_match_key, "shared_family_names": shared_names},
        )
        flagged_paper_ids.append(other_paper_row["paper_id"])
    return flagged_paper_ids


def load_titles_and_authors(connection: sqlite3.Connection, paper_id: str) -> tuple[list[str], list[str]]:
    """Every title the paper is known by (its own and its editions') and every author name they list."""
    titles: list[str] = []
    authors: list[str] = []
    for row in connection.execute(
        """SELECT title, authors_json FROM papers WHERE paper_id = ?
           UNION ALL SELECT title, authors_json FROM paper_editions WHERE paper_id = ?""",
        (paper_id, paper_id),
    ):
        titles.append(row["title"])
        authors += [name for name in json.loads(row["authors_json"]) if isinstance(name, str)]
    return list(dict.fromkeys(titles)), list(dict.fromkeys(authors))


def flag_papers_linked_by_one_record(
    connection: sqlite3.Connection, paper_id: str, other_paper_id: str, evidence: dict[str, Any]
) -> str:
    """Record the pair that one record's identifiers point at, as corroborated or not. Returns the kind."""
    first_titles, first_authors = load_titles_and_authors(connection, paper_id)
    second_titles, second_authors = load_titles_and_authors(connection, other_paper_id)
    match_reason = (
        MATCH_REASON_LINKED_IDENTIFIER_CORROBORATED
        if pair_is_corroborated(first_titles, first_authors, second_titles, second_authors)
        else MATCH_REASON_LINKED_IDENTIFIER_UNCORROBORATED
    )
    record_possible_match(connection, paper_id, other_paper_id, match_reason, evidence)
    return match_reason


def record_possible_match(
    connection: sqlite3.Connection, paper_id_a: str, paper_id_b: str, match_reason: str, evidence: dict[str, Any]
) -> None:
    """Insert the unordered pair once; a later sighting of the same pair keeps the first evidence."""
    first_paper_id, second_paper_id = sorted((paper_id_a, paper_id_b))
    if first_paper_id == second_paper_id:
        return
    connection.execute(
        """INSERT OR IGNORE INTO paper_possible_matches (first_paper_id, second_paper_id, match_reason, evidence_json,
               detected_at) VALUES (?, ?, ?, ?, ?)""",
        (
            first_paper_id,
            second_paper_id,
            match_reason,
            json.dumps(evidence, ensure_ascii=False, sort_keys=True),
            utc_now_timestamp(),
        ),
    )
