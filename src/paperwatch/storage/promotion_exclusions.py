"""Which papers are kept out of the ranking pools, and why: the one place that answers it.

A paper listed by `load_unpromotable_papers` is never ranked, never promoted, never a label or a weak negative of
the learned fusion, and never a paper that near-duplicates are recognized by. Each rule is one `ExclusionRule`: a SELECT returning
`(paper_id, related_paper_id, related_role)` and the text that says why. To add a condition, append one rule to
`EXCLUSION_RULES`. A rule that depends on settings is built per call instead, like the one for works of an
excluded type or language (`_not_admitted_work_rule`, from storage/admission_rules.not_promotable_condition): a paper
catalogued before the admission filter existed, or before its type was known, is kept out here.

Queries may use the named parameter `:seed_paper_ids_json` (a JSON array of the catalog ids of the active seeds and
example papers). When a paper meets several rules, the first rule in `EXCLUSION_RULES` names the reason; within a rule,
the first row in (role priority, related paper id) order.

A possible-match pair keeps a paper out only when it is corroborated as one work (storage/possible_matches.py:
`same_title_shared_author` or `linked_identifier_corroborated`, unless the operator resolved it as different works;
or resolved as the same work). Pairs that are only suspected exclude nothing. Of a corroborated pair:

  * a seed or example paper keeps the other out;
  * otherwise a paper with a confirmed identifier keeps an unconfirmed look-alike out, whichever came first and
    whatever the look-alike already has. A paper is confirmed when a provider's clustering or the user's library
    vouches for it: it holds an identifier as `linked` or `library`, or its own record comes from such a provider
    (storage/catalog.py, paperwatch.core.work_identity). Title, authors and a typed DOI are public, so a copy can
    match them all, but it cannot make OpenAlex, Semantic Scholar or the user's library list it. A look-alike that was
    already promoted, queued or read keeps that promotion, its job and its reading (nothing is deleted, the pair
    stays listed for the operator); it only no longer keeps the confirmed paper out, which may then be ranked and
    promoted on its own score;
  * otherwise (both confirmed, or neither) the paper that is read, promoted or queued keeps the other out; when
    neither is, the one catalogued first may be promoted and keeps the later one out, unless the earlier one is
    withdrawn or itself of a work type or language not admitted.

`replace_stored_exclusions` keeps the last promotion run's answer in `paper_promotion_exclusions`, so `explain` and
`status` can say why a paper was not ranked without recomputing it.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from paperwatch.core.work_identity import CONFIRMING_PROVIDERS, LIBRARY_PROVIDERS
from paperwatch.storage.admission_rules import not_promotable_condition
from paperwatch.storage.possible_matches import CORROBORATED_MATCH_REASONS

POSSIBLE_COPY_KIND = "possible_copy"
NOT_ADMITTED_WORK_KIND = "work_type_or_language"
CATALOGUED_EARLIER_ROLE = "catalogued earlier"
SEED_ROLE = "seed or example paper"
CONFIRMED_ROLE = "its identifier is confirmed"
# What the related paper of a possible copy is, best reason first.
RELATED_ROLE_ORDER = (SEED_ROLE, CONFIRMED_ROLE, "read", "promoted", "queued for reading", CATALOGUED_EARLIER_ROLE)


@dataclass(frozen=True)
class Unpromotable:
    """Why one paper is kept out of the pools."""

    kind: str
    reason: str  # for people, e.g. "possible copy of p_123 (seed or example paper)"
    related_paper_id: str | None = None


@dataclass(frozen=True)
class ExclusionRule:
    kind: str
    query: str  # SELECT paper_id, related_paper_id, related_role (the last two may be NULL)
    describe: Callable[[str | None, str | None], str]


# A paper and its possible matches that are corroborated as one work (both directions): a corroborated kind not
# resolved as different works, or any pair the operator resolved as the same work.
_CORROBORATED_PAIR_CONDITION = (
    "(resolution = 'same_work' OR (resolution != 'different_works' AND match_reason IN ("
    + ", ".join(f"'{reason}'" for reason in CORROBORATED_MATCH_REASONS)
    + ")))"
)
_POSSIBLE_MATCHES_SQL = f"""
    SELECT first_paper_id AS paper_id, second_paper_id AS other_paper_id FROM paper_possible_matches
     WHERE {_CORROBORATED_PAIR_CONDITION}
    UNION
    SELECT second_paper_id, first_paper_id FROM paper_possible_matches WHERE {_CORROBORATED_PAIR_CONDITION}
"""  # noqa: S608  # constant SQL only
_SEEDS_SQL = "SELECT value AS paper_id FROM json_each(:seed_paper_ids_json)"
_ANCHORS_SQL = f"""
    SELECT value AS paper_id, '{SEED_ROLE}' AS role FROM json_each(:seed_paper_ids_json)
    UNION SELECT paper_id, 'read' FROM reviews
    UNION SELECT paper_id, 'promoted' FROM paper_promotions
    UNION SELECT paper_id, 'queued for reading' FROM jobs WHERE paper_id IS NOT NULL
"""  # noqa: S608  # constant SQL only

_CONFIRMED_PROVIDERS_SQL = ", ".join(f"'{provider}'" for provider in sorted(CONFIRMING_PROVIDERS | LIBRARY_PROVIDERS))
# Papers a provider's clustering or the user's library vouches for (module docstring).
_CONFIRMED_PAPERS_SQL = f"""
    SELECT DISTINCT paper_id FROM paper_aliases
     WHERE link_kind IN ('linked', 'library') OR (link_kind = 'own' AND provider IN ({_CONFIRMED_PROVIDERS_SQL}))
"""  # noqa: S608  # constant SQL only
# The pair's sides differ in confirmation: matches.paper_id is the unconfirmed one.
_UNCONFIRMED_SIDE_CONDITION = """
    matches.paper_id NOT IN (SELECT paper_id FROM confirmed)
    AND matches.other_paper_id IN (SELECT paper_id FROM confirmed)
"""
_CONFIRMED_SIDE_CONDITION = """
    matches.paper_id IN (SELECT paper_id FROM confirmed)
    AND matches.other_paper_id NOT IN (SELECT paper_id FROM confirmed)
"""

_SEED_RULE = ExclusionRule(
    kind=POSSIBLE_COPY_KIND,
    query=f"""
        WITH matches AS ({_POSSIBLE_MATCHES_SQL}), seeds AS ({_SEEDS_SQL})
        SELECT matches.paper_id, matches.other_paper_id, '{SEED_ROLE}'
          FROM matches WHERE matches.other_paper_id IN (SELECT paper_id FROM seeds)""",  # noqa: S608  # constant SQL only
    describe=lambda related_paper_id, related_role: f"possible copy of {related_paper_id} ({related_role})",
)

# Of a pair that differs in confirmation, the unconfirmed look-alike waits, unless it is a seed or example paper.
_CONFIRMED_SIDE_RULE = ExclusionRule(
    kind=POSSIBLE_COPY_KIND,
    query=f"""
        WITH matches AS ({_POSSIBLE_MATCHES_SQL}), seeds AS ({_SEEDS_SQL}), confirmed AS ({_CONFIRMED_PAPERS_SQL})
        SELECT matches.paper_id, matches.other_paper_id, '{CONFIRMED_ROLE}'
          FROM matches
         WHERE {_UNCONFIRMED_SIDE_CONDITION}
           AND matches.paper_id NOT IN (SELECT paper_id FROM seeds)""",  # noqa: S608  # constant SQL only
    describe=lambda related_paper_id, related_role: f"possible copy of {related_paper_id} ({related_role})",
)

# A paper read, promoted or queued keeps its look-alike out, unless the look-alike is confirmed and it is not.
_POSSIBLE_COPY_RULE = ExclusionRule(
    kind=POSSIBLE_COPY_KIND,
    query=f"""
        WITH matches AS ({_POSSIBLE_MATCHES_SQL}), anchors AS ({_ANCHORS_SQL}), confirmed AS ({_CONFIRMED_PAPERS_SQL})
        SELECT matches.paper_id, matches.other_paper_id, anchors.role
          FROM matches JOIN anchors ON anchors.paper_id = matches.other_paper_id
         WHERE NOT ({_CONFIRMED_SIDE_CONDITION})""",  # noqa: S608  # constant SQL only
    describe=lambda related_paper_id, related_role: f"possible copy of {related_paper_id} ({related_role})",
)

# Of a corroborated pair of which neither is an anchor, the later catalogued one waits for the earlier one.
_CATALOGUED_EARLIER_RULE = ExclusionRule(
    kind=POSSIBLE_COPY_KIND,
    query=f"""
        WITH matches AS ({_POSSIBLE_MATCHES_SQL}), anchors AS ({_ANCHORS_SQL}), confirmed AS ({_CONFIRMED_PAPERS_SQL})
        SELECT matches.paper_id, matches.other_paper_id, '{CATALOGUED_EARLIER_ROLE}'
          FROM matches
          JOIN papers AS later ON later.paper_id = matches.paper_id
          JOIN papers AS earlier ON earlier.paper_id = matches.other_paper_id
         WHERE (earlier.discovered_at, earlier.rowid) < (later.discovered_at, later.rowid)
           AND matches.paper_id NOT IN (SELECT paper_id FROM anchors)
           AND matches.other_paper_id NOT IN (SELECT paper_id FROM anchors)
           AND matches.other_paper_id NOT IN (SELECT paper_id FROM paper_withdrawals)
           AND NOT ({_CONFIRMED_SIDE_CONDITION})""",  # noqa: S608  # constant SQL only
    describe=lambda related_paper_id, related_role: f"possible copy of {related_paper_id} ({related_role})",
)

EXCLUSION_RULES: tuple[ExclusionRule, ...] = (
    _SEED_RULE,
    _CONFIRMED_SIDE_RULE,
    _POSSIBLE_COPY_RULE,
    _CATALOGUED_EARLIER_RULE,
)


def _not_admitted_work_rule(excluded_work_types: Iterable[str], languages: Iterable[str]) -> ExclusionRule | None:
    """The rule for works a provider states to be of an excluded type or in a language not admitted; None when the
    settings exclude nothing. The stored type and language are bounded, printable values (core/work_kinds.py)."""
    condition = not_promotable_condition(excluded_work_types, languages)
    if condition == "0":
        return None
    return ExclusionRule(
        kind=NOT_ADMITTED_WORK_KIND,
        query=f"""
            SELECT paper.paper_id, NULL,
                   'type ' || COALESCE(paper.work_type, 'not stated')
                   || ', language ' || COALESCE(paper.language, 'not stated')
              FROM papers AS paper WHERE {condition}""",  # noqa: S608  # the condition holds validated settings only
        describe=lambda related_paper_id, stated: (
            f"left out by its work type or language ({stated}); see collection.excluded_work_types and "
            "collection.languages"
        ),
    )


def load_unpromotable_papers(
    connection: sqlite3.Connection,
    seed_paper_ids: Iterable[str] = (),
    *,
    excluded_work_types: Iterable[str] = (),
    languages: Iterable[str] = (),
) -> dict[str, Unpromotable]:
    """{paper id: why it is kept out of the pools} under EXCLUSION_RULES and the work-type and language settings
    (module docstring). `seed_paper_ids` are the catalog ids of the active seeds and example papers;
    `excluded_work_types` and `languages` are [collection]'s lists (empty: that rule excludes nothing). Reads only."""
    parameters = {"seed_paper_ids_json": json.dumps(sorted(set(seed_paper_ids)))}
    unpromotable: dict[str, Unpromotable] = {}
    work_rule = _not_admitted_work_rule(excluded_work_types, languages)
    not_admitted_paper_ids = (
        {str(row[0]) for row in connection.execute(work_rule.query)} if work_rule is not None else set()
    )
    for rule in (*EXCLUSION_RULES, *([work_rule] if work_rule is not None else [])):
        rows = sorted(
            (
                (row[0], row[1], row[2])
                for row in connection.execute(rule.query, parameters if ":seed_paper_ids_json" in rule.query else {})
                if row[0] not in unpromotable
                and not (rule is _CATALOGUED_EARLIER_RULE and row[1] in not_admitted_paper_ids)
            ),
            key=lambda row: (row[0], _role_rank(row[2]), row[1] or ""),
        )
        for paper_id, related_paper_id, related_role in rows:
            if paper_id not in unpromotable:
                unpromotable[paper_id] = Unpromotable(
                    rule.kind, rule.describe(related_paper_id, related_role), related_paper_id
                )
    return unpromotable


def load_possible_match_partners(connection: sqlite3.Connection, paper_ids: Iterable[str]) -> dict[str, frozenset[str]]:
    """{paper id: its corroborated possible matches among `paper_ids`} (suspected pairs and pairs resolved as
    different works are ignored), for the rule that of two candidates that may be the same work only one is
    promoted."""
    wanted = set(paper_ids)
    partners: dict[str, set[str]] = {}
    for row in connection.execute(_POSSIBLE_MATCHES_SQL):
        if row[0] in wanted and row[1] in wanted:
            partners.setdefault(row[0], set()).add(row[1])
    return {paper_id: frozenset(others) for paper_id, others in partners.items()}


def replace_stored_exclusions(
    connection: sqlite3.Connection, unpromotable: dict[str, Unpromotable], recorded_at: str
) -> None:
    """Keep exactly `unpromotable` as the stored exclusions. Call inside a write transaction."""
    connection.execute("DELETE FROM paper_promotion_exclusions")
    connection.executemany(
        """INSERT INTO paper_promotion_exclusions (paper_id, kind, reason, related_paper_id, recorded_at)
           VALUES (?, ?, ?, ?, ?)""",
        [
            (paper_id, entry.kind, entry.reason, entry.related_paper_id, recorded_at)
            for paper_id, entry in sorted(unpromotable.items())
        ],
    )


def load_stored_exclusion(connection: sqlite3.Connection, paper_id: str) -> Unpromotable | None:
    row = connection.execute(
        "SELECT kind, reason, related_paper_id FROM paper_promotion_exclusions WHERE paper_id = ?", (paper_id,)
    ).fetchone()
    return None if row is None else Unpromotable(row[0], row[1], row[2])


def count_stored_exclusions_by_kind(connection: sqlite3.Connection) -> dict[str, int]:
    return {
        row[0]: int(row[1])
        for row in connection.execute(
            "SELECT kind, COUNT(*) FROM paper_promotion_exclusions GROUP BY kind ORDER BY kind"
        )
    }


def _role_rank(role: str | None) -> int:
    return RELATED_ROLE_ORDER.index(role) if role in RELATED_ROLE_ORDER else len(RELATED_ROLE_ORDER)
