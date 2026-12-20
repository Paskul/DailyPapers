"""The paper catalog: one canonical paper per work, its identifiers, its editions, and how it was found.

Identity rules:
  * Every identifier is normalized first (paperwatch.core.scholarly_identifiers). An alias (scheme, value) maps to
    exactly one paper (PRIMARY KEY), so the same work found by two routes lands on one paper.
  * A record's OWN identifiers are the one its provider issues for it, those that are the same work by construction
    (arXiv's own DOI of an arXiv id), and the one it was requested by (CollectedPaperRecord.requested_identifier). A
    record always joins the paper that holds one of them as its own: seeing the same record again is never a
    question.
  * A CLAIMED identifier is a link a record states about another identifier (CollectedPaperRecord.linked_identifiers:
    the DOI an arXiv author types, the ids an OpenAlex work lists). What a claim is worth depends on the record's
    provider (paperwatch.core.work_identity.claim_standing), and the alias keeps it (`link_kind`):
      - `linked`: stated by the provider's own clustering (OpenAlex, Semantic Scholar). It confirms the link;
      - `library`: stated by the user's library (Zotero, CSL JSON, the demo corpus);
      - `claimed`: typed by a submitter (an arXiv record's DOI), or by any other provider. It confirms nothing.
  * A record joins the paper that holds one of its own identifiers as `own`, `linked` or `library` (the provider's
    clustering or the user named it). An own identifier another paper merely `claimed` (or holds `disputed`) is
    taken over by the record's paper.
  * A record's claim joins the paper holding the identifier only when both sides are trusted: the claim is `linked`
    or `library`, and the paper holds the identifier as `own`, `linked` or `library`. A submitter's claim never
    joins, however closely title and authors agree: title, authors and DOI of any paper are public, so metadata
    agreement confirms nothing. A claim that does not join changes nothing about the other paper (no alias, no
    edition, no notice); the two stay separate, each read and reported under its own identifier, and the pair is
    recorded as a possible match (storage/possible_matches.py) that `status` lists and `resolve` decides.
  * A claimed identifier that no paper holds yet is kept as an alias of the record's paper with the claim's kind. A
    stronger claim of another paper takes it over (a `linked` claim beats `library`, both beat `claimed`); when
    records of two papers merely claim it, the alias becomes `disputed`: it stays where it is, but an identifier the
    user names (an example paper) no longer resolves through it.
  * If one record's identifiers point at two different papers, nothing is merged: the record joins the paper owning
    its own id; when only its claims point at them, it joins neither. Each pair is flagged as a possible match.
  * Each distinct published version (arXiv v1, v2, a journal version) is an edition holding its own text snapshot and
    the identifiers its record stated. Edition rows are never rewritten, except that a title-only edition may receive
    its abstract later, and that a withdrawal marks it.
  * A second sighting never rewrites the paper's title (a changed title must not trigger another reading); it only
    adds aliases, editions and discovery routes, and advances the latest-revision date and version.
  * Withdrawals: an arXiv withdrawal marks the editions of that arXiv submission withdrawn, so they are no longer read
    or fetched; it marks the whole paper withdrawn (paper_withdrawals) only when no other edition stands, i.e. none
    that is not merely a record of the withdrawn submission. A publisher's retraction marks the paper.
First publication, latest revision, and local discovery time are stored independently. A coarse first-publication
date ("2018-06") may later be sharpened by a finer one that agrees with it ("2018-06-15"), never contradicted.
Each discovery route also keeps what it reported (announcement kind, publication date), and its latest citation
count per counting provider in paper_citation_counts.

Two entry points:
  * record_collected_paper(connection, record): one record in its own transaction (fixtures, seeds).
  * prepare_catalog_record(record) outside any transaction, then record_prepared_paper_in_transaction(...) inside
    the caller's transaction, so a whole search page and its checkpoint commit together.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, fields

from paperwatch.core.clock import utc_now_timestamp
from paperwatch.core.errors import SourceInputError
from paperwatch.core.identifiers import EDITION_ID_PREFIX, PAPER_ID_PREFIX, new_internal_id
from paperwatch.core.paper_records import (
    ANNOUNCEMENT_KINDS,
    WITHDRAWAL_NOTICE_WITHDRAWN,
    WITHDRAWAL_NOTICES,
    CollectedPaperRecord,
)
from paperwatch.core.publication_dates import is_more_precise_refinement
from paperwatch.core.scholarly_identifiers import (
    ARXIV_DATACITE_DOI_PREFIX,
    ARXIV_SCHEME,
    DOI_SCHEME,
    NormalizedIdentifier,
    build_edition_key,
    identifiers_implied_by,
    normalize_identifier,
    parse_version_number,
    resolve_edition_version_label,
)
from paperwatch.core.text_normalization import build_title_match_key
from paperwatch.core.work_identity import ClaimStanding, claim_standing
from paperwatch.core.work_kinds import provider_precedence
from paperwatch.storage.database import write_transaction
from paperwatch.storage.possible_matches import (
    flag_papers_linked_by_one_record,
    flag_papers_with_same_title,
)

MAXIMUM_WITHDRAWAL_EVIDENCE_CHARACTERS = 300
ALIAS_LINK_OWN = "own"  # the paper's own identifier: a record's own id, or the id it was requested by
ALIAS_LINK_LINKED = "linked"  # stated by a provider's clustering of the work: a confirmed link
ALIAS_LINK_LIBRARY = "library"  # stated by the user's library
ALIAS_LINK_CLAIMED = "claimed"  # typed by a submitter (or another provider): confirms nothing
ALIAS_LINK_DISPUTED = "disputed"  # claimed by records of two papers, confirmed by neither
ALIAS_LINK_BY_CLAIM_STANDING = {
    ClaimStanding.CONFIRMING: ALIAS_LINK_LINKED,
    ClaimStanding.LIBRARY: ALIAS_LINK_LIBRARY,
    ClaimStanding.SUBMITTER: ALIAS_LINK_CLAIMED,
}
# How far a link is trusted: an own or linked identifier, or one the user's library states, joins records; a mere
# claim joins nothing. A stronger claim takes over an identifier another paper holds by a weaker one.
ALIAS_LINK_STRENGTH = {
    ALIAS_LINK_CLAIMED: 0,
    ALIAS_LINK_DISPUTED: 0,
    ALIAS_LINK_LIBRARY: 1,
    ALIAS_LINK_LINKED: 2,
    ALIAS_LINK_OWN: 3,
}
MINIMUM_TRUSTED_LINK_STRENGTH = ALIAS_LINK_STRENGTH[ALIAS_LINK_LIBRARY]


@dataclass(frozen=True)
class CatalogUpsertOutcome:
    paper_id: str
    edition_id: str
    was_newly_created: bool  # a new canonical paper
    was_new_edition: bool  # a version of this work we had not seen
    edition_received_abstract: bool  # a title-only edition now has its abstract (newly available text)
    possible_match_paper_ids: tuple[str, ...]  # flagged, NOT merged


@dataclass(frozen=True)
class PreparedCatalogRecord:
    """A record whose identifiers are already normalized and checked; applying it cannot fail on malformed input."""

    collected_record: CollectedPaperRecord
    primary_identifier: NormalizedIdentifier
    version_label: str | None
    edition_key: str
    work_identifiers: tuple[NormalizedIdentifier, ...]  # own identifiers first, then claimed ones
    own_identifiers: tuple[NormalizedIdentifier, ...] = ()
    claimed_identifiers: tuple[NormalizedIdentifier, ...] = ()


def prepare_catalog_record(collected_record: CollectedPaperRecord) -> PreparedCatalogRecord:
    """Normalize and check a record without touching the database. Raises SourceInputError naming the problem."""
    if collected_record.announcement_kind is not None and collected_record.announcement_kind not in ANNOUNCEMENT_KINDS:
        raise SourceInputError(f"unknown announcement kind {collected_record.announcement_kind!r}")
    if collected_record.withdrawal_notice is not None and collected_record.withdrawal_notice not in WITHDRAWAL_NOTICES:
        raise SourceInputError(f"unknown withdrawal notice {collected_record.withdrawal_notice!r}")
    primary_identifier = normalize_identifier(collected_record.provider, collected_record.provider_paper_id)
    version_label = resolve_edition_version_label(primary_identifier, collected_record.source_version)
    own_identifiers = _version_free_identifiers_of(
        [primary_identifier]
        + (
            [normalize_identifier(*collected_record.requested_identifier)]
            if collected_record.requested_identifier is not None
            else []
        )
    )
    claimed_identifiers = [
        identifier
        for identifier in _version_free_identifiers_of(
            [normalize_identifier(linked.scheme, linked.value) for linked in collected_record.linked_identifiers]
        )
        if identifier not in own_identifiers
    ]
    return PreparedCatalogRecord(
        collected_record=collected_record,
        primary_identifier=primary_identifier,
        version_label=version_label,
        edition_key=build_edition_key(primary_identifier, version_label),
        work_identifiers=tuple(own_identifiers + claimed_identifiers),
        own_identifiers=tuple(own_identifiers),
        claimed_identifiers=tuple(claimed_identifiers),
    )


def would_create_new_paper(connection: sqlite3.Connection, prepared_record: PreparedCatalogRecord) -> bool:
    """True if recording the record would add a canonical paper: no paper holds one of its own identifiers as its own
    or as a confirmed link, and none of its claims joins the paper that holds it (module docstring)."""
    return _resolve_record_identity(connection, prepared_record).paper_id is None


def find_paper_id_by_confirmed_identifier(
    connection: sqlite3.Connection, identifier: NormalizedIdentifier
) -> str | None:
    """The paper holding the identifier as its own, as a link a provider's clustering stated, or as one the user's
    library stated; None when nobody holds it or a paper merely claims it."""
    alias_row = connection.execute(
        "SELECT paper_id FROM paper_aliases WHERE provider = ? AND provider_paper_id = ? AND link_kind IN (?, ?, ?)",
        (identifier.scheme, identifier.value, ALIAS_LINK_OWN, ALIAS_LINK_LINKED, ALIAS_LINK_LIBRARY),
    ).fetchone()
    return alias_row["paper_id"] if alias_row else None


def record_collected_paper(
    connection: sqlite3.Connection,
    collected_record: CollectedPaperRecord,
) -> CatalogUpsertOutcome:
    """Resolve the record to one canonical paper and record its identifiers, edition and discovery route.

    Normalization happens before the transaction, so a malformed identifier fails without touching the database.
    """
    prepared_record = prepare_catalog_record(collected_record)
    with write_transaction(connection):
        return record_prepared_paper_in_transaction(connection, prepared_record)


def record_prepared_paper_in_transaction(
    connection: sqlite3.Connection,
    prepared_record: PreparedCatalogRecord,
) -> CatalogUpsertOutcome:
    """The catalog write of one prepared record. Call inside the caller's write transaction."""
    collected_record = prepared_record.collected_record
    version_label, edition_key = prepared_record.version_label, prepared_record.edition_key
    now_timestamp = utc_now_timestamp()

    resolution = _resolve_record_identity(connection, prepared_record)
    possible_match_paper_ids: list[str] = []

    if resolution.paper_id is None:
        paper_id = _insert_new_paper(connection, collected_record, version_label, now_timestamp)
        was_newly_created = True
        possible_match_paper_ids += flag_papers_with_same_title(
            connection,
            new_paper_id=paper_id,
            title_match_key=build_title_match_key(collected_record.title),
            author_names=collected_record.authors,
        )
    else:
        paper_id = resolution.paper_id
        was_newly_created = False
    for linked_paper_id in resolution.linked_paper_ids:
        if linked_paper_id == paper_id or linked_paper_id in possible_match_paper_ids:
            continue
        flag_papers_linked_by_one_record(
            connection,
            paper_id,
            linked_paper_id,
            {
                "record": edition_key,
                "route": collected_record.discovery_route,
                "linking_identifiers": sorted(
                    identifier.scheme_and_value
                    for identifier, alias in resolution.alias_by_identifier.items()
                    if alias.paper_id == linked_paper_id
                ),
            },
        )
        possible_match_paper_ids.append(linked_paper_id)

    _record_aliases(connection, paper_id, prepared_record, resolution, now_timestamp)

    edition_id, was_new_edition, edition_received_abstract = _record_edition(
        connection, paper_id, edition_key, version_label, prepared_record, now_timestamp
    )
    if not was_newly_created:
        _advance_paper_from_new_sighting(
            connection,
            paper_id,
            collected_record,
            version_label,
            edition_received_abstract or was_new_edition,
            now_timestamp,
        )
    connection.execute(
        """INSERT OR IGNORE INTO paper_discoveries (paper_id, route, discovered_at, announcement_kind,
               reported_publication_date, reported_rank) VALUES (?, ?, ?, ?, ?, ?)""",
        (
            paper_id,
            collected_record.discovery_route,
            now_timestamp,
            collected_record.announcement_kind,
            collected_record.first_published_date,
            collected_record.provider_rank,
        ),
    )
    if collected_record.citation_count is not None:
        _record_citation_count(connection, paper_id, collected_record, now_timestamp)
    _record_work_kind(connection, paper_id, collected_record)
    if collected_record.withdrawal_notice:
        _record_withdrawal_notice(connection, paper_id, prepared_record, now_timestamp)

    return CatalogUpsertOutcome(
        paper_id=paper_id,
        edition_id=edition_id,
        was_newly_created=was_newly_created,
        was_new_edition=was_new_edition,
        edition_received_abstract=edition_received_abstract,
        possible_match_paper_ids=tuple(possible_match_paper_ids),
    )


def _record_work_kind(connection: sqlite3.Connection, paper_id: str, collected_record: CollectedPaperRecord) -> None:
    """Store the work type and language the record states: fill an unknown value, and replace a known one only with a
    value from a more authoritative provider (paperwatch.core.work_kinds.WORK_KIND_PROVIDER_PRECEDENCE)."""
    rank = provider_precedence(collected_record.provider)
    for column, value in (("work_type", collected_record.work_type), ("language", collected_record.language)):
        if value is None:
            continue
        current = connection.execute(
            f"SELECT {column}, {column}_provider FROM papers WHERE paper_id = ?",  # noqa: S608  # column names from code
            (paper_id,),
        ).fetchone()
        if current[0] is not None and (current[0] == value or provider_precedence(current[1]) >= rank):
            continue
        connection.execute(
            f"UPDATE papers SET {column} = ?, {column}_provider = ? WHERE paper_id = ?",  # noqa: S608  # code names
            (value, collected_record.provider, paper_id),
        )


# --------------------------------------------------------------------------------------------------------------------
# Read helpers
# --------------------------------------------------------------------------------------------------------------------


def set_paper_status(connection: sqlite3.Connection, paper_id: str, new_status: str) -> None:
    connection.execute(
        "UPDATE papers SET status = ?, updated_at = ? WHERE paper_id = ?", (new_status, utc_now_timestamp(), paper_id)
    )


@dataclass(frozen=True)
class StoredPaper:
    """One row of `papers`: the catalog's merged view of a work."""

    paper_id: str
    title: str
    title_match_key: str
    authors_json: str
    abstract: str | None
    first_published_date: str | None
    latest_revision_date: str | None
    source_version: str | None
    origin_route: str
    discovered_at: str
    status: str
    updated_at: str
    work_type: str | None = None  # as a provider stated it (paperwatch.core.work_kinds); None: unknown
    work_type_provider: str | None = None
    language: str | None = None
    language_provider: str | None = None


@dataclass(frozen=True)
class StoredEdition:
    """One row of `paper_editions`: one published version of a work, as its provider described it."""

    edition_id: str
    paper_id: str
    edition_key: str
    version_label: str | None
    version_number: int | None
    title: str
    authors_json: str
    abstract: str | None
    published_date: str | None
    announcement_kind: str | None
    first_seen_route: str
    first_seen_at: str
    abstract_added_at: str | None


STORED_PAPER_COLUMNS = ", ".join(field.name for field in fields(StoredPaper))
STORED_EDITION_COLUMNS = ", ".join(field.name for field in fields(StoredEdition))


def stored_edition_from_row(edition_row: sqlite3.Row) -> StoredEdition:
    """The record of a row selected with STORED_EDITION_COLUMNS (other stores select editions in their own order)."""
    return StoredEdition(*edition_row)


def load_paper(connection: sqlite3.Connection, paper_id: str) -> StoredPaper:
    paper_row = connection.execute(
        f"SELECT {STORED_PAPER_COLUMNS} FROM papers WHERE paper_id = ?",  # noqa: S608  # column names from code
        (paper_id,),
    ).fetchone()
    if paper_row is None:
        raise LookupError(f"paper {paper_id} not found")
    return StoredPaper(*paper_row)


def load_edition(connection: sqlite3.Connection, edition_id: str) -> StoredEdition:
    edition_row = connection.execute(
        f"SELECT {STORED_EDITION_COLUMNS} FROM paper_editions WHERE edition_id = ?",  # noqa: S608  # column names from code
        (edition_id,),
    ).fetchone()
    if edition_row is None:
        raise LookupError(f"edition {edition_id} not found")
    return stored_edition_from_row(edition_row)


def load_paper_aliases(connection: sqlite3.Connection, paper_id: str) -> list[tuple[str, str]]:
    return [
        (row["provider"], row["provider_paper_id"])
        for row in connection.execute(
            "SELECT provider, provider_paper_id FROM paper_aliases WHERE paper_id = ? ORDER BY provider, provider_paper_id",
            (paper_id,),
        )
    ]


def load_discovery_routes(connection: sqlite3.Connection, paper_id: str) -> tuple[str, ...]:
    """Every discovery route that found the paper."""
    return tuple(
        str(row["route"])
        for row in connection.execute("SELECT route FROM paper_discoveries WHERE paper_id = ?", (paper_id,))
    )


def find_paper_id_by_identifier(connection: sqlite3.Connection, identifier: NormalizedIdentifier) -> str | None:
    """The paper holding the identifier, as its own or as a claim (module docstring)."""
    alias_row = connection.execute(
        "SELECT paper_id FROM paper_aliases WHERE provider = ? AND provider_paper_id = ?",
        (identifier.scheme, identifier.value),
    ).fetchone()
    return alias_row["paper_id"] if alias_row else None


def find_paper_id_by_undisputed_identifier(
    connection: sqlite3.Connection, identifier: NormalizedIdentifier
) -> str | None:
    """The paper holding the identifier as its own or as an undisputed claim; None while it is unknown or disputed.
    For identifiers the user names (example papers): when records of two papers merely claim the same identifier,
    neither is taken for it."""
    alias_row = connection.execute(
        "SELECT paper_id FROM paper_aliases WHERE provider = ? AND provider_paper_id = ? AND link_kind != ?",
        (identifier.scheme, identifier.value, ALIAS_LINK_DISPUTED),
    ).fetchone()
    return alias_row["paper_id"] if alias_row else None


# --------------------------------------------------------------------------------------------------------------------
# Steps of record_collected_paper
# --------------------------------------------------------------------------------------------------------------------


def _version_free_identifiers_of(stated_identifiers: list[NormalizedIdentifier]) -> list[NormalizedIdentifier]:
    """Each identifier and those that are the same work by construction, version-free, de-duplicated, in order."""
    work_identifiers: list[NormalizedIdentifier] = []
    for stated_identifier in stated_identifiers:
        for work_identifier in (stated_identifier, *identifiers_implied_by(stated_identifier)):
            version_free_identifier = work_identifier.without_version()
            if version_free_identifier not in work_identifiers:
                work_identifiers.append(version_free_identifier)
    return work_identifiers


@dataclass(frozen=True)
class _StoredAlias:
    paper_id: str
    link_kind: str


@dataclass(frozen=True)
class _IdentityResolution:
    """Where a record belongs, decided from the database without writing (`_resolve_record_identity`)."""

    paper_id: str | None  # None: a new paper
    alias_by_identifier: dict[NormalizedIdentifier, _StoredAlias]  # the record's identifiers that are catalogued
    linked_paper_ids: tuple[str, ...]  # other papers its identifiers point at: flagged as possible matches
    taken_over_identifiers: tuple[NormalizedIdentifier, ...]  # own ids that another paper only claimed
    disputed_identifiers: tuple[NormalizedIdentifier, ...] = ()  # claims of another paper this one makes too, unjoined
    taken_over_claims: tuple[
        NormalizedIdentifier, ...
    ] = ()  # submitter claims of another paper a confirming claim moves


def _look_up_aliases(
    connection: sqlite3.Connection, identifiers: tuple[NormalizedIdentifier, ...]
) -> dict[NormalizedIdentifier, _StoredAlias]:
    alias_by_identifier: dict[NormalizedIdentifier, _StoredAlias] = {}
    for identifier in identifiers:
        alias_row = connection.execute(
            "SELECT paper_id, link_kind FROM paper_aliases WHERE provider = ? AND provider_paper_id = ?",
            (identifier.scheme, identifier.value),
        ).fetchone()
        if alias_row is not None:
            alias_by_identifier[identifier] = _StoredAlias(alias_row["paper_id"], alias_row["link_kind"])
    return alias_by_identifier


def _resolve_record_identity(
    connection: sqlite3.Connection, prepared_record: PreparedCatalogRecord
) -> _IdentityResolution:
    """Apply the identity rules of the module docstring. Reads only."""
    claim_strength = ALIAS_LINK_STRENGTH[
        ALIAS_LINK_BY_CLAIM_STANDING[claim_standing(prepared_record.collected_record.provider)]
    ]
    alias_by_identifier = _look_up_aliases(connection, prepared_record.work_identifiers)

    owning_paper_ids: list[str] = []  # papers that hold one of the record's own identifiers as a trusted link
    linked_paper_ids: list[str] = []
    taken_over_identifiers: list[NormalizedIdentifier] = []
    for identifier in prepared_record.own_identifiers:
        alias = alias_by_identifier.get(identifier)
        if alias is None:
            continue
        if ALIAS_LINK_STRENGTH[alias.link_kind] >= MINIMUM_TRUSTED_LINK_STRENGTH:
            owning_paper_ids.append(alias.paper_id)
        else:
            taken_over_identifiers.append(identifier)
            linked_paper_ids.append(alias.paper_id)
    owning_paper_ids = list(dict.fromkeys(owning_paper_ids))

    claimed_aliases = [
        alias_by_identifier[identifier]
        for identifier in prepared_record.claimed_identifiers
        if identifier in alias_by_identifier
    ]
    if owning_paper_ids:
        primary_alias = alias_by_identifier.get(prepared_record.primary_identifier.without_version())
        paper_id: str | None = (
            primary_alias.paper_id
            if primary_alias is not None and primary_alias.paper_id in owning_paper_ids
            else _earliest_catalogued(connection, owning_paper_ids)
        )
    else:
        joined_paper_ids = list(
            dict.fromkeys(
                alias.paper_id
                for alias in claimed_aliases
                if claim_strength >= MINIMUM_TRUSTED_LINK_STRENGTH
                and ALIAS_LINK_STRENGTH[alias.link_kind] >= MINIMUM_TRUSTED_LINK_STRENGTH
            )
        )
        # Claims that would join two different papers contradict each other: the record joins neither.
        paper_id = joined_paper_ids[0] if len(joined_paper_ids) == 1 else None
    linked_paper_ids += owning_paper_ids + [alias.paper_id for alias in claimed_aliases]
    # Of the claims held by another paper, a stronger claim takes the identifier over, two claims nobody trusts
    # dispute it, and a trusted holder keeps it.
    taken_over_claims: list[NormalizedIdentifier] = []
    disputed_identifiers: list[NormalizedIdentifier] = []
    for identifier in prepared_record.claimed_identifiers:
        alias = alias_by_identifier.get(identifier)
        if alias is None or alias.paper_id == paper_id:
            continue
        held_strength = ALIAS_LINK_STRENGTH[alias.link_kind]
        if claim_strength > held_strength:
            taken_over_claims.append(identifier)
        elif held_strength < MINIMUM_TRUSTED_LINK_STRENGTH:
            disputed_identifiers.append(identifier)
    return _IdentityResolution(
        paper_id=paper_id,
        alias_by_identifier=alias_by_identifier,
        linked_paper_ids=tuple(dict.fromkeys(other for other in linked_paper_ids if other != paper_id)),
        taken_over_identifiers=tuple(taken_over_identifiers),
        disputed_identifiers=tuple(disputed_identifiers),
        taken_over_claims=tuple(taken_over_claims),
    )


def _earliest_catalogued(connection: sqlite3.Connection, paper_ids: list[str]) -> str:
    """The earliest catalogued of the papers (discovery time, then insertion order, so the choice is deterministic
    even within one second)."""
    if len(paper_ids) == 1:
        return paper_ids[0]
    placeholders = ",".join("?" * len(paper_ids))
    return str(
        connection.execute(
            f"SELECT paper_id FROM papers WHERE paper_id IN ({placeholders}) ORDER BY discovered_at, rowid LIMIT 1",  # noqa: S608  # only ? placeholders are interpolated
            paper_ids,
        ).fetchone()["paper_id"]
    )


def _record_aliases(
    connection: sqlite3.Connection,
    paper_id: str,
    prepared_record: PreparedCatalogRecord,
    resolution: _IdentityResolution,
    now_timestamp: str,
) -> None:
    """Own identifiers become the paper's own (taking over another paper's mere claim, confirming the paper's own
    claim). Claimed identifiers that no paper holds become aliases with the kind of the claim's standing; a claim of
    this paper's own alias is strengthened (a submitter's claim confirmed by a provider's clustering becomes
    `linked`); a confirming claim takes over another paper's unconfirmed claim. An own or linked alias of another
    paper is never moved."""
    route = prepared_record.collected_record.discovery_route
    claim_link_kind = ALIAS_LINK_BY_CLAIM_STANDING[claim_standing(prepared_record.collected_record.provider)]
    for identifier in prepared_record.own_identifiers:
        alias = resolution.alias_by_identifier.get(identifier)
        if alias is None:
            _insert_alias(connection, identifier, paper_id, ALIAS_LINK_OWN, route, now_timestamp)
        elif identifier in resolution.taken_over_identifiers or (
            alias.paper_id == paper_id and alias.link_kind != ALIAS_LINK_OWN
        ):
            _move_alias(connection, identifier, paper_id, ALIAS_LINK_OWN, route)
    for identifier in prepared_record.claimed_identifiers:
        alias = resolution.alias_by_identifier.get(identifier)
        if alias is None:
            _insert_alias(connection, identifier, paper_id, claim_link_kind, route, now_timestamp)
        elif identifier in resolution.taken_over_claims or (
            alias.paper_id == paper_id
            and alias.link_kind != ALIAS_LINK_OWN
            and ALIAS_LINK_STRENGTH[claim_link_kind] > ALIAS_LINK_STRENGTH[alias.link_kind]
        ):
            _move_alias(connection, identifier, paper_id, claim_link_kind, route)
    for identifier in resolution.disputed_identifiers:
        connection.execute(
            "UPDATE paper_aliases SET link_kind = ? WHERE provider = ? AND provider_paper_id = ?",
            (ALIAS_LINK_DISPUTED, identifier.scheme, identifier.value),
        )


def _move_alias(
    connection: sqlite3.Connection, identifier: NormalizedIdentifier, paper_id: str, link_kind: str, route: str
) -> None:
    connection.execute(
        """UPDATE paper_aliases SET paper_id = ?, link_kind = ?, asserted_by_route = ?
           WHERE provider = ? AND provider_paper_id = ?""",
        (paper_id, link_kind, route, identifier.scheme, identifier.value),
    )


def _insert_alias(
    connection: sqlite3.Connection,
    identifier: NormalizedIdentifier,
    paper_id: str,
    link_kind: str,
    route: str,
    now_timestamp: str,
) -> None:
    connection.execute(
        """INSERT OR IGNORE INTO paper_aliases (provider, provider_paper_id, paper_id, asserted_by_route,
               first_seen_at, link_kind) VALUES (?, ?, ?, ?, ?, ?)""",
        (identifier.scheme, identifier.value, paper_id, route, now_timestamp, link_kind),
    )


def _insert_new_paper(
    connection: sqlite3.Connection,
    collected_record: CollectedPaperRecord,
    version_label: str | None,
    now_timestamp: str,
) -> str:
    new_paper_id = new_internal_id(PAPER_ID_PREFIX)
    connection.execute(
        """INSERT INTO papers (paper_id, title, authors_json, abstract, first_published_date, latest_revision_date,
               source_version, origin_route, discovered_at, status, updated_at, title_match_key)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'waiting_input', ?, ?)""",
        (
            new_paper_id,
            collected_record.title,
            json.dumps(list(collected_record.authors), ensure_ascii=False),
            collected_record.abstract,
            collected_record.first_published_date,
            collected_record.latest_revision_date,
            version_label,
            collected_record.discovery_route,
            now_timestamp,
            now_timestamp,
            build_title_match_key(collected_record.title),
        ),
    )
    return new_paper_id


def _record_edition(
    connection: sqlite3.Connection,
    paper_id: str,
    edition_key: str,
    version_label: str | None,
    prepared_record: PreparedCatalogRecord,
    now_timestamp: str,
) -> tuple[str, bool, bool]:
    """Returns (edition_id, was_new_edition, edition_received_abstract)."""
    collected_record = prepared_record.collected_record
    existing_edition_row = connection.execute(
        "SELECT edition_id, abstract FROM paper_editions WHERE edition_key = ?", (edition_key,)
    ).fetchone()
    if existing_edition_row is not None:
        if existing_edition_row["abstract"] is None and collected_record.abstract:
            connection.execute(
                "UPDATE paper_editions SET abstract = ?, abstract_added_at = ? WHERE edition_id = ?",
                (collected_record.abstract, now_timestamp, existing_edition_row["edition_id"]),
            )
            return existing_edition_row["edition_id"], False, True
        return existing_edition_row["edition_id"], False, False

    new_edition_id = new_internal_id(EDITION_ID_PREFIX)
    connection.execute(
        """INSERT INTO paper_editions (edition_id, paper_id, edition_key, version_label, version_number, title,
               authors_json, abstract, published_date, first_seen_route, first_seen_at, announcement_kind,
               stated_identifiers_json)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            new_edition_id,
            paper_id,
            edition_key,
            version_label,
            parse_version_number(version_label),
            collected_record.title,
            json.dumps(list(collected_record.authors), ensure_ascii=False),
            collected_record.abstract,
            collected_record.latest_revision_date or collected_record.first_published_date,
            collected_record.discovery_route,
            now_timestamp,
            collected_record.announcement_kind,
            json.dumps([identifier.scheme_and_value for identifier in prepared_record.work_identifiers]),
        ),
    )
    return new_edition_id, True, False


def _advance_paper_from_new_sighting(
    connection: sqlite3.Connection,
    paper_id: str,
    collected_record: CollectedPaperRecord,
    version_label: str | None,
    sighting_added_text: bool,
    now_timestamp: str,
) -> None:
    """Fill gaps and move the latest revision forward. The title and origin route are never rewritten."""
    paper_row = load_paper(connection, paper_id)
    column_updates: dict[str, str | None] = {}
    if paper_row.abstract is None and collected_record.abstract and sighting_added_text:
        column_updates["abstract"] = collected_record.abstract  # display copy; readings use edition snapshots
    if (paper_row.first_published_date is None and collected_record.first_published_date) or is_more_precise_refinement(
        paper_row.first_published_date, collected_record.first_published_date
    ):
        column_updates["first_published_date"] = collected_record.first_published_date
    if collected_record.latest_revision_date and (
        paper_row.latest_revision_date is None or collected_record.latest_revision_date > paper_row.latest_revision_date
    ):
        column_updates["latest_revision_date"] = collected_record.latest_revision_date
    new_version_number = parse_version_number(version_label)
    if new_version_number is not None and new_version_number > (parse_version_number(paper_row.source_version) or 0):
        column_updates["source_version"] = version_label
    if column_updates:
        assignments = ", ".join(f"{column_name} = ?" for column_name in column_updates)
        connection.execute(
            f"UPDATE papers SET {assignments}, updated_at = ? WHERE paper_id = ?",  # noqa: S608  # column names come from code; values are bound
            (*column_updates.values(), now_timestamp, paper_id),
        )


def _record_citation_count(
    connection: sqlite3.Connection, paper_id: str, collected_record: CollectedPaperRecord, now_timestamp: str
) -> None:
    """Keep the provider's latest count (counts grow, and a provider may also correct one downwards)."""
    citation_count = collected_record.citation_count
    if citation_count is None or isinstance(citation_count, bool) or citation_count < 0:
        return
    connection.execute(
        """INSERT INTO paper_citation_counts (paper_id, counted_by, citation_count, reported_route, reported_at)
           VALUES (?, ?, ?, ?, ?)
           ON CONFLICT(paper_id, counted_by) DO UPDATE SET citation_count = excluded.citation_count,
               reported_route = excluded.reported_route, reported_at = excluded.reported_at""",
        (paper_id, collected_record.provider, citation_count, collected_record.discovery_route, now_timestamp),
    )


def load_citation_counts(connection: sqlite3.Connection, paper_id: str) -> dict[str, int]:
    """The latest citation count of the paper per counting provider, e.g. {'openalex': 1860}."""
    return {
        row["counted_by"]: row["citation_count"]
        for row in connection.execute(
            "SELECT counted_by, citation_count FROM paper_citation_counts WHERE paper_id = ? ORDER BY counted_by",
            (paper_id,),
        )
    }


def _record_withdrawal_notice(
    connection: sqlite3.Connection, paper_id: str, prepared_record: PreparedCatalogRecord, now_timestamp: str
) -> None:
    """A retraction marks the paper. An arXiv withdrawal marks the editions of the withdrawn submission, and the paper
    only when no other edition stands. The FIRST report of a paper's withdrawal is kept; later sightings never erase
    it."""
    collected_record = prepared_record.collected_record
    if collected_record.withdrawal_notice == WITHDRAWAL_NOTICE_WITHDRAWN:
        submission_key = prepared_record.primary_identifier.without_version().scheme_and_value
        connection.execute(
            """UPDATE paper_editions SET withdrawn_at = ?
               WHERE paper_id = ? AND withdrawn_at IS NULL AND (edition_key = ? OR edition_key LIKE ? ESCAPE '\\')""",
            (now_timestamp, paper_id, submission_key, _escape_like(submission_key) + "@%"),
        )
        if _paper_has_a_standing_edition(connection, paper_id):
            return
    evidence_text = (collected_record.withdrawal_evidence or "")[:MAXIMUM_WITHDRAWAL_EVIDENCE_CHARACTERS] or None
    connection.execute(
        """INSERT OR IGNORE INTO paper_withdrawals (paper_id, notice_kind, reported_by_route, evidence, detected_at)
           VALUES (?, ?, ?, ?, ?)""",
        (paper_id, collected_record.withdrawal_notice, collected_record.discovery_route, evidence_text, now_timestamp),
    )


def _escape_like(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _paper_has_a_standing_edition(connection: sqlite3.Connection, paper_id: str) -> bool:
    """True if an edition of the paper is not withdrawn and is not merely a record of a withdrawn submission: it
    names none of the withdrawn submissions' identifiers, or it names a DOI of its own (a published version)."""
    edition_rows = connection.execute(
        "SELECT edition_key, stated_identifiers_json, withdrawn_at FROM paper_editions WHERE paper_id = ?", (paper_id,)
    ).fetchall()
    withdrawn_identifiers: set[str] = set()
    for edition_row in edition_rows:
        if edition_row["withdrawn_at"] is not None:
            withdrawn_identifiers.add(edition_row["edition_key"].split("@", 1)[0])
            withdrawn_identifiers.update(json.loads(edition_row["stated_identifiers_json"])[:1])
    withdrawn_identifiers |= {
        implied.scheme_and_value
        for scheme_and_value in list(withdrawn_identifiers)
        for implied in _implied_by_scheme_and_value(scheme_and_value)
    }
    for edition_row in edition_rows:
        if edition_row["withdrawn_at"] is not None:
            continue
        stated_identifiers = set(json.loads(edition_row["stated_identifiers_json"]))
        names_withdrawn_submission = bool(stated_identifiers & withdrawn_identifiers)
        names_own_doi = any(
            identifier.startswith(f"{DOI_SCHEME}:") and identifier not in withdrawn_identifiers
            for identifier in stated_identifiers
        )
        if not names_withdrawn_submission or names_own_doi:
            return True
    return False


def _implied_by_scheme_and_value(scheme_and_value: str) -> tuple[NormalizedIdentifier, ...]:
    """The identifiers that are the same work as 'scheme:value' by construction, both directions for arXiv."""
    scheme, _, value = scheme_and_value.partition(":")
    try:
        identifier = normalize_identifier(scheme, value)
    except SourceInputError:
        return ()
    implied = list(identifiers_implied_by(identifier))
    if identifier.scheme == ARXIV_SCHEME:
        try:
            implied.append(normalize_identifier(DOI_SCHEME, f"{ARXIV_DATACITE_DOI_PREFIX}{identifier.value}"))
        except SourceInputError:
            pass
    return tuple(implied)


def is_paper_withdrawn(connection: sqlite3.Connection, paper_id: str) -> bool:
    return connection.execute("SELECT 1 FROM paper_withdrawals WHERE paper_id = ?", (paper_id,)).fetchone() is not None


def paper_exists(connection: sqlite3.Connection, paper_id: str) -> bool:
    return connection.execute("SELECT 1 FROM papers WHERE paper_id = ?", (paper_id,)).fetchone() is not None
