"""Collector stage: fetch the outgoing references of reviewed papers. Runs inside `collect` only.

For each reviewed paper worth following (citation_hops.find_reviewed_papers_to_follow), at most
references.reference_fetches_per_run per run:
  1. Find its OpenAlex work: the reference list the core-references route stored while it was a candidate (no
     request), else a lookup by its own OpenAlex alias, else by its DOI, else by arXiv's DataCite DOI of its arXiv id. The returned record must link back to this paper through an identifier it already has; only then is
     the OpenAlex id added as an alias. The record is NOT stored as a new edition (that would change which abstract
     the paper is read from and could trigger a second reading).
  2. Store one citation edge per id in its `referenced_works` (provenance OPENALEX_REFERENCES_PROVENANCE), then look
     the cited works up in batches of 100 (get_works: every id must be such a stored edge) and catalog them under the
     route reference:<citing paper id>. They are then screened like every other candidate.
  3. "When the graph is incomplete": DOIs and arXiv ids in the paper's own bibliography that no edge covers yet are
     stored as pending bibliography identifiers and looked up (at most references.bibliography_lookups_per_paper).
     A provider record whose title matches the bibliography entry becomes a cited work and an edge (provenance
     BIBLIOGRAPHY_CONFIRMED_PROVENANCE); any other outcome stays stored locally as an unresolved reference.
  4. The fetch is recorded in reference_fetches, so a paper's references are fetched once.
A provider problem stops the stage for this run. When the gateway refused the request before sending it (a pause in
force, a used-up request budget), the paper stays queued for the next run and that does not count as one of its
attempts. When the paper's own request was sent and failed (an error status, a timeout), or the gateway refused the
paper itself, that counts, and a paper is given up after MAXIMUM_REFERENCE_FETCH_ATTEMPTS of those, so a paper whose
lookup always fails cannot stop the stage on every run.
"""

from __future__ import annotations

import dataclasses
import sqlite3
from dataclasses import dataclass

from paperwatch.config import MAXIMUM_REFERENCES_PER_LOOKUP_REQUEST, ReferenceSettings
from paperwatch.core.clock import utc_now_timestamp
from paperwatch.core.discovery_routes import openalex_lookup_route, reference_route
from paperwatch.core.errors import (
    PaperwatchError,
    ProviderUnavailable,
    SourceAccessDenied,
    SourceInputError,
    SourceRecordNotFound,
    SourceRequestBudgetExhausted,
)
from paperwatch.core.paper_records import CollectedPaperRecord, RawIdentifier
from paperwatch.core.plurals import count_noun
from paperwatch.core.scholarly_identifiers import (
    ARXIV_DATACITE_DOI_PREFIX,
    ARXIV_SCHEME,
    DOI_SCHEME,
    OPENALEX_SCHEME,
    NormalizedIdentifier,
)
from paperwatch.core.text_normalization import provider_title_matches_entry
from paperwatch.pipeline.collection_context import CollectionContext
from paperwatch.pipeline.discovery.bibliography_identifiers import find_bibliography_identifiers
from paperwatch.pipeline.discovery.citation_hops import ReviewedPaperToFollow, find_reviewed_papers_to_follow
from paperwatch.pipeline.fulltext.paper_text import (
    ExtractedTextSettings,
    bibliography_passages,
    load_extracted_text_passages,
)
from paperwatch.pipeline.page_ingestion import ingest_records_with_checkpoints
from paperwatch.providers.arxiv_atom import parse_api_search_page
from paperwatch.providers.openalex_works import ParsedSingleWork, parse_single_work, parse_works_page
from paperwatch.providers.provider_pauses import counts_against_the_record, describe_stop_by_provider_problem
from paperwatch.storage.catalog import (
    find_paper_id_by_confirmed_identifier,
    find_paper_id_by_identifier,
    load_paper_aliases,
    prepare_catalog_record,
)
from paperwatch.storage.core_references import (
    FETCH_STATUS_FETCHED as REFERENCE_LIST_FETCHED,
)
from paperwatch.storage.core_references import (
    REFERENCE_LIST_PROVENANCE,
    load_stored_reference_list,
)
from paperwatch.storage.database import write_transaction
from paperwatch.storage.discovery_references import (
    PendingBibliographyIdentifier,
    ReferenceFetchRecord,
    count_catalogued_references,
    has_citation_edge_to_identifier,
    load_pending_bibliography_identifiers,
    record_openalex_alias_if_new,
    record_pending_bibliography_identifier,
    record_reference_fetch,
    settle_bibliography_identifier,
)
from paperwatch.storage.research_graph import record_citation_edge, resolve_citation_edges

OPENALEX_REFERENCES_PROVENANCE = REFERENCE_LIST_PROVENANCE  # also the provenance of stored reference lists
BIBLIOGRAPHY_CONFIRMED_PROVENANCE = "bibliography:confirmed_by_provider"
FETCH_STATUS_FETCHED = "fetched"
FETCH_STATUS_NO_PROVIDER_RECORD = "no_provider_record"
FETCH_STATUS_BLOCKED = "blocked"
MAXIMUM_STORED_ERROR_CHARACTERS = 300


@dataclass
class ReferenceFetchRunCounts:
    papers_fetched: int = 0
    papers_without_provider_record: int = 0
    papers_blocked: int = 0
    referenced_ids: int = 0
    newly_catalogued_works: int = 0
    bibliography_confirmed: int = 0
    bibliography_unresolved: int = 0
    stopped_reason: str | None = None

    def describe(self, considered_count: int) -> str:
        description = (
            f"References: {count_noun(considered_count, 'reviewed paper')} to follow; {self.papers_fetched} fetched "
            f"({count_noun(self.referenced_ids, 'cited id')}, {count_noun(self.newly_catalogued_works, 'work')} new to the "
            f"catalog), {self.papers_without_provider_record} without a provider record, "
            f"{self.papers_blocked} blocked; bibliography: {self.bibliography_confirmed} confirmed, "
            f"{self.bibliography_unresolved} unresolved"
        )
        return description + (f"; stopped: {self.stopped_reason}" if self.stopped_reason else "")


@dataclass(frozen=True)
class OneFetchOutcome:
    openalex_work_id: str | None
    referenced_id_count: int
    newly_catalogued_works: int
    bibliography_found: int
    bibliography_confirmed: int
    bibliography_unresolved: int


def fetch_references_of_reviewed_papers(
    context: CollectionContext, reference_settings: ReferenceSettings, bibliography_text: ExtractedTextSettings
) -> list[str]:
    """Fetch the references of the best reviewed papers not followed yet, and confirm the identifiers found in their
    bibliographies (read from their extracted text)."""
    if not reference_settings.follow_references:
        return ["References: not followed (references.follow_references = false)"]
    parents = find_reviewed_papers_to_follow(
        context.connection, reference_settings, reference_settings.reference_fetches_per_run
    )
    run_counts = ReferenceFetchRunCounts()
    for parent in parents:
        try:
            outcome = fetch_references_of_one_paper(context, reference_settings, bibliography_text, parent)
        except (ProviderUnavailable, SourceRequestBudgetExhausted) as provider_wide_problem:
            # Refused before sending (a pause, a used-up budget): the paper stays queued without using up one of its
            # attempts. Its own request sent and failed: one attempt, so a paper that always fails is given up.
            _record_fetch(
                context.connection,
                parent,
                FETCH_STATUS_BLOCKED,
                error=provider_wide_problem,
                counts_as_attempt=counts_against_the_record(provider_wide_problem),
            )
            run_counts.papers_blocked += 1
            run_counts.stopped_reason = (
                describe_stop_by_provider_problem(provider_wide_problem)
                if isinstance(provider_wide_problem, ProviderUnavailable)
                else f"[{provider_wide_problem.failed_component}] {provider_wide_problem}"
            )
            break
        except (SourceAccessDenied, SourceInputError) as paper_problem:
            _record_fetch(context.connection, parent, FETCH_STATUS_BLOCKED, error=paper_problem)
            run_counts.papers_blocked += 1
            continue
        final_status = (
            FETCH_STATUS_FETCHED
            if outcome.openalex_work_id or outcome.bibliography_found
            else FETCH_STATUS_NO_PROVIDER_RECORD
        )
        _record_fetch(context.connection, parent, final_status, outcome=outcome)
        if final_status == FETCH_STATUS_FETCHED:
            run_counts.papers_fetched += 1
        else:
            run_counts.papers_without_provider_record += 1
        run_counts.referenced_ids += outcome.referenced_id_count
        run_counts.newly_catalogued_works += outcome.newly_catalogued_works
        run_counts.bibliography_confirmed += outcome.bibliography_confirmed
        run_counts.bibliography_unresolved += outcome.bibliography_unresolved
    return [run_counts.describe(len(parents))]


def fetch_references_of_one_paper(
    context: CollectionContext,
    reference_settings: ReferenceSettings,
    bibliography_text: ExtractedTextSettings,
    parent: ReviewedPaperToFollow,
) -> OneFetchOutcome:
    stored_list = load_stored_reference_list(context.connection, parent.paper_id)
    openalex_work_id: str | None = None
    all_referenced_work_ids: tuple[str, ...] | None = None
    if stored_list is not None and stored_list.fetch_status == REFERENCE_LIST_FETCHED:
        # Stored by the core-references route while the paper was a candidate: no second fetch.
        openalex_work_id, all_referenced_work_ids = stored_list.openalex_work_id, stored_list.referenced_work_ids
    else:
        openalex_work = look_up_openalex_work_of_paper(context, parent.paper_id)
        if openalex_work is not None:
            all_referenced_work_ids = openalex_work.referenced_work_ids
            openalex_work_id = openalex_work.record.provider_paper_id if openalex_work.record else None
    referenced_work_ids: list[str] = []
    newly_catalogued_works = 0
    if all_referenced_work_ids is not None:
        referenced_work_ids = list(all_referenced_work_ids[: reference_settings.max_references_fetched_per_paper])
        with write_transaction(context.connection):
            for work_id in referenced_work_ids:
                record_citation_edge(
                    context.connection,
                    citing_paper_id=parent.paper_id,
                    cited_identifier=NormalizedIdentifier(OPENALEX_SCHEME, work_id),
                    provenance=OPENALEX_REFERENCES_PROVENANCE,
                )
        # A cited work that is one of the user's own papers is left out while seed lookups are off: the gateway
        # would refuse the whole lookup for it.
        lookup_ids = [
            provider_id
            for provider_id in (f"{OPENALEX_SCHEME}:{work_id}" for work_id in referenced_work_ids)
            if not context.gateway.withholds_users_own_identifier(provider_id)
        ]
        for batch_start in range(0, len(lookup_ids), MAXIMUM_REFERENCES_PER_LOOKUP_REQUEST):
            batch = lookup_ids[batch_start : batch_start + MAXIMUM_REFERENCES_PER_LOOKUP_REQUEST]
            provider_response = context.gateway.get_works(batch)
            parsed_page = parse_works_page(provider_response.body_bytes, reference_route(parent.paper_id))
            newly_catalogued_works += _catalog_cited_records(context, parsed_page.records)
    bibliography_counts = confirm_bibliography_identifiers(
        context, reference_settings, bibliography_text, parent.paper_id
    )
    with write_transaction(context.connection):
        resolve_citation_edges(context.connection)
    return OneFetchOutcome(
        openalex_work_id=openalex_work_id,
        referenced_id_count=len(referenced_work_ids),
        newly_catalogued_works=newly_catalogued_works,
        bibliography_found=bibliography_counts[0],
        bibliography_confirmed=bibliography_counts[1],
        bibliography_unresolved=bibliography_counts[2],
    )


# --------------------------------------------------------------------------------------------------------------------
# Step 1: the paper's own OpenAlex work
# --------------------------------------------------------------------------------------------------------------------


def openalex_lookup_identifiers(connection: sqlite3.Connection, paper_id: str) -> list[str]:
    """'scheme:value' ids to try, best first: the OpenAlex id, the DOIs, then arXiv's DataCite DOI of the arXiv id."""
    aliases = load_paper_aliases(connection, paper_id)
    lookup_ids = [f"{OPENALEX_SCHEME}:{value}" for scheme, value in aliases if scheme == OPENALEX_SCHEME]
    lookup_ids += [f"{DOI_SCHEME}:{value}" for scheme, value in aliases if scheme == DOI_SCHEME]
    lookup_ids += [
        f"{DOI_SCHEME}:{ARXIV_DATACITE_DOI_PREFIX}{value}" for scheme, value in aliases if scheme == ARXIV_SCHEME
    ]
    return list(dict.fromkeys(lookup_ids))


def look_up_openalex_work_of_paper(context: CollectionContext, paper_id: str) -> ParsedSingleWork | None:
    for lookup_id in openalex_lookup_identifiers(context.connection, paper_id):
        try:
            provider_response = context.gateway.get_work(lookup_id)
        except SourceRecordNotFound:
            continue
        parsed_work = parse_single_work(provider_response.body_bytes, openalex_lookup_route(paper_id))
        if parsed_work.record is not None and _record_belongs_to_paper(
            context.connection, parsed_work.record, paper_id
        ):
            _record_openalex_alias(context.connection, paper_id, parsed_work.record)
            return parsed_work
    return None


def _record_belongs_to_paper(connection: sqlite3.Connection, record: CollectedPaperRecord, paper_id: str) -> bool:
    """The OpenAlex record (a provider's clustering) links to this paper through an identifier the paper holds as its
    own or as a confirmed link, and its own OpenAlex id belongs to no other paper. An identifier the paper only
    claims (a DOI an arXiv submitter typed) never hands it another work's OpenAlex id; look-alike titles never count."""
    try:
        prepared_record = prepare_catalog_record(record)
    except SourceInputError:
        return False
    if find_paper_id_by_identifier(connection, prepared_record.primary_identifier) not in (None, paper_id):
        return False
    return any(
        find_paper_id_by_confirmed_identifier(connection, identifier) == paper_id
        for identifier in prepared_record.work_identifiers
    )


def _record_openalex_alias(connection: sqlite3.Connection, paper_id: str, record: CollectedPaperRecord) -> None:
    openalex_identifier = prepare_catalog_record(record).primary_identifier
    with write_transaction(connection):
        record_openalex_alias_if_new(connection, paper_id, openalex_identifier, record.discovery_route)


def _catalog_cited_records(context: CollectionContext, records: list[CollectedPaperRecord]) -> int:
    if not records:
        return 0
    page_result = ingest_records_with_checkpoints(
        context.connection,
        records,
        admission_limit=None,
        active_seed_paper_ids=context.active_seed_paper_ids,
        admission_filter=context.admission_filter,
        max_attempts_per_job=context.max_attempts_per_job,
    )
    return page_result.new_papers_admitted


# --------------------------------------------------------------------------------------------------------------------
# Step 3: identifiers in the paper's own bibliography
# --------------------------------------------------------------------------------------------------------------------


def confirm_bibliography_identifiers(
    context: CollectionContext,
    reference_settings: ReferenceSettings,
    bibliography_text: ExtractedTextSettings,
    citing_paper_id: str,
) -> tuple[int, int, int]:
    """Store new bibliography identifiers, then look up the pending ones. Returns (found, confirmed, unresolved)."""
    connection = context.connection
    passages = load_extracted_text_passages(connection, bibliography_text, citing_paper_id)
    found_identifiers = find_bibliography_identifiers(bibliography_passages(passages)) if passages else []
    uncovered_identifiers = [
        found
        for found in found_identifiers
        if not _is_covered_by_existing_edge(connection, citing_paper_id, found.identifier)
    ]
    with write_transaction(connection):
        for found in uncovered_identifiers:
            record_pending_bibliography_identifier(
                connection,
                citing_paper_id,
                found.identifier,
                passage_id=found.passage_id,
                entry_excerpt=found.stored_excerpt,
            )
    pending_identifiers = load_pending_bibliography_identifiers(
        connection, citing_paper_id, reference_settings.bibliography_lookups_per_paper
    )
    confirmed_count = unresolved_count = 0
    for pending in pending_identifiers:
        new_status = _confirm_one_bibliography_identifier(context, citing_paper_id, pending)
        confirmed_count += new_status == "confirmed"
        unresolved_count += new_status != "confirmed"
    return len(found_identifiers), confirmed_count, unresolved_count


def _is_covered_by_existing_edge(
    connection: sqlite3.Connection, citing_paper_id: str, identifier: NormalizedIdentifier
) -> bool:
    """The identifier is the citing paper itself, or already a cited work of an edge from it."""
    owner_paper_id = find_paper_id_by_identifier(connection, identifier)
    if owner_paper_id == citing_paper_id:
        return True
    return has_citation_edge_to_identifier(connection, citing_paper_id, identifier, owner_paper_id)


def _confirm_one_bibliography_identifier(
    context: CollectionContext, citing_paper_id: str, pending: PendingBibliographyIdentifier
) -> str:
    """Look the identifier up and compare the provider's title with the bibliography entry. Provider-wide problems
    propagate (the row stays pending and is retried on a later run)."""
    identifier = pending.identifier
    try:
        provider_response = context.gateway.get_work(identifier.scheme_and_value)
        provider_record = _parse_single_record(identifier, provider_response.body_bytes, citing_paper_id)
    except SourceRecordNotFound:
        provider_record = None
    except SourceRequestBudgetExhausted:
        raise
    except (SourceAccessDenied, SourceInputError):  # refused at dispatch, or a malformed provider record
        _settle_bibliography_identifier(context.connection, pending, "refused", None)
        return "refused"
    if provider_record is None:
        _settle_bibliography_identifier(context.connection, pending, "not_found", None)
        return "not_found"
    if not provider_title_matches_entry(provider_record.title, pending.entry_excerpt):
        _settle_bibliography_identifier(context.connection, pending, "mismatch", None)
        return "mismatch"
    # The provider answered for this identifier, so it is the record's own (storage/catalog.py).
    provider_record = dataclasses.replace(
        provider_record, requested_identifier=RawIdentifier(identifier.scheme, identifier.value)
    )
    _catalog_cited_records(context, [provider_record])
    with write_transaction(context.connection):
        record_citation_edge(
            context.connection,
            citing_paper_id=citing_paper_id,
            cited_identifier=identifier,
            provenance=BIBLIOGRAPHY_CONFIRMED_PROVENANCE,
        )
    _settle_bibliography_identifier(
        context.connection, pending, "confirmed", find_paper_id_by_identifier(context.connection, identifier)
    )
    return "confirmed"


def _parse_single_record(
    identifier: NormalizedIdentifier, body_bytes: bytes, citing_paper_id: str
) -> CollectedPaperRecord | None:
    route = reference_route(citing_paper_id)
    if identifier.scheme == ARXIV_SCHEME:
        parsed_page = parse_api_search_page(body_bytes, route, start_offset=0)
        return parsed_page.records[0] if parsed_page.records else None
    return parse_single_work(body_bytes, route).record


def _settle_bibliography_identifier(
    connection: sqlite3.Connection,
    pending: PendingBibliographyIdentifier,
    new_status: str,
    confirmed_paper_id: str | None,
) -> None:
    with write_transaction(connection):
        settle_bibliography_identifier(connection, pending, new_status, confirmed_paper_id)


# --------------------------------------------------------------------------------------------------------------------
# Step 4: the fetch record
# --------------------------------------------------------------------------------------------------------------------


def _record_fetch(
    connection: sqlite3.Connection,
    parent: ReviewedPaperToFollow,
    fetch_status: str,
    *,
    outcome: OneFetchOutcome | None = None,
    error: PaperwatchError | None = None,
    counts_as_attempt: bool = True,
) -> None:
    now_timestamp = utc_now_timestamp()
    catalogued_count = count_catalogued_references(connection, parent.paper_id)
    with write_transaction(connection):
        record_reference_fetch(
            connection,
            ReferenceFetchRecord(
                citing_paper_id=parent.paper_id,
                parent_review_id=parent.review_id,
                citation_hop_depth=parent.citation_hop_depth,
                fetch_status=fetch_status,
                openalex_work_id=outcome.openalex_work_id if outcome else None,
                referenced_work_count=outcome.referenced_id_count if outcome else 0,
                catalogued_reference_count=catalogued_count,
                bibliography_identifier_count=outcome.bibliography_found if outcome else 0,
                last_error=f"[{error.failed_component}] {error}"[:MAXIMUM_STORED_ERROR_CHARACTERS] if error else None,
                fetched_at=now_timestamp if fetch_status != FETCH_STATUS_BLOCKED else None,
                updated_at=now_timestamp,
                counts_as_attempt=counts_as_attempt,
            ),
        )
