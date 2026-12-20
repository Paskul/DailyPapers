"""Looking up the example papers a topic names, so they can become its seeds.

An example paper is the user's private interest. While no public route has found it, its identifier is sent to a
provider only when collector.allow_lookup_by_seed_identifier is true; the gateway refuses the lookup otherwise
(ProviderGateway._is_known_source_identifier). With lookups off, an example paper becomes a seed only when a public
route happens to find it. A looked-up record is catalogued under the seed route `topic-example:<topic id>`, so it
stays private: it is never promoted or recommended, and further lookups of it obey the same setting.

A provider that is down, paused or out of today's requests stops the lookups for this run only: the run goes on with
its other stages, and the example papers not looked up are counted as waiting, with the reason, and looked up again
on a later run.
"""

from __future__ import annotations

import dataclasses
import sqlite3
from collections.abc import Callable

from paperwatch.core.discovery_routes import topic_example_discovery_route
from paperwatch.core.errors import (
    ProviderUnavailable,
    SourceAccessDenied,
    SourceInputError,
    SourceRecordNotFound,
    SourceRequestBudgetExhausted,
)
from paperwatch.core.paper_records import CollectedPaperRecord, RawIdentifier
from paperwatch.core.scholarly_identifiers import ARXIV_SCHEME
from paperwatch.core.topic_records import ActiveTopic
from paperwatch.providers.arxiv_atom import parse_api_search_page
from paperwatch.providers.openalex_works import parse_single_work
from paperwatch.providers.provider_gateway import ProviderGateway
from paperwatch.storage.catalog import record_collected_paper
from paperwatch.storage.example_papers import ExamplePaperState, ExamplePaperStatus, resolve_example_papers

MAXIMUM_EXAMPLE_LOOKUPS_PER_RUN = 20


def look_up_example_papers(
    connection: sqlite3.Connection,
    topics: tuple[ActiveTopic, ...],
    *,
    lookups_allowed: bool,
    allow_network: bool,
    build_gateway: Callable[[], ProviderGateway],
) -> list[str]:
    """Catalog the active topics' example papers that no catalogued paper matches yet (at most
    MAXIMUM_EXAMPLE_LOOKUPS_PER_RUN per run). Returns the lines for the run report. Never raises for a provider
    outage: the first one ends the lookups of this run, and the rest wait for a later run."""
    missing = [
        (topic, state.identifier)
        for topic in topics
        for state in resolve_example_papers(connection, topic)[1]
        if state.status == ExamplePaperStatus.NOT_IN_CATALOG
    ]
    if not missing:
        return []
    if not lookups_allowed:
        return [
            (
                f"Example papers: {len(missing)} not in the catalog yet; they become seeds when a public route finds "
                "them (looking them up is off: collector.allow_lookup_by_seed_identifier = false)"
            )
        ]
    if not allow_network:
        return [f"Example papers: {len(missing)} not in the catalog yet; looked up on the next run with live searches"]
    gateway = build_gateway()
    catalogued = not_found = refused = looked_up = 0
    outage: ProviderUnavailable | SourceRequestBudgetExhausted | None = None
    for topic, identifier in missing[:MAXIMUM_EXAMPLE_LOOKUPS_PER_RUN]:
        try:
            record = _parse_record(identifier, gateway.get_work(identifier).body_bytes, topic.topic_id)
        except SourceRecordNotFound:
            record = None
        except (ProviderUnavailable, SourceRequestBudgetExhausted) as provider_wide_problem:
            outage = provider_wide_problem
            break
        except (SourceAccessDenied, SourceInputError):
            looked_up += 1
            refused += 1
            continue
        looked_up += 1
        if record is None:
            not_found += 1
            continue
        try:
            record_collected_paper(connection, record)
        except SourceInputError:
            refused += 1
            continue
        catalogued += 1
    waiting = len(missing) - looked_up
    line = f"Example papers: {catalogued} looked up and catalogued as seeds, {not_found} not found, {refused} refused"
    if outage is not None:
        line += (
            f", {waiting} still waiting: the provider is unavailable ([{outage.failed_component}] {outage}); they are "
            "looked up on a later run"
        )
    elif waiting:
        line += f", {waiting} left for the next run"
    return [line]


def _parse_record(identifier: str, body_bytes: bytes, topic_id: str) -> CollectedPaperRecord | None:
    """The record the provider answered for `identifier`, which counts as the record's own (storage/catalog.py)."""
    route = topic_example_discovery_route(topic_id)
    if identifier.startswith(f"{ARXIV_SCHEME}:"):
        parsed_page = parse_api_search_page(body_bytes, route, start_offset=0)
        record = parsed_page.records[0] if parsed_page.records else None
    else:
        record = parse_single_work(body_bytes, route).record
    if record is None:
        return None
    scheme, _, value = identifier.partition(":")
    return dataclasses.replace(record, requested_identifier=RawIdentifier(scheme, value))


def describe_example_papers(
    states: list[ExamplePaperState], *, lookups_allowed: bool, with_identifiers: bool
) -> list[str]:
    """How many of a topic's example papers are usable as seeds, and why the others are not. Identifiers are
    private: only `topic show` (the operator's own terminal) passes `with_identifiers`."""
    if not states:
        return []
    usable = [state for state in states if state.is_seed]
    title_only = sum(state.status == ExamplePaperStatus.TITLE_ONLY_SEED for state in usable)
    lines = [
        f"example papers: {len(states)} named, {len(usable)} usable as seeds"
        + (f" ({title_only} matched by title only: no abstract)" if title_only else "")
    ]
    reasons = {
        ExamplePaperStatus.NOT_IN_CATALOG: (
            "not in the catalog yet; the next collect with live searches looks it up"
            if lookups_allowed
            else "not in the catalog yet; it becomes a seed when a public route finds it (looking it up is off: "
            "collector.allow_lookup_by_seed_identifier = false)"
        ),
        ExamplePaperStatus.WITHDRAWN: "withdrawn or retracted; never a seed",
    }
    for status, reason in reasons.items():
        unusable = [state for state in states if state.status == status]
        if not unusable:
            continue
        if with_identifiers:
            lines += [f"  {state.identifier}: {reason}" for state in unusable]
        else:
            lines.append(f"  {len(unusable)} {reason}")
    if with_identifiers:
        lines += [
            f"  {state.identifier}: seed"
            + (" (title only)" if state.status == ExamplePaperStatus.TITLE_ONLY_SEED else "")
            for state in usable
        ]
    return lines
