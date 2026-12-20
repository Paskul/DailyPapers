"""Fetch and parse one result list of a discovery operation: citing works, semantic search, related works, and
Semantic Scholar recommendations.

The caller names validated inputs (a known OpenAlex work id, an approved catalog query id) and the discovery route to
stamp on the records; the gateway builds and checks the request, and the OpenAlex parser turns the bytes into
records. Nothing here writes to the database (the outbound ledger aside), so a failed page changes no checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from paperwatch.core.errors import ProviderUnavailable, SourceRecordNotFound
from paperwatch.core.paper_records import ParsedSearchPage
from paperwatch.providers.citing_works_walk import CitingWorksWalk
from paperwatch.providers.openalex_works import parse_works_page
from paperwatch.providers.provider_gateway import ProviderGateway
from paperwatch.providers.provider_pauses import counts_against_the_record
from paperwatch.providers.semantic_scholar_papers import parse_recommendations


@dataclass(frozen=True)
class CitingWorksPage:
    page: ParsedSearchPage
    next_walk: CitingWorksWalk  # store it as the checkpoint once the page's records are catalogued


def fetch_citing_works_page(
    gateway: ProviderGateway,
    *,
    cited_openalex_provider_id: str,
    walk: CitingWorksWalk,
    discovery_route: str,
    run_day: date,
) -> CitingWorksPage:
    """The next page of works citing a known work ('openalex:W123'), and the walk after it (dates after `run_day`, the
    run's UTC day, do not count as seen)."""
    provider_response = gateway.citing_works(cited_openalex_provider_id, walk.request_window())
    parsed_page = parse_works_page(provider_response.body_bytes, discovery_route)
    return CitingWorksPage(parsed_page, walk.after_page(parsed_page, run_day=run_day))


def fetch_semantic_search_results(gateway: ProviderGateway, *, query_id: str, discovery_route: str) -> ParsedSearchPage:
    """The works nearest in meaning to one approved OpenAlex phrase, each record keeping its 1-based rank."""
    provider_response = gateway.semantic_search(query_id)
    return parse_works_page(provider_response.body_bytes, discovery_route, keep_rank=True)


def fetch_related_works(
    gateway: ProviderGateway, *, openalex_provider_id: str, discovery_route: str
) -> ParsedSearchPage:
    """The works OpenAlex lists as related to a known work ('openalex:W123')."""
    provider_response = gateway.related_works(openalex_provider_id)
    return parse_works_page(provider_response.body_bytes, discovery_route)


@dataclass(frozen=True)
class RecommendationsResult:
    page: ParsedSearchPage | None  # None: nothing today (see unavailable_reason)
    unavailable_reason: str | None = None
    failure_counts_against_the_request: bool = False  # sent and failed, and not a rate limit


def fetch_recommendations(
    gateway: ProviderGateway,
    *,
    positive_provider_ids: list[str],
    negative_provider_ids: list[str],
    discovery_route: str,
) -> RecommendationsResult:
    """Semantic Scholar's recommendations for known example papers, best first.

    A busy shared pool (HTTP 429), an outage, or example papers Semantic Scholar does not know (HTTP 404) mean
    "nothing recommended today", never a failed collect run: after a refused retry or an outage the gateway has
    paused the recommendations (or the whole provider), so later calls in the same run send nothing until the pause
    ends."""
    try:
        provider_response = gateway.recommendations(positive_provider_ids, negative_provider_ids)
    except ProviderUnavailable as outage:
        return RecommendationsResult(
            None,
            f"Semantic Scholar unavailable: {outage}",
            failure_counts_against_the_request=counts_against_the_record(outage),
        )
    except SourceRecordNotFound as not_found:
        return RecommendationsResult(None, f"Semantic Scholar does not know the example papers: {not_found}")
    return RecommendationsResult(parse_recommendations(provider_response.body_bytes, discovery_route))
