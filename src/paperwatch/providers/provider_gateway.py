"""ProviderGateway: the collector's only door to the internet.

It offers a handful of FIXED operations; callers never supply a URL, host, or free-text query:

    search(topic_query_id, cursor)          an approved catalog query (paperwatch.providers.public_query_catalog)
    poll_category_feed(arxiv_category)      arXiv's announcement feed of a category some topic approved
    get_work(provider_id)                   metadata of a work already known from a source record
    get_works(openalex_provider_ids)        metadata of up to 100 cited works, each a stored citation edge
    reference_lists(openalex_provider_ids)  the reference lists (ids only) of up to 100 catalogued works
    get_html(known_edition_id)              arXiv's HTML version of one catalogued arXiv edition
    get_text(known_edition_id)              the PDF of one catalogued edition, saved to the source cache
    list_seed_items(collection_key, start)  items of an approved Zotero collection
    citing_works(openalex_id, window)       one page of the works citing a known OpenAlex work, newest first
    semantic_search(topic_query_id)         OpenAlex's 50 nearest works to an approved phrase, best match first
    related_works(openalex_id)              the works OpenAlex lists as related to a known OpenAlex work
    recommendations(positive_ids, negative_ids)  Semantic Scholar's papers like known example papers (a POST whose
                                            JSON body holds only the examples' public identifiers)

For every operation, code:
  1. re-checks the id against source records at dispatch (known alias / citation edge / catalog entry / approved
     collection), so a stale or invented id from a queue never reaches a provider. An identifier of a paper the user
     named (seed, example paper) or rated (feedback) is refused unless collector.allow_lookup_by_seed_identifier is
     set, even when a public route also found it;
  2. constructs the request (provider_requests.py) and checks it against the read-only provider rules;
  3. refuses while the provider, or this operation of it, is paused (paperwatch.providers.provider_pauses), and
     reserves one request from the provider's budget and spacing (and from the operation's own spacing, if its rule
     has one), and the operation's estimated cost from its cost pool's share of the daily allowance (the cost the
     provider reports replaces the estimate afterwards);
  4. attaches that provider's credential only for its own host, sends one bounded hop (secure_fetcher.py), and
     follows a redirect only to an allowed host, dropping credentials on any host change (a POST never follows one);
  5. logs every hop, with credentials redacted and any JSON body as sent, to `outbound_requests`;
  6. after a refusal that may pass (HTTP 429, 502, 503, 504), waits and sends the same request ONCE more, as an
     ordinary request (reserved, spaced, checked and logged like the first). If that is refused too: a 429 pauses
     only the operation, unless another operation of the provider is already paused or the provider reports the
     day's allowance spent; a 5xx pauses the provider. 401, 403, 500, timeouts and connection errors are not
     retried and pause the provider at once.
Network calls happen outside write transactions; each budget reservation and log row is its own short write.
Response parsing belongs to the source modules: Zotero JSON in paperwatch.providers.zotero_items, Atom and OpenAlex JSON in
paperwatch.providers.arxiv_atom and paperwatch.providers.openalex_works. A conditional request (Zotero's If-Modified-Since-Version, the feed's If-None-Match) may
come back as `was_not_modified`.
"""

from __future__ import annotations

import json
import math
import sqlite3
import time
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import httpx

from paperwatch.config import CollectorSettings
from paperwatch.core.clock import utc_now, utc_now_timestamp
from paperwatch.core.errors import (
    ProviderUnavailable,
    SourceAccessDenied,
    SourceCredentialRequired,
    SourceInputError,
    SourceRecordNotFound,
    SourceRequestBudgetExhausted,
    SourceResponseRejected,
)
from paperwatch.core.plurals import choose_by_count, count_noun
from paperwatch.core.scholarly_identifiers import (
    ARXIV_SCHEME,
    OPENALEX_SCHEME,
    NormalizedIdentifier,
    identifiers_implied_by,
    normalize_identifier,
    parse_version_number,
)
from paperwatch.core.topic_records import ActiveTopic
from paperwatch.providers.collector_credentials import CollectorCredentials, load_collector_credentials
from paperwatch.providers.provider_pauses import (
    PROVIDER_SERVICE_NAME_PREFIX,
    load_paused_operations_of_provider,
    load_route_pause,
    provider_display_name,
    provider_operation_service_name,
    provider_service_name,
)
from paperwatch.providers.provider_requests import (
    OPERATION_GET_TEXT,
    CitingWorksWindow,
    ProviderRequest,
    PublicationWindow,
    SearchResultOrder,
    build_category_feed_request,
    build_citing_works_request,
    build_get_html_request,
    build_get_text_request,
    build_get_work_request,
    build_get_works_request,
    build_recommendations_request,
    build_reference_lists_request,
    build_related_works_request,
    build_search_request,
    build_seed_items_request,
    build_semantic_search_request,
)
from paperwatch.providers.provider_rules import (
    CREDENTIAL_KIND_HEADER,
    CREDENTIAL_KIND_QUERY_PARAMETER,
    OperationRule,
    ProviderAccessRules,
    ProviderRule,
    load_provider_access_rules,
)
from paperwatch.providers.public_query_catalog import QUERY_KIND_CATEGORY, build_public_query_catalog, find_public_query
from paperwatch.providers.secure_fetcher import (
    AddressResolver,
    HopResult,
    HttpsHop,
    ResponseBounds,
    SecureHttpsFetcher,
    resolve_allowed_redirect,
    resolve_public_addresses_only,
)
from paperwatch.storage.catalog import (
    StoredEdition,
    find_paper_id_by_identifier,
    load_edition,
)
from paperwatch.storage.core_references import is_named_by_the_user_for_any_topic
from paperwatch.storage.database import write_transaction_unless_open
from paperwatch.storage.expansion_sources import describe_users_own_paper
from paperwatch.storage.outbound_ledger import (
    CostReservationRequest,
    OutboundRequestRecord,
    ProviderRequestReservation,
    record_outbound_request,
    reserve_provider_request,
    settle_provider_request_cost,
)
from paperwatch.storage.research_graph import is_cited_work_identifier, is_pending_bibliography_identifier
from paperwatch.storage.service_health import (
    record_service_outage,
    record_service_pause_until,
    record_service_success,
    record_service_success_if_tracked,
)
from paperwatch.storage.source_cache import INTERNAL_ID_PATTERN, CachedSourceFile, store_source_bytes

CREDENTIAL_SECRET_FIELD = "api_key"  # noqa: S105  # a field or option name, not a secret
STATUS_CODES_MEANING_RECORD_NOT_FOUND = frozenset({404, 410})
STATUS_CODES_MEANING_PROVIDER_UNAVAILABLE = frozenset({401, 403, 429})  # plus every 5xx
# Refusals that may pass within seconds: retried once. 500 is not (the same request may fail the same way), nor are
# 401/403 (a credential problem).
STATUS_CODES_WORTH_ONE_RETRY = frozenset({429, 502, 503, 504})
STATUS_CODE_TOO_MANY_REQUESTS = 429
MAXIMUM_RETRY_AFTER_SECONDS_WAITED = 30.0  # a longer Retry-After means "not now": no retry, pause that long
MINIMUM_SECONDS_BEFORE_RETRY = 2.0  # without Retry-After: the larger of this and twice the operation's spacing
MAXIMUM_PLAUSIBLE_REQUEST_COST = 10.0  # a reported cost above this (or unreadable) is ignored; the estimate stands


@dataclass(frozen=True)
class ProviderResponse:
    provider_name: str
    operation: str
    content_type: str
    body_bytes: bytes
    response_headers: dict[str, str] = field(default_factory=dict)  # only those the operation rule exposes
    was_not_modified: bool = False  # a conditional request found nothing changed; body_bytes is empty


@dataclass(frozen=True)
class ProviderGatewaySettings:
    """What the gateway needs from the settings: the topics (their approved queries, categories and Zotero
    collections), the collector section, the collector-only credentials file, and the source cache directory."""

    topics: tuple[ActiveTopic, ...]
    collector: CollectorSettings
    collector_credentials_path: Path
    source_cache_dir: Path


# The operator may lower a provider's daily cost allowance in config.toml (never raise it): provider -> setting.
OPERATOR_COST_LIMITS: dict[str, Callable[[CollectorSettings], float]] = {
    "openalex": lambda collector: collector.openalex_daily_cost_limit_usd,
}


__all__ = ["PROVIDER_SERVICE_NAME_PREFIX", "ProviderGateway", "ProviderResponse", "provider_service_name"]


class _RefusalWorthOneRetry(Exception):  # internal control flow, never leaves the gateway
    """A hop was answered with a status in STATUS_CODES_WORTH_ONE_RETRY; the caller decides on the retry."""

    def __init__(self, hop_result: HopResult) -> None:
        super().__init__(f"HTTP {hop_result.status_code}")
        self.hop_result = hop_result


class ProviderGateway:
    def __init__(
        self,
        connection: sqlite3.Connection,
        gateway_settings: ProviderGatewaySettings,
        *,
        credentials: CollectorCredentials,
        provider_rules: ProviderAccessRules | None = None,
        http_transport: httpx.BaseTransport | None = None,
        address_resolver: AddressResolver = resolve_public_addresses_only,
        sleep_function: Callable[[float], None] = time.sleep,
    ) -> None:
        self._connection = connection
        self._settings = gateway_settings
        self._credentials = credentials
        self._rules = provider_rules or load_provider_access_rules()
        self._query_catalog = build_public_query_catalog(gateway_settings.topics)
        # Example papers the active topics name: private like the seed library (see _is_known_source_identifier).
        self._example_paper_identifiers = frozenset(
            identifier for topic in gateway_settings.topics for identifier in topic.example_paper_identifiers
        )
        self._fetcher = SecureHttpsFetcher(
            user_agent=gateway_settings.collector.user_agent,
            transport=http_transport,
            address_resolver=address_resolver,
        )
        self._sleep = sleep_function

    @classmethod
    def for_collector(
        cls, connection: sqlite3.Connection, gateway_settings: ProviderGatewaySettings
    ) -> ProviderGateway:
        """Production constructor: the packaged rules and the collector-only credentials file."""
        return cls(
            connection,
            gateway_settings,
            credentials=load_collector_credentials(gateway_settings.collector_credentials_path),
        )

    # ---- fixed operations -----------------------------------------------------------------------------------------

    def search(
        self,
        query_id: str,
        cursor: str | None = None,
        *,
        publication_window: PublicationWindow | None = None,
        result_order: SearchResultOrder = SearchResultOrder.PROVIDER_DEFAULT,
    ) -> ProviderResponse:
        public_query = find_public_query(self._query_catalog, query_id)
        page_size = self._rules.provider_rule(public_query.provider_name).search_page_size
        search_rule = self._rules.operation_rule(public_query.provider_name, "search")
        is_first_page = cursor in (None, "", "*", "0")
        if (
            search_rule.cursor_paging_requires_credential
            and not is_first_page
            and self._credentials.get(public_query.provider_name, CREDENTIAL_SECRET_FIELD) is None
        ):
            raise SourceCredentialRequired(
                f"{search_rule.describe()}: pages after the first need an API key, and none is configured",
                operator_hint=f"add a free key as [{public_query.provider_name}] api_key in "
                f"{self._settings.collector_credentials_path}",
            )
        return self._execute(build_search_request(public_query, cursor, page_size, publication_window, result_order))

    def poll_category_feed(self, arxiv_category: str, *, if_none_match_etag: str | None = None) -> ProviderResponse:
        """The current announcement feed of one arXiv category, which must be an approved category of some topic."""
        approved_categories = {
            public_query.public_value
            for public_query in self._query_catalog.values()
            if public_query.query_kind == QUERY_KIND_CATEGORY
        }
        if arxiv_category not in approved_categories:
            raise SourceAccessDenied(f"arXiv category '{arxiv_category}' is not a category of an active topic")
        return self._execute(build_category_feed_request(arxiv_category, if_none_match_etag))

    def get_work(self, provider_id: str) -> ProviderResponse:
        """`provider_id` is 'scheme:value', e.g. 'arxiv:2401.01234v2', 'openalex:W123', 'doi:10.1109/x'."""
        identifier = _parse_scheme_and_value(provider_id)
        if not self._is_known_source_identifier(identifier):
            raise SourceAccessDenied(
                f"'{identifier.scheme_and_value}' is not a known source record (neither a "
                "catalog alias nor a provider-supplied citation); refusing to look it up"
            )
        return self._execute(build_get_work_request(identifier))

    def get_works(self, openalex_provider_ids: list[str]) -> ProviderResponse:
        """Metadata of up to 100 works by OpenAlex id ('openalex:W123'). Every id must already be a known source
        record (in practice: a citation edge a provider supplied for a reviewed paper); otherwise nothing is sent."""
        identifiers = [_parse_scheme_and_value(provider_id) for provider_id in openalex_provider_ids]
        unknown_identifiers = [
            identifier.scheme_and_value
            for identifier in identifiers
            if not self._is_known_source_identifier(identifier)
        ]
        if unknown_identifiers:
            raise SourceAccessDenied(
                f"{count_noun(len(unknown_identifiers), 'id')} {choose_by_count(len(unknown_identifiers), 'is', 'are')} not known source records (first: "
                f"'{unknown_identifiers[0]}'); refusing the whole lookup"
            )
        return self._execute(build_get_works_request(identifiers))

    def reference_lists(self, openalex_provider_ids: list[str]) -> ProviderResponse:
        """The reference lists (`id`, `referenced_works`) of up to 100 works by OpenAlex id ('openalex:W123'). Every
        id must be an OpenAlex alias of a catalogued paper, not merely a cited work; a paper the user named or rated
        is refused unless seed lookups are allowed. One refused id refuses the whole request."""
        identifiers = [_parse_scheme_and_value(provider_id).without_version() for provider_id in openalex_provider_ids]
        for identifier in identifiers:
            if identifier.scheme != OPENALEX_SCHEME:
                raise SourceAccessDenied(f"'{identifier.scheme_and_value}' is not an OpenAlex work id")
            self._is_known_source_identifier(identifier)  # raises for a paper the user named or rated
            paper_id = find_paper_id_by_identifier(self._connection, identifier)
            if paper_id is None:
                raise SourceAccessDenied(
                    f"'{identifier.scheme_and_value}' is not an OpenAlex alias of a catalogued paper; refusing the "
                    "whole reference-list request"
                )
            # An example paper named by another of its identifiers (its DOI, say) is the user's own paper too.
            if not self._settings.collector.allow_lookup_by_seed_identifier and is_named_by_the_user_for_any_topic(
                self._connection, paper_id
            ):
                raise SourceAccessDenied(
                    f"'{identifier.scheme_and_value}' is an example paper of a topic; a request built from it would "
                    "disclose your own interest in that paper",
                    operator_hint="set collector.allow_lookup_by_seed_identifier = true in config.toml to permit this",
                )
        return self._execute(build_reference_lists_request(identifiers))

    def can_fetch_text_from(self, provider_name: str) -> bool:
        """Whether the provider's get_text operation could be sent at all: it exists in the rules and, if it needs a
        key, one is configured. Sends nothing; says nothing about pauses or budgets."""
        try:
            operation_rule = self._rules.operation_rule(provider_name, OPERATION_GET_TEXT)
        except (KeyError, LookupError, SourceAccessDenied):
            return False
        return not operation_rule.credential_required or (
            self._credentials.get(provider_name, CREDENTIAL_SECRET_FIELD) is not None
        )

    def get_html(self, known_edition_id: str) -> ProviderResponse:
        """arXiv's HTML version of one catalogued arXiv edition. The page is returned and not saved: only files the
        extractor may open go to the source cache."""
        return self._execute(build_get_html_request(self._identifier_of_known_edition(known_edition_id)))

    def get_text(self, known_edition_id: str) -> CachedSourceFile:
        provider_response = self._execute(build_get_text_request(self._identifier_of_known_edition(known_edition_id)))
        return store_source_bytes(
            self._settings.source_cache_dir,
            known_edition_id,
            provider_response.body_bytes,
            provider_response.content_type,
        )

    def _identifier_of_known_edition(self, edition_id: str) -> NormalizedIdentifier:
        if not isinstance(edition_id, str) or not INTERNAL_ID_PATTERN.match(edition_id):
            raise SourceAccessDenied(f"'{edition_id}' is not an internal edition id")
        try:
            edition = load_edition(self._connection, edition_id)
        except LookupError:
            raise SourceAccessDenied(f"edition {edition_id} is not in the catalog") from None
        return self._identifier_of_catalogued_edition(edition)

    def list_seed_items(
        self, collection_key: str, start: int = 0, *, if_modified_since_library_version: int | None = None
    ) -> ProviderResponse:
        approved_collection_keys = {
            collection_key for topic in self._settings.topics for collection_key in topic.zotero_collections
        }
        if collection_key not in approved_collection_keys:
            raise SourceAccessDenied(f"Zotero collection '{collection_key}' is not a seed source of an active topic")
        library_id = self._credentials.get("zotero", "library_id")
        if library_id is None:
            raise SourceAccessDenied(
                "Zotero library_id is missing from the collector credentials file",
                operator_hint=f"add [zotero] library_id to {self._settings.collector_credentials_path}",
            )
        return self._execute(
            build_seed_items_request(
                library_type=self._credentials.get("zotero", "library_type") or "user",
                library_id=library_id,
                collection_key=collection_key,
                start=start,
                page_size=self._rules.provider_rule("zotero").search_page_size,
                if_modified_since_library_version=if_modified_since_library_version,
            )
        )

    def citing_works(self, cited_openalex_provider_id: str, window: CitingWorksWindow) -> ProviderResponse:
        """One page of the works that cite a known work ('openalex:W123'), newest publication first."""
        cited_work = self._require_known_openalex_work(cited_openalex_provider_id)
        return self._execute(build_citing_works_request(cited_work, window))

    def semantic_search(self, query_id: str) -> ProviderResponse:
        """OpenAlex's semantic search for one approved OpenAlex phrase of the query catalog (by id, never text)."""
        return self._execute(build_semantic_search_request(find_public_query(self._query_catalog, query_id)))

    def related_works(self, openalex_provider_id: str) -> ProviderResponse:
        """The works OpenAlex lists as related to a known work ('openalex:W123'), with their metadata."""
        return self._execute(build_related_works_request(self._require_known_openalex_work(openalex_provider_id)))

    def recommendations(
        self, positive_provider_ids: list[str], negative_provider_ids: list[str] | None = None
    ) -> ProviderResponse:
        """Semantic Scholar's recommendations from example papers ('arxiv:...', 'doi:...', 'semanticscholar:...').
        Every example must be a known source record (a paper the user named or rated only with
        allow_lookup_by_seed_identifier); one unknown or refused id refuses the whole request."""
        examples = [
            [_parse_scheme_and_value(provider_id).without_version() for provider_id in provider_ids]
            for provider_ids in (positive_provider_ids, negative_provider_ids or [])
        ]
        unknown_identifiers = [
            identifier.scheme_and_value
            for identifier in examples[0] + examples[1]
            if not self._is_known_source_identifier(identifier)
        ]
        if unknown_identifiers:
            raise SourceAccessDenied(
                f"{count_noun(len(unknown_identifiers), 'example id')} {choose_by_count(len(unknown_identifiers), 'is', 'are')} not known source records (first: "
                f"'{unknown_identifiers[0]}'); refusing the whole request"
            )
        page_size = self._rules.provider_rule("semanticscholar").search_page_size
        return self._execute(build_recommendations_request(examples[0], examples[1], page_size))

    # ---- dispatch-time checks against source records ----------------------------------------------------------

    def _require_known_openalex_work(self, provider_id: str) -> NormalizedIdentifier:
        identifier = _parse_scheme_and_value(provider_id).without_version()
        if identifier.scheme != OPENALEX_SCHEME:
            raise SourceAccessDenied(f"'{identifier.scheme_and_value}' is not an OpenAlex work id")
        if not self._is_known_source_identifier(identifier):
            raise SourceAccessDenied(
                f"'{identifier.scheme_and_value}' is not a known source record; refusing to send it"
            )
        return identifier

    def _is_known_source_identifier(self, identifier: NormalizedIdentifier) -> bool:
        """Known = a provider supplied it (a citation edge or a paper found by a public route), it was found in the
        bibliography of a paper the collector downloaded and awaits confirmation by exactly this lookup, or it is an
        active topic's example paper (catalogued or not) and the operator allowed seed lookups. An identifier that by
        definition names a known work (arXiv's own DataCite DOI of a catalogued arXiv paper) counts as that work.

        With collector.allow_lookup_by_seed_identifier = false, an identifier of a paper the user named (a seed or
        an example paper) or rated (a feedback verdict) is refused first, whatever else makes it known: sending it
        would disclose the user's own signal."""
        version_free_identifier = identifier.without_version()
        paper_id = find_paper_id_by_identifier(self._connection, version_free_identifier)
        for implied_identifier in identifiers_implied_by(version_free_identifier):
            paper_id = paper_id or find_paper_id_by_identifier(self._connection, implied_identifier.without_version())
        is_example_paper = version_free_identifier.scheme_and_value in self._example_paper_identifiers
        if not self._settings.collector.allow_lookup_by_seed_identifier:
            users_own_paper = (
                "an example paper of a topic"
                if is_example_paper
                else describe_users_own_paper(self._connection, paper_id)
                if paper_id is not None
                else None
            )
            if users_own_paper is not None:
                raise SourceAccessDenied(
                    f"'{identifier.scheme_and_value}' is {users_own_paper}; a request built from it would disclose "
                    "your own interest in that paper",
                    operator_hint="set collector.allow_lookup_by_seed_identifier = true in config.toml to permit this",
                )
        if is_cited_work_identifier(self._connection, version_free_identifier):
            return True
        if is_pending_bibliography_identifier(self._connection, version_free_identifier):
            return True
        return paper_id is not None or is_example_paper

    def withholds_users_own_identifier(self, provider_id: str) -> bool:
        """True if a request built from `provider_id` ('scheme:value') would be refused because it names a paper the
        user named or rated and seed lookups are off. Lets a stage leave it out instead of losing a whole request."""
        try:
            self._is_known_source_identifier(_parse_scheme_and_value(provider_id))
        except SourceAccessDenied:
            return True
        except SourceInputError:
            return False
        return False

    def _identifier_of_catalogued_edition(self, edition: StoredEdition) -> NormalizedIdentifier:
        """The edition's own identifier (with version), re-checked against the paper's aliases."""
        identifier_text, _, version_label = edition.edition_key.partition("@")
        edition_identifier = _parse_scheme_and_value(identifier_text)
        if find_paper_id_by_identifier(self._connection, edition_identifier) != edition.paper_id:
            raise SourceAccessDenied(
                f"edition {edition.edition_id} no longer matches a source record of its "
                "paper; refusing to fetch its text"
            )
        if edition_identifier.scheme == ARXIV_SCHEME:
            return NormalizedIdentifier(ARXIV_SCHEME, edition_identifier.value, parse_version_number(version_label))
        return edition_identifier

    # ---- the one shared request path ------------------------------------------------------------------------------

    def _execute(self, provider_request: ProviderRequest) -> ProviderResponse:
        provider_rule = self._rules.provider_rule(provider_request.provider_name)
        operation_rule = self._rules.operation_rule(provider_request.provider_name, provider_request.operation)
        _require_request_within_rule(provider_request, operation_rule)
        self._require_route_not_paused(provider_rule, operation_rule, nothing_sent_yet=True)
        credential_headers, credential_parameters = self._credential_for(provider_rule, operation_rule)
        bounds = ResponseBounds(
            accepted_content_types=operation_rule.content_types,
            max_response_bytes=operation_rule.max_response_bytes,
            max_decompressed_bytes=operation_rule.max_decompressed_bytes,
            connect_timeout_seconds=self._rules.connect_timeout_seconds,
            total_timeout_seconds=operation_rule.total_timeout_seconds,
        )
        first_hop = HttpsHop(
            provider_rule.provider_name,
            operation_rule.host,
            provider_request.path,
            provider_request.query_parameters + credential_parameters,
            provider_rule.fixed_headers + provider_request.request_headers + credential_headers,
            method=provider_request.method,
            json_body_bytes=_serialize_json_body(provider_request),
        )
        is_conditional = bool(provider_request.request_headers)
        try:
            return self._send_request(provider_rule, operation_rule, first_hop, bounds, is_conditional)
        except _RefusalWorthOneRetry as first_refusal:
            wait_seconds = self._seconds_to_wait_before_retry(provider_rule, operation_rule, first_refusal.hop_result)
            if wait_seconds is None:
                raise self._pause_after_refusal(provider_rule, operation_rule, first_refusal.hop_result) from None
        self._sleep(wait_seconds)
        # Another process may have paused the route meanwhile; the refused first request was sent, so the error says so.
        self._require_route_not_paused(provider_rule, operation_rule, nothing_sent_yet=False)
        try:
            return self._send_request(provider_rule, operation_rule, first_hop, bounds, is_conditional)
        except _RefusalWorthOneRetry as second_refusal:
            raise self._pause_after_refusal(provider_rule, operation_rule, second_refusal.hop_result) from None

    def _send_request(
        self,
        provider_rule: ProviderRule,
        operation_rule: OperationRule,
        first_hop: HttpsHop,
        bounds: ResponseBounds,
        is_conditional: bool,
    ) -> ProviderResponse:
        """Send the request, following allowed redirects. Raises _RefusalWorthOneRetry for a refusal that may pass,
        and the matching PaperwatchError for every other unsuccessful answer."""
        current_hop = first_hop
        for hop_number in range(self._rules.max_redirect_hops + 1):
            hop_result = self._send_one_hop(provider_rule, operation_rule, current_hop, hop_number, bounds)
            was_not_modified = hop_result.is_not_modified and is_conditional
            if 200 <= hop_result.status_code < 300 or was_not_modified:
                with write_transaction_unless_open(self._connection):
                    record_service_success(self._connection, provider_service_name(provider_rule.provider_name))
                    record_service_success_if_tracked(
                        self._connection,
                        provider_operation_service_name(provider_rule.provider_name, operation_rule.operation),
                    )
                self._pause_if_allowance_is_spent(provider_rule, hop_result)
                return ProviderResponse(
                    provider_rule.provider_name,
                    operation_rule.operation,
                    hop_result.content_type,
                    hop_result.body_bytes,
                    _exposed_response_headers(hop_result, operation_rule),
                    was_not_modified,
                )
            if hop_result.is_redirect and current_hop.method != "GET":
                self._log_refused_redirect(
                    provider_rule,
                    operation_rule,
                    hop_number,
                    SourceAccessDenied(f"{operation_rule.describe()}: a {current_hop.method} never follows a redirect"),
                )
                raise SourceAccessDenied(f"{operation_rule.describe()}: redirect of a {current_hop.method} refused")
            if hop_result.is_redirect:
                current_hop = self._next_hop_after_redirect(
                    provider_rule, operation_rule, current_hop, hop_result, hop_number
                )
                continue
            if hop_result.status_code in STATUS_CODES_WORTH_ONE_RETRY:
                raise _RefusalWorthOneRetry(hop_result)
            self._raise_for_unsuccessful_status(provider_rule, operation_rule, hop_result)
        raise SourceAccessDenied(
            f"{operation_rule.describe()}: more than {count_noun(self._rules.max_redirect_hops, 'redirect')}; refused"
        )

    def _seconds_to_wait_before_retry(
        self, provider_rule: ProviderRule, operation_rule: OperationRule, hop_result: HopResult
    ) -> float | None:
        """How long to wait before the one retry of a refused request; None when it is not retried: the provider
        reports the day's allowance spent, or its Retry-After asks for more than MAXIMUM_RETRY_AFTER_SECONDS_WAITED."""
        remaining_allowance = _reported_remaining_allowance(hop_result, provider_rule)
        if remaining_allowance is not None and remaining_allowance <= 0.0:
            return None
        if hop_result.retry_after_seconds is not None:
            if hop_result.retry_after_seconds > MAXIMUM_RETRY_AFTER_SECONDS_WAITED:
                return None
            return max(0.0, hop_result.retry_after_seconds)
        return max(MINIMUM_SECONDS_BEFORE_RETRY, 2 * _spacing_of(provider_rule, operation_rule))

    def _pause_after_refusal(
        self, provider_rule: ProviderRule, operation_rule: OperationRule, hop_result: HopResult
    ) -> ProviderUnavailable:
        """Record the pause a refusal that may pass (429, 502, 503, 504; not retried, or refused again) calls for, and
        return the error to raise, marked `refusal_may_pass`."""
        refusal = self._record_pause_after_refusal(provider_rule, operation_rule, hop_result)
        refusal.refusal_may_pass = True
        refusal.rate_limited = hop_result.status_code == STATUS_CODE_TOO_MANY_REQUESTS
        return refusal

    def _record_pause_after_refusal(
        self, provider_rule: ProviderRule, operation_rule: OperationRule, hop_result: HopResult
    ) -> ProviderUnavailable:
        """The day's allowance reported spent pauses the provider until the next UTC day. A 429 pauses the operation,
        and the whole provider as well when another of its operations is already paused. A 5xx pauses the provider."""
        provider_name = provider_rule.provider_name
        description = f"{operation_rule.describe()} answered HTTP {hop_result.status_code}"
        outage = ProviderUnavailable(
            description, provider_name=provider_name, retry_after_seconds=hop_result.retry_after_seconds
        )
        if (allowance_pause_end := self._pause_if_allowance_is_spent(provider_rule, hop_result)) is not None:
            return ProviderUnavailable(
                f"{description}; the day's allowance is spent, so every {provider_display_name(provider_name)} "
                "request waits for the next UTC day",
                provider_name=provider_name,
                paused_until=allowance_pause_end,
            )
        if hop_result.status_code != STATUS_CODE_TOO_MANY_REQUESTS:
            self._pause_provider(outage)
            return outage
        with write_transaction_unless_open(self._connection):
            other_paused_operations = [
                pause
                for pause in load_paused_operations_of_provider(self._connection, provider_name, utc_now())
                if pause.operation != operation_rule.operation
            ]
            record_service_outage(
                self._connection,
                provider_operation_service_name(provider_name, operation_rule.operation),
                self._redact(description),
                self._rules,
                minimum_pause_seconds=hop_result.retry_after_seconds or 0.0,
            )
        if not other_paused_operations:
            operation_pause = load_route_pause(self._connection, provider_name, operation_rule.operation, utc_now())
            return ProviderUnavailable(
                f"{description}; {operation_pause.describe()}" if operation_pause else description,
                provider_name=provider_name,
                retry_after_seconds=hop_result.retry_after_seconds,
                paused_until=operation_pause.paused_until if operation_pause else None,
            )
        provider_wide = ProviderUnavailable(
            f"{description} while {other_paused_operations[0].route_name} is paused: every "
            f"{provider_display_name(provider_name)} request waits",
            provider_name=provider_name,
            retry_after_seconds=hop_result.retry_after_seconds,
        )
        self._pause_provider(provider_wide)
        return provider_wide

    def _send_one_hop(
        self,
        provider_rule: ProviderRule,
        operation_rule: OperationRule,
        hop: HttpsHop,
        hop_number: int,
        bounds: ResponseBounds,
    ) -> HopResult:
        started_at, started_monotonic = utc_now_timestamp(), time.monotonic()

        reservation: ProviderRequestReservation | None = None

        def log_hop(
            outcome: str,
            *,
            status_code: int | None = None,
            response_bytes: int | None = None,
            error_message: str | None = None,
            reported_cost: float | None = None,
        ) -> None:
            self._log(
                OutboundRequestRecord(
                    provider_name=provider_rule.provider_name,
                    operation=operation_rule.operation,
                    hop_number=hop_number,
                    host=hop.host,
                    path=hop.path,
                    query_parameters=hop.query_parameters,
                    outcome=outcome,
                    started_at=started_at,
                    duration_seconds=time.monotonic() - started_monotonic,
                    status_code=status_code,
                    response_bytes=response_bytes,
                    error_message=error_message,
                    estimated_cost=reservation.estimated_cost if reservation and reservation.cost_pool else None,
                    reported_cost=reported_cost,
                    method=hop.method,
                    request_body=hop.json_body_bytes.decode("utf-8") if hop.json_body_bytes else None,
                ),
                provider_rule,
            )

        has_credential = self._credentials.get(provider_rule.provider_name, CREDENTIAL_SECRET_FIELD) is not None
        try:
            reservation = reserve_provider_request(
                self._connection,
                provider_name=provider_rule.provider_name,
                daily_request_budget=provider_rule.effective_daily_request_budget(has_credential),
                operation=operation_rule.operation,
                minimum_seconds_between_requests=provider_rule.minimum_seconds_between_requests,
                operation_minimum_seconds_between_requests=operation_rule.minimum_seconds_between_requests,
                cost=self._cost_reservation_for(provider_rule, operation_rule, has_credential),
            )
        except SourceRequestBudgetExhausted as budget_error:
            log_hop("budget_exhausted", error_message=str(budget_error))
            raise
        if reservation.wait_seconds > 0:
            self._sleep(reservation.wait_seconds)  # minimum spacing of the provider and the operation, across processes
        started_at, started_monotonic = utc_now_timestamp(), time.monotonic()
        try:
            hop_result = self._fetcher.fetch_hop(hop, bounds)
        except SourceAccessDenied as refusal:
            log_hop("blocked", error_message=str(refusal))
            raise
        except SourceResponseRejected as rejection:
            log_hop("rejected", error_message=str(rejection))
            raise
        except ProviderUnavailable as outage:
            log_hop("unavailable", error_message=str(outage))
            self._pause_provider(outage)
            raise
        outcome = (
            "ok"
            if 200 <= hop_result.status_code < 300
            else "redirect"
            if hop_result.is_redirect
            else "not_modified"
            if hop_result.is_not_modified
            else "not_found"
            if hop_result.status_code in STATUS_CODES_MEANING_RECORD_NOT_FOUND
            else "error"
        )
        reported_cost = _reported_cost(hop_result, provider_rule)
        settle_provider_request_cost(self._connection, provider_rule.provider_name, reservation, reported_cost)
        log_hop(
            outcome,
            status_code=hop_result.status_code,
            response_bytes=len(hop_result.body_bytes),
            reported_cost=reported_cost,
        )
        return hop_result

    def _cost_reservation_for(
        self, provider_rule: ProviderRule, operation_rule: OperationRule, has_credential: bool
    ) -> CostReservationRequest | None:
        """The share of the provider's daily cost allowance this operation's pool may spend (None: no cost limit)."""
        daily_allowance = provider_rule.effective_daily_cost_allowance(has_credential)
        if daily_allowance is None or operation_rule.cost_pool is None:
            return None
        read_operator_limit = OPERATOR_COST_LIMITS.get(provider_rule.provider_name)
        operator_limit = read_operator_limit(self._settings.collector) if read_operator_limit else 0.0
        if operator_limit > 0:
            daily_allowance = min(daily_allowance, operator_limit)
        return CostReservationRequest(
            cost_pool=operation_rule.cost_pool,
            pool_daily_allowance=daily_allowance
            * provider_rule.cost_pool_share(operation_rule.cost_pool, has_credential),
            estimated_cost=operation_rule.cost_weight,
        )

    def _next_hop_after_redirect(
        self,
        provider_rule: ProviderRule,
        operation_rule: OperationRule,
        current_hop: HttpsHop,
        hop_result: HopResult,
        hop_number: int,
    ) -> HttpsHop:
        try:
            target_host, target_path, target_query = resolve_allowed_redirect(
                current_hop, hop_result.location_header, operation_rule.redirect_hosts | {operation_rule.host}
            )
        except SourceAccessDenied as refusal:
            self._log_refused_redirect(provider_rule, operation_rule, hop_number, refusal)
            raise
        if target_host == operation_rule.host:
            # Same host: the new path and parameters must still fit the rule, and the credential stays.
            _require_request_within_rule(
                ProviderRequest(
                    provider_rule.provider_name,
                    operation_rule.operation,
                    target_path,
                    _without_credential(target_query, provider_rule),
                ),
                operation_rule,
            )
            carried_credential_parameters = tuple(
                (name, value)
                for name, value in current_hop.query_parameters
                if provider_rule.credential_kind == CREDENTIAL_KIND_QUERY_PARAMETER
                and name == provider_rule.credential_name
            )
            return HttpsHop(
                current_hop.provider_name,
                target_host,
                target_path,
                _without_credential(target_query, provider_rule) + carried_credential_parameters,
                current_hop.headers,
            )
        # Host change: drop every provider credential (header and query parameter); keep only fixed headers.
        return HttpsHop(
            current_hop.provider_name,
            target_host,
            target_path,
            _without_credential(target_query, provider_rule),
            provider_rule.fixed_headers,
        )

    def _log_refused_redirect(
        self,
        provider_rule: ProviderRule,
        operation_rule: OperationRule,
        hop_number: int,
        refusal: SourceAccessDenied,
    ) -> None:
        self._log(
            OutboundRequestRecord(
                provider_name=provider_rule.provider_name,
                operation=operation_rule.operation,
                hop_number=hop_number + 1,
                host="(refused redirect)",
                path="",
                query_parameters=(),
                outcome="blocked",
                started_at=utc_now_timestamp(),
                duration_seconds=0.0,
                error_message=str(refusal),
            ),
            provider_rule,
        )

    def _raise_for_unsuccessful_status(
        self, provider_rule: ProviderRule, operation_rule: OperationRule, hop_result: HopResult
    ) -> None:
        description = f"{operation_rule.describe()} answered HTTP {hop_result.status_code}"
        if hop_result.status_code in STATUS_CODES_MEANING_RECORD_NOT_FOUND:
            raise SourceRecordNotFound(description)
        if hop_result.status_code in STATUS_CODES_MEANING_PROVIDER_UNAVAILABLE or hop_result.status_code >= 500:
            outage = ProviderUnavailable(
                description,
                provider_name=provider_rule.provider_name,
                retry_after_seconds=hop_result.retry_after_seconds,
                operator_hint="check the API key in the collector credentials file"
                if hop_result.status_code in (401, 403)
                else None,
            )
            self._pause_provider(outage)
            raise outage
        raise SourceInputError(f"{description}; request rejected")

    # ---- credentials, pauses, logging -------------------------------------------------------------------------

    def _credential_for(
        self, provider_rule: ProviderRule, operation_rule: OperationRule
    ) -> tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]]:
        """(headers, query parameters) carrying the provider's credential, for the operation's own host only."""
        secret = self._credentials.get(provider_rule.provider_name, CREDENTIAL_SECRET_FIELD)
        if secret is None:
            if operation_rule.credential_required:
                raise SourceAccessDenied(
                    f"{operation_rule.describe()} needs an API key, and none is configured",
                    operator_hint=f"add [{provider_rule.provider_name}] api_key to "
                    f"{self._settings.collector_credentials_path} (collector account, mode 0600)",
                )
            return (), ()
        if provider_rule.credential_kind == CREDENTIAL_KIND_HEADER:
            return ((provider_rule.credential_name, secret),), ()
        if provider_rule.credential_kind == CREDENTIAL_KIND_QUERY_PARAMETER:
            return (), ((provider_rule.credential_name, secret),)
        return (), ()

    def _require_route_not_paused(
        self, provider_rule: ProviderRule, operation_rule: OperationRule, *, nothing_sent_yet: bool
    ) -> None:
        """Refuse without sending, while the provider or this operation of it is paused. `nothing_sent_yet` says
        whether this request has sent nothing so far (False before its retry): the error's `refused_locally`."""
        pause = load_route_pause(self._connection, provider_rule.provider_name, operation_rule.operation, utc_now())
        if pause is not None:
            raise ProviderUnavailable(
                pause.describe(),
                provider_name=provider_rule.provider_name,
                paused_until=pause.paused_until,
                refused_locally=nothing_sent_yet,
            )

    def _pause_provider(self, outage: ProviderUnavailable) -> None:
        outage.paused_until = record_service_outage(
            self._connection,
            provider_service_name(outage.provider_name),
            self._redact(str(outage)),
            self._rules,
            minimum_pause_seconds=outage.retry_after_seconds or 0.0,
        )

    def _pause_if_allowance_is_spent(self, provider_rule: ProviderRule, hop_result: HopResult) -> datetime | None:
        """The provider reported, in a success or a refusal, that the caller's allowance for the day is used up
        (another program on the same address may have spent it): pause every route of the provider until the next
        UTC day. Returns the end of that pause, or None when the allowance is not reported spent."""
        remaining = _reported_remaining_allowance(hop_result, provider_rule)
        if remaining is None or remaining > 0.0:
            return None
        now = utc_now()
        next_utc_day = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        record_service_pause_until(
            self._connection,
            provider_service_name(provider_rule.provider_name),
            next_utc_day,
            f"{provider_rule.provider_name} reports its daily allowance used up "
            f"({provider_rule.remaining_allowance_header} = {remaining}); its routes resume on the next UTC day",
        )
        return next_utc_day

    def _log(self, record: OutboundRequestRecord, provider_rule: ProviderRule) -> None:
        secret_parameter_names = (
            frozenset({provider_rule.credential_name})
            if provider_rule.credential_kind == CREDENTIAL_KIND_QUERY_PARAMETER
            else frozenset()
        )
        record_outbound_request(self._connection, record, secret_parameter_names, self._credentials.all_secret_values())

    def _redact(self, text: str) -> str:
        for secret_value in self._credentials.all_secret_values():
            text = text.replace(secret_value, "[redacted]")
        return text


# --------------------------------------------------------------------------------------------------------------------
# Module helpers
# --------------------------------------------------------------------------------------------------------------------


def _spacing_of(provider_rule: ProviderRule, operation_rule: OperationRule) -> float:
    """The spacing that applies between two requests of the operation."""
    return max(provider_rule.minimum_seconds_between_requests, operation_rule.minimum_seconds_between_requests or 0.0)


def _parse_scheme_and_value(provider_id: str) -> NormalizedIdentifier:
    if not isinstance(provider_id, str) or ":" not in provider_id:
        raise SourceAccessDenied(f"provider id {provider_id!r} must be 'scheme:value'")
    scheme, _, value = provider_id.partition(":")
    try:
        return normalize_identifier(scheme, value)
    except SourceInputError as invalid_identifier:
        raise SourceAccessDenied(f"invalid provider id: {invalid_identifier}") from None


def _serialize_json_body(provider_request: ProviderRequest) -> bytes:
    if not provider_request.json_body:
        return b""
    return json.dumps(
        {name: list(values) for name, values in provider_request.json_body}, ensure_ascii=True, separators=(",", ":")
    ).encode("ascii")


def _require_request_within_rule(provider_request: ProviderRequest, operation_rule: OperationRule) -> None:
    if provider_request.method != operation_rule.method:
        raise SourceAccessDenied(
            f"{operation_rule.describe()}: method {provider_request.method} is not allowed by the provider rules"
        )
    for body_field_name, body_values in provider_request.json_body:
        if body_field_name not in operation_rule.json_body_field_names:
            raise SourceAccessDenied(
                f"{operation_rule.describe()}: body field '{body_field_name}' is not allowed by the provider rules"
            )
        if not isinstance(body_values, tuple) or any(
            not isinstance(value, str) or not value or not all(character.isprintable() for character in value)
            for value in body_values
        ):
            raise SourceAccessDenied(
                f"{operation_rule.describe()}: body field '{body_field_name}' is not a list of ids"
            )
    if _has_dot_segment(provider_request.path):
        raise SourceAccessDenied(
            f"{operation_rule.describe()}: path '{provider_request.path}' has a '.' or '..' segment, so the path "
            "sent would differ from the path the provider rules were checked against"
        )
    if not operation_rule.path_pattern.fullmatch(provider_request.path):
        raise SourceAccessDenied(
            f"{operation_rule.describe()}: path '{provider_request.path}' is not allowed by the provider rules"
        )
    parameter_names = {name for name, _ in provider_request.query_parameters}
    disallowed_names = parameter_names - operation_rule.query_parameter_names
    if disallowed_names:
        raise SourceAccessDenied(
            f"{operation_rule.describe()}: query {'parameter' if len(disallowed_names) == 1 else 'parameters'} {sorted(disallowed_names)} {'is' if len(disallowed_names) == 1 else 'are'} "
            "not allowed by the provider rules"
        )
    value_patterns = dict(operation_rule.query_parameter_value_patterns)
    for name, value in provider_request.query_parameters:
        if any(not character.isprintable() for character in value):
            raise SourceAccessDenied(f"{operation_rule.describe()}: parameter '{name}' contains control characters")
        if name in value_patterns and not value_patterns[name].fullmatch(value):
            raise SourceAccessDenied(
                f"{operation_rule.describe()}: the value of parameter '{name}' is not allowed by the provider rules"
            )
    for header_name, header_value in provider_request.request_headers:
        if header_name.lower() not in operation_rule.request_header_names:
            raise SourceAccessDenied(
                f"{operation_rule.describe()}: request header '{header_name}' is not allowed by the provider rules"
            )
        if any(not character.isprintable() for character in header_value):
            raise SourceAccessDenied(f"{operation_rule.describe()}: header '{header_name}' contains control characters")


def _has_dot_segment(path: str) -> bool:
    """True if a segment of `path` is '.' or '..', also percent-encoded: the HTTP client removes literal ones before
    sending, and a server may decode and resolve encoded ones, so the request would reach another path."""
    return any(urllib.parse.unquote(segment) in (".", "..") for segment in path.split("/"))


def _reported_cost(hop_result: HopResult, provider_rule: ProviderRule) -> float | None:
    """The cost the provider reported for this hop in its cost header, if it is a plausible number."""
    if provider_rule.reported_cost_header is None:
        return None
    for header_name, header_value in hop_result.response_headers:
        if header_name == provider_rule.reported_cost_header:
            try:
                reported_cost = float(header_value)
            except ValueError:
                return None
            return reported_cost if 0.0 <= reported_cost <= MAXIMUM_PLAUSIBLE_REQUEST_COST else None
    return None


def _reported_remaining_allowance(hop_result: HopResult, provider_rule: ProviderRule) -> float | None:
    """The remaining daily allowance the provider reported, if it reports one as a plausible number."""
    if provider_rule.remaining_allowance_header is None:
        return None
    for header_name, header_value in hop_result.response_headers:
        if header_name == provider_rule.remaining_allowance_header:
            try:
                remaining = float(header_value)
            except ValueError:
                return None
            return remaining if math.isfinite(remaining) and remaining >= 0.0 else None
    return None


def _exposed_response_headers(hop_result: HopResult, operation_rule: OperationRule) -> dict[str, str]:
    """Only the response headers the operation rule names (lowercase keys), e.g. Zotero's Last-Modified-Version."""
    return {name: value for name, value in hop_result.response_headers if name in operation_rule.response_header_names}


def _without_credential(
    query_parameters: tuple[tuple[str, str], ...], provider_rule: ProviderRule
) -> tuple[tuple[str, str], ...]:
    if provider_rule.credential_kind != CREDENTIAL_KIND_QUERY_PARAMETER:
        return query_parameters
    return tuple((name, value) for name, value in query_parameters if name != provider_rule.credential_name)
