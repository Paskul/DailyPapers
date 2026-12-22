"""Build provider requests from validated inputs only: catalog queries, normalized identifiers, internal ids.

Every function returns a ProviderRequest (provider, operation, path, query). The gateway then checks it against the
read-only provider rules before anything is sent, so a builder bug cannot widen access either. Nothing here accepts
free text from papers, notes, or the model; the only free text is a public phrase from the approved query catalog,
which is URL-encoded as a parameter value.
"""

from __future__ import annotations

import re
import urllib.parse
from dataclasses import dataclass
from datetime import date
from enum import StrEnum

from paperwatch.core.errors import SourceAccessDenied
from paperwatch.core.scholarly_identifiers import (
    ARXIV_SCHEME,
    DOI_SCHEME,
    OPENALEX_SCHEME,
    SEMANTIC_SCHOLAR_SCHEME,
    NormalizedIdentifier,
)
from paperwatch.providers.public_query_catalog import QUERY_KIND_CATEGORY, QUERY_KIND_KEYWORDS, PublicQuery

OPERATION_SEARCH = "search"
OPERATION_FEED = "feed"
OPERATION_GET_WORK = "get_work"
OPERATION_GET_WORKS = "get_works"
OPERATION_GET_HTML = "get_html"
OPERATION_GET_TEXT = "get_text"
OPERATION_LIST_SEED_ITEMS = "list_seed_items"
OPERATION_CITING_WORKS = "citing_works"
OPERATION_SEMANTIC_SEARCH = "semantic_search"
OPERATION_RELATED_WORKS = "related_works"
OPERATION_RECOMMENDATIONS = "recommendations"
OPERATION_REFERENCE_LISTS = "reference_lists"

MAXIMUM_ARXIV_START_OFFSET = 100_000
OPENALEX_CURSOR_PATTERN = re.compile(r"^(\*|[A-Za-z0-9+/=_-]{1,1024})$")
EARLIEST_PUBLICATION_YEAR = 1900
ARXIV_CATEGORY_PATTERN = re.compile(r"^[a-z][a-z-]*(\.[A-Za-z][A-Za-z-]*)?$")
ENTITY_TAG_PATTERN = re.compile(r'^(W/)?"?[A-Za-z0-9._:+/=-]{1,200}"?$')  # an HTTP ETag as the server sent it
# Only the fields the OpenAlex parser reads (paperwatch.providers.openalex_works); a smaller, cheaper response.
OPENALEX_SELECTED_FIELDS = (
    "id,doi,display_name,title,publication_date,publication_year,authorships,"
    "abstract_inverted_index,ids,locations,is_retracted,type,language,cited_by_count"
)


@dataclass(frozen=True)
class ProviderRequest:
    provider_name: str
    operation: str
    path: str  # percent-encoded
    query_parameters: tuple[tuple[str, str], ...] = ()
    request_headers: tuple[tuple[str, str], ...] = ()  # e.g. a conditional header; names must be allowed by the rules
    # A POST operation's JSON body: named lists of identifiers, e.g. (("positivePaperIds", ("ARXIV:1706.03762",)),).
    # Its presence makes the request a POST; the rules must allow the method and every name.
    json_body: tuple[tuple[str, tuple[str, ...]], ...] = ()

    @property
    def method(self) -> str:
        return "POST" if self.json_body else "GET"


class SearchResultOrder(StrEnum):
    """How a provider orders search results. Only these fixed values can reach a request.

    PROVIDER_DEFAULT  arXiv: newest submission first (complete paging of a date window); OpenAlex: relevance.
    RELEVANCE         best text match first (arXiv sortBy=relevance; OpenAlex's default for `search`).
    MOST_CITED        most cited first. OpenAlex: the EXACT phrase in title or abstract
                      (filter title_and_abstract.search:"<phrase>") sorted by cited_by_count. The plain `search`
                      parameter also matches full text loosely, so sorting it by citations returns famous but
                      unrelated papers (checked live 2026-11-19). arXiv has no citation data, so it uses relevance.
    """

    PROVIDER_DEFAULT = "provider_default"
    RELEVANCE = "relevance"
    MOST_CITED = "most_cited"


@dataclass(frozen=True)
class PublicationWindow:
    """An inclusive date range for a dated search (missed releases, year bands of the historical search)."""

    first_date: date
    last_date: date

    def __post_init__(self) -> None:
        if not (EARLIEST_PUBLICATION_YEAR <= self.first_date.year and self.first_date <= self.last_date):
            raise SourceAccessDenied(f"invalid publication window {self.first_date} .. {self.last_date}")


# --------------------------------------------------------------------------------------------------------------------
# search(topic_query_id, cursor)
# --------------------------------------------------------------------------------------------------------------------


def build_search_request(
    public_query: PublicQuery,
    cursor: str | None,
    page_size: int,
    publication_window: PublicationWindow | None = None,
    result_order: SearchResultOrder = SearchResultOrder.PROVIDER_DEFAULT,
) -> ProviderRequest:
    result_order = SearchResultOrder(result_order)  # refuses anything but the fixed values
    if public_query.provider_name == "arxiv":
        return _build_arxiv_search_request(public_query, cursor, page_size, publication_window, result_order)
    if public_query.provider_name == "openalex":
        return _build_openalex_search_request(public_query, cursor, page_size, publication_window, result_order)
    raise SourceAccessDenied(f"provider '{public_query.provider_name}' has no search operation")


def _build_arxiv_search_request(
    public_query: PublicQuery,
    cursor: str | None,
    page_size: int,
    publication_window: PublicationWindow | None,
    result_order: SearchResultOrder,
) -> ProviderRequest:
    if public_query.query_kind == QUERY_KIND_KEYWORDS:
        phrase_without_quotes = public_query.public_value.replace('"', " ").strip()
        search_expression = f'all:"{phrase_without_quotes}"'
    elif public_query.query_kind == QUERY_KIND_CATEGORY:
        search_expression = f"cat:{public_query.public_value}"
    else:
        raise SourceAccessDenied(f"arXiv cannot search query kind '{public_query.query_kind}'")
    if publication_window is not None:
        search_expression = (
            f"({search_expression}) AND submittedDate:"
            f"[{publication_window.first_date:%Y%m%d}0000 TO {publication_window.last_date:%Y%m%d}2359]"
        )
    start_offset = _parse_arxiv_start_offset(cursor)
    return ProviderRequest(
        "arxiv",
        OPERATION_SEARCH,
        "/api/query",
        (
            ("search_query", search_expression),
            ("start", str(start_offset)),
            ("max_results", str(page_size)),
            ("sortBy", "submittedDate" if result_order == SearchResultOrder.PROVIDER_DEFAULT else "relevance"),
            ("sortOrder", "descending"),
        ),
    )


def _build_openalex_search_request(
    public_query: PublicQuery,
    cursor: str | None,
    page_size: int,
    publication_window: PublicationWindow | None,
    result_order: SearchResultOrder,
) -> ProviderRequest:
    if public_query.query_kind != QUERY_KIND_KEYWORDS:
        raise SourceAccessDenied(f"OpenAlex cannot search query kind '{public_query.query_kind}'")
    openalex_cursor = cursor or "*"
    if not OPENALEX_CURSOR_PATTERN.match(openalex_cursor):
        raise SourceAccessDenied("OpenAlex cursor has an unexpected form; refusing to send it")
    query_parameters = [("per-page", str(page_size)), ("cursor", openalex_cursor), ("select", OPENALEX_SELECTED_FIELDS)]
    filter_parts = []
    if result_order == SearchResultOrder.MOST_CITED:
        filter_parts.append(f'title_and_abstract.search:"{_phrase_safe_inside_openalex_filter(public_query)}"')
        query_parameters.append(("sort", "cited_by_count:desc"))
    else:
        query_parameters.insert(0, ("search", public_query.public_value))
    if publication_window is not None:
        filter_parts += [
            f"from_publication_date:{publication_window.first_date.isoformat()}",
            f"to_publication_date:{publication_window.last_date.isoformat()}",
        ]
    if filter_parts:
        query_parameters.append(("filter", ",".join(filter_parts)))
    return ProviderRequest("openalex", OPERATION_SEARCH, "/works", tuple(query_parameters))


def _phrase_safe_inside_openalex_filter(public_query: PublicQuery) -> str:
    """The approved phrase with the characters that have meaning in an OpenAlex filter (',' '|' '"' ':') removed."""
    cleaned_phrase = " ".join(re.sub(r'[,|":]', " ", public_query.public_value).split())
    if not cleaned_phrase:
        raise SourceAccessDenied("the approved phrase is empty once filter syntax is removed")
    return cleaned_phrase


def build_category_feed_request(arxiv_category: str, if_none_match_etag: str | None = None) -> ProviderRequest:
    """arXiv's Atom announcement feed of one category (rss.arxiv.org/atom/<category>), optionally conditional."""
    if not ARXIV_CATEGORY_PATTERN.match(arxiv_category):
        raise SourceAccessDenied(f"'{arxiv_category}' is not an arXiv category")
    request_headers: tuple[tuple[str, str], ...] = ()
    if if_none_match_etag is not None:
        if not ENTITY_TAG_PATTERN.match(if_none_match_etag):
            raise SourceAccessDenied("stored feed ETag has an unexpected form; refusing to send it")
        request_headers = (("If-None-Match", if_none_match_etag),)
    return ProviderRequest("arxiv", OPERATION_FEED, f"/atom/{arxiv_category}", (), request_headers)


def _parse_arxiv_start_offset(cursor: str | None) -> int:
    if cursor is None:
        return 0
    if not cursor.isdigit() or int(cursor) > MAXIMUM_ARXIV_START_OFFSET:
        raise SourceAccessDenied(f"arXiv cursor must be a start offset 0..{MAXIMUM_ARXIV_START_OFFSET}")
    return int(cursor)


# --------------------------------------------------------------------------------------------------------------------
# get_work(provider_id)
# --------------------------------------------------------------------------------------------------------------------


def build_get_work_request(identifier: NormalizedIdentifier) -> ProviderRequest:
    """Metadata of one work. arXiv ids go to arXiv; OpenAlex ids and DOIs go to OpenAlex."""
    if identifier.scheme == ARXIV_SCHEME:
        versioned_id = identifier.value + (f"v{identifier.version_number}" if identifier.version_number else "")
        return ProviderRequest("arxiv", OPERATION_GET_WORK, "/api/query", (("id_list", versioned_id),))
    if identifier.scheme == OPENALEX_SCHEME:
        return ProviderRequest("openalex", OPERATION_GET_WORK, f"/works/{identifier.value}")
    if identifier.scheme == DOI_SCHEME:
        return ProviderRequest(
            "openalex", OPERATION_GET_WORK, f"/works/doi:{urllib.parse.quote(identifier.value, safe='/')}"
        )
    raise SourceAccessDenied(f"no provider lookup exists for '{identifier.scheme}' identifiers")


# --------------------------------------------------------------------------------------------------------------------
# get_works(openalex ids)  (the works a reviewed paper cites)
# --------------------------------------------------------------------------------------------------------------------

MAXIMUM_OPENALEX_IDS_PER_REQUEST = 100  # OpenAlex: up to 100 values in one OR filter, at most 100 results per page


def build_get_works_request(openalex_identifiers: list[NormalizedIdentifier]) -> ProviderRequest:
    """One request for the metadata of up to 100 works: filter=openalex:W1|W2|..., the parser's fields only."""
    if not 1 <= len(openalex_identifiers) <= MAXIMUM_OPENALEX_IDS_PER_REQUEST:
        raise SourceAccessDenied(f"a works lookup takes 1 to {MAXIMUM_OPENALEX_IDS_PER_REQUEST} ids")
    if any(
        identifier.scheme != OPENALEX_SCHEME or not re.fullmatch(r"W\d+", identifier.value)
        for identifier in openalex_identifiers
    ):
        raise SourceAccessDenied("a works lookup accepts normalized OpenAlex work ids only")
    unique_work_ids = list(dict.fromkeys(identifier.value for identifier in openalex_identifiers))
    return ProviderRequest(
        "openalex",
        OPERATION_GET_WORKS,
        "/works",
        (
            ("filter", "openalex:" + "|".join(unique_work_ids)),
            ("per-page", str(len(unique_work_ids))),
            ("select", OPENALEX_SELECTED_FIELDS),
        ),
    )


# --------------------------------------------------------------------------------------------------------------------
# reference_lists(openalex ids)  (the reference lists of a topic's best candidates)
# --------------------------------------------------------------------------------------------------------------------

REFERENCE_LIST_FIELDS = "id,referenced_works"  # the work's id and the ids of the works it cites, nothing else


def build_reference_lists_request(openalex_identifiers: list[NormalizedIdentifier]) -> ProviderRequest:
    """One request for the reference lists of up to 100 works: filter=openalex:W1|W2|..., id and references only."""
    if not 1 <= len(openalex_identifiers) <= MAXIMUM_OPENALEX_IDS_PER_REQUEST:
        raise SourceAccessDenied(f"a reference-list request takes 1 to {MAXIMUM_OPENALEX_IDS_PER_REQUEST} ids")
    for identifier in openalex_identifiers:
        _require_openalex_work_identifier(identifier)
    unique_work_ids = list(dict.fromkeys(identifier.value for identifier in openalex_identifiers))
    return ProviderRequest(
        "openalex",
        OPERATION_REFERENCE_LISTS,
        "/works",
        (
            ("filter", "openalex:" + "|".join(unique_work_ids)),
            ("per-page", str(len(unique_work_ids))),
            ("select", REFERENCE_LIST_FIELDS),
        ),
    )


# --------------------------------------------------------------------------------------------------------------------
# get_html(known_edition_id) and get_text(known_edition_id)
# --------------------------------------------------------------------------------------------------------------------


def build_get_html_request(edition_identifier: NormalizedIdentifier) -> ProviderRequest:
    """arXiv's HTML version of exactly one VERSIONED arXiv edition."""
    if edition_identifier.scheme != ARXIV_SCHEME:
        raise SourceAccessDenied(f"no permitted HTML route for '{edition_identifier.scheme}' editions")
    return ProviderRequest("arxiv", OPERATION_GET_HTML, f"/html/{_versioned_arxiv_id(edition_identifier)}")


def build_get_text_request(edition_identifier: NormalizedIdentifier) -> ProviderRequest:
    """The text of exactly one edition: a VERSIONED arXiv PDF, or an OpenAlex content PDF."""
    if edition_identifier.scheme == ARXIV_SCHEME:
        return ProviderRequest("arxiv", OPERATION_GET_TEXT, f"/pdf/{_versioned_arxiv_id(edition_identifier)}")
    if edition_identifier.scheme == OPENALEX_SCHEME:
        return ProviderRequest("openalex", OPERATION_GET_TEXT, f"/works/{edition_identifier.value}.pdf")
    raise SourceAccessDenied(f"no permitted text route for '{edition_identifier.scheme}' editions")


def _versioned_arxiv_id(edition_identifier: NormalizedIdentifier) -> str:
    if edition_identifier.version_number is None:
        raise SourceAccessDenied(
            f"arXiv edition {edition_identifier.value} has no version; only a versioned "
            "file identifies the exact text that will be read"
        )
    return f"{edition_identifier.value}v{edition_identifier.version_number}"


# --------------------------------------------------------------------------------------------------------------------
# list_seed_items(collection_key, start)  (Zotero)
# --------------------------------------------------------------------------------------------------------------------


def build_seed_items_request(
    *,
    library_type: str,
    library_id: str,
    collection_key: str,
    start: int,
    page_size: int,
    if_modified_since_library_version: int | None = None,
) -> ProviderRequest:
    """One page of the top-level items of one approved collection: bibliographic data only.

    Pages are ordered by date added (oldest first) so paging is stable while the library version stays the same.
    With `if_modified_since_library_version`, Zotero answers 304 Not Modified if nothing in the library changed.
    """
    if library_type not in ("user", "group") or not library_id.isdigit() or start < 0:
        raise SourceAccessDenied("invalid Zotero library or paging values")
    # "-attachment || note" asks Zotero to leave out attachments and notes; the seed parser
    # (paperwatch.providers.zotero_items) still drops any note or attachment item it receives.
    query_parameters = (
        ("format", "json"),
        ("include", "data"),
        ("itemType", "-attachment || note"),
        ("sort", "dateAdded"),
        ("direction", "asc"),
        ("start", str(start)),
        ("limit", str(page_size)),
    )
    request_headers: tuple[tuple[str, str], ...] = ()
    if if_modified_since_library_version is not None:
        if isinstance(if_modified_since_library_version, bool) or int(if_modified_since_library_version) < 0:
            raise SourceAccessDenied("invalid Zotero library version")
        request_headers = (("If-Modified-Since-Version", str(int(if_modified_since_library_version))),)
    return ProviderRequest(
        "zotero",
        OPERATION_LIST_SEED_ITEMS,
        f"/{library_type}s/{library_id}/collections/{collection_key}/items/top",
        query_parameters,
        request_headers,
    )


# --------------------------------------------------------------------------------------------------------------------
# citing_works(openalex work id, window)  (works that cite a catalogued work, newest first)
# --------------------------------------------------------------------------------------------------------------------

CITING_WORKS_PAGE_SIZE = 100  # one filtered list page costs the same whatever its size, so take the largest
OPENALEX_BASIC_PAGING_RESULT_LIMIT = 10_000  # OpenAlex serves `page` only while page * per-page <= 10,000
OPENALEX_WORK_ID_VALUE_PATTERN = re.compile(r"^W[0-9]{1,15}$")


@dataclass(frozen=True)
class CitingWorksWindow:
    """Which page of a work's citing works to ask for: publication dates (both inclusive, either open) and a page
    number within that window. Results come newest first, so a walk moves `latest_date` back instead of paging deep,
    which keeps paging stable while new citing works appear and needs no cursor (cursors need an API key)."""

    earliest_date: date | None = None
    latest_date: date | None = None
    page_number: int = 1

    def __post_init__(self) -> None:
        maximum_page_number = OPENALEX_BASIC_PAGING_RESULT_LIMIT // CITING_WORKS_PAGE_SIZE
        if isinstance(self.page_number, bool) or not 1 <= self.page_number <= maximum_page_number:
            raise SourceAccessDenied(f"citing-works page number must be 1..{maximum_page_number}")
        for window_date in (self.earliest_date, self.latest_date):
            if window_date is not None and window_date.year < EARLIEST_PUBLICATION_YEAR:
                raise SourceAccessDenied(f"invalid citing-works date {window_date}")
        if self.earliest_date and self.latest_date and self.earliest_date > self.latest_date:
            raise SourceAccessDenied(f"invalid citing-works window {self.earliest_date} .. {self.latest_date}")


def build_citing_works_request(cited_work: NormalizedIdentifier, window: CitingWorksWindow) -> ProviderRequest:
    """One page of the works that cite `cited_work` (filter cites:W...), newest publication first."""
    _require_openalex_work_identifier(cited_work)
    filter_parts = [f"cites:{cited_work.value}"]
    if window.earliest_date is not None:
        filter_parts.append(f"from_publication_date:{window.earliest_date.isoformat()}")
    if window.latest_date is not None:
        filter_parts.append(f"to_publication_date:{window.latest_date.isoformat()}")
    return ProviderRequest(
        "openalex",
        OPERATION_CITING_WORKS,
        "/works",
        (
            ("filter", ",".join(filter_parts)),
            ("sort", "publication_date:desc"),
            ("per-page", str(CITING_WORKS_PAGE_SIZE)),
            ("page", str(window.page_number)),
            ("select", OPENALEX_SELECTED_FIELDS),
        ),
    )


# --------------------------------------------------------------------------------------------------------------------
# semantic_search(query id)  (OpenAlex embedding search for one approved phrase)
# --------------------------------------------------------------------------------------------------------------------

SEMANTIC_SEARCH_RESULT_LIMIT = 50  # OpenAlex returns at most 50 results for a semantic search
MAXIMUM_SEMANTIC_SEARCH_CHARACTERS = 1_500  # longer input is answered with HTTP 400


def build_semantic_search_request(public_query: PublicQuery) -> ProviderRequest:
    """The 50 works nearest in meaning to one approved public phrase, best match first (no further pages exist)."""
    if public_query.provider_name != "openalex" or public_query.query_kind != QUERY_KIND_KEYWORDS:
        raise SourceAccessDenied(
            f"semantic search takes an approved OpenAlex phrase, not '{public_query.provider_name}' "
            f"{public_query.query_kind}"
        )
    phrase = public_query.public_value.strip()
    if not phrase or len(phrase) > MAXIMUM_SEMANTIC_SEARCH_CHARACTERS:
        raise SourceAccessDenied(f"a semantic search phrase must be 1..{MAXIMUM_SEMANTIC_SEARCH_CHARACTERS} characters")
    return ProviderRequest(
        "openalex",
        OPERATION_SEMANTIC_SEARCH,
        "/works",
        (
            ("search.semantic", phrase),
            ("per-page", str(SEMANTIC_SEARCH_RESULT_LIMIT)),
            ("select", OPENALEX_SELECTED_FIELDS),
        ),
    )


# --------------------------------------------------------------------------------------------------------------------
# related_works(openalex work id)
# --------------------------------------------------------------------------------------------------------------------

RELATED_WORKS_RESULT_LIMIT = 10  # OpenAlex keeps at most 10 related works per work


def build_related_works_request(work: NormalizedIdentifier) -> ProviderRequest:
    """The works OpenAlex lists as related to `work` (filter related_to:W...), in one request with their metadata."""
    _require_openalex_work_identifier(work)
    return ProviderRequest(
        "openalex",
        OPERATION_RELATED_WORKS,
        "/works",
        (
            ("filter", f"related_to:{work.value}"),
            ("per-page", str(RELATED_WORKS_RESULT_LIMIT)),
            ("select", OPENALEX_SELECTED_FIELDS),
        ),
    )


def _require_openalex_work_identifier(identifier: NormalizedIdentifier) -> None:
    if identifier.scheme != OPENALEX_SCHEME or not OPENALEX_WORK_ID_VALUE_PATTERN.match(identifier.value):
        raise SourceAccessDenied(f"'{identifier.scheme_and_value}' is not a normalized OpenAlex work id")


# --------------------------------------------------------------------------------------------------------------------
# recommendations(positive ids, negative ids)  (Semantic Scholar)
# --------------------------------------------------------------------------------------------------------------------

MAXIMUM_RECOMMENDATION_EXAMPLES = 50  # positive and negative example papers, each
MAXIMUM_RECOMMENDATIONS = 100  # the API allows up to 500; more than a day's screening needs is not useful
# Only the fields the Semantic Scholar parser reads (paperwatch.providers.semantic_scholar_papers).
SEMANTIC_SCHOLAR_SELECTED_FIELDS = (
    "paperId,externalIds,title,abstract,year,publicationDate,citationCount,authors,publicationTypes"
)
SEMANTIC_SCHOLAR_ID_PREFIX_BY_SCHEME = {ARXIV_SCHEME: "ARXIV:", DOI_SCHEME: "DOI:", SEMANTIC_SCHOLAR_SCHEME: ""}


def build_recommendations_request(
    positive_examples: list[NormalizedIdentifier], negative_examples: list[NormalizedIdentifier], limit: int
) -> ProviderRequest:
    """Papers like the positive examples and unlike the negative ones (POST /recommendations/v1/papers/).

    Examples are arXiv ids, DOIs, or Semantic Scholar paper ids, sent in the forms the API documents
    ('ARXIV:1706.03762', 'DOI:10.18653/v1/n19-1423', or the bare 40-hex id). A paper cannot be both."""
    if not 1 <= len(positive_examples) <= MAXIMUM_RECOMMENDATION_EXAMPLES:
        raise SourceAccessDenied(f"recommendations take 1 to {MAXIMUM_RECOMMENDATION_EXAMPLES} positive examples")
    if len(negative_examples) > MAXIMUM_RECOMMENDATION_EXAMPLES:
        raise SourceAccessDenied(f"recommendations take at most {MAXIMUM_RECOMMENDATION_EXAMPLES} negative examples")
    if isinstance(limit, bool) or not 1 <= limit <= MAXIMUM_RECOMMENDATIONS:
        raise SourceAccessDenied(f"recommendations limit must be 1..{MAXIMUM_RECOMMENDATIONS}")
    positive_ids = _semantic_scholar_example_ids(positive_examples)
    negative_ids = _semantic_scholar_example_ids(negative_examples)
    if set(positive_ids) & set(negative_ids):
        raise SourceAccessDenied("a paper cannot be both a positive and a negative example")
    return ProviderRequest(
        "semanticscholar",
        OPERATION_RECOMMENDATIONS,
        "/recommendations/v1/papers/",
        (("fields", SEMANTIC_SCHOLAR_SELECTED_FIELDS), ("limit", str(limit))),
        json_body=(("positivePaperIds", positive_ids), ("negativePaperIds", negative_ids)),
    )


def _semantic_scholar_example_ids(examples: list[NormalizedIdentifier]) -> tuple[str, ...]:
    example_ids: list[str] = []
    for example in examples:
        if example.scheme not in SEMANTIC_SCHOLAR_ID_PREFIX_BY_SCHEME:
            raise SourceAccessDenied(f"Semantic Scholar takes arXiv, DOI, or its own ids, not '{example.scheme}'")
        if example.scheme == DOI_SCHEME and not re.fullmatch(r"10\.[0-9]{4,9}/[\x21-\x7e]+", example.value):
            raise SourceAccessDenied(f"DOI '{example.value}' contains characters that cannot be sent")
        example_ids.append(SEMANTIC_SCHOLAR_ID_PREFIX_BY_SCHEME[example.scheme] + example.value)
    return tuple(dict.fromkeys(example_ids))
