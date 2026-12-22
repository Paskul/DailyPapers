"""Fake arXiv (feeds, legacy API, HTML versions, PDFs), OpenAlex (works), and Semantic Scholar behind one httpx.MockTransport.

The fakes follow the real formats checked against live responses on 2026-11-19: the Atom announcement feed at
rss.arxiv.org/atom/<category> (with ETag), export.arxiv.org/api/query with opensearch paging and submittedDate
windows, and api.openalex.org/works with cursor paging and publication-date filters. For references it also serves
single works (/works/W123, /works/doi:...) with their `referenced_works`, and id batches (filter=openalex:W1|W2).
For wider discovery it serves citing works (filter=cites:W, newest first, `page` paging), related works
(filter=related_to:W), and semantic search (search.semantic), each with the cost header OpenAlex sends, and
Semantic Scholar's recommendations (POST /recommendations/v1/papers/ with example ids).
All paper text is synthetic.
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any
from xml.sax.saxutils import escape

import httpx

PUBLIC_ADDRESS = "93.184.216.34"
ARXIV_API_QUERY_PATTERN = re.compile(
    r"^\((?:cat:(?P<category>[^)\s]+)|all:\"(?P<phrase>[^\"]+)\")\)(?: AND submittedDate:\[(?P<first>\d{8})\d{4} TO "
    r"(?P<last>\d{8})\d{4}\])?$"
)


@dataclass
class FakeArxivPaper:
    arxiv_id: str  # base id, e.g. "2611.00001"
    title: str
    abstract: str
    submitted_on: date  # v1 submission
    categories: tuple[str, ...] = ("cs.RO",)
    version_number: int = 1
    updated_on: date | None = None  # this version's date
    comment: str = ""
    doi: str = ""
    authors: tuple[str, ...] = ("A. Synthetic", "B. Example")

    @property
    def versioned_id(self) -> str:
        return f"{self.arxiv_id}v{self.version_number}"


@dataclass
class FeedItem:
    paper: FakeArxivPaper
    announce_type: str  # new | cross | replace | replace-cross


@dataclass
class FakeOpenAlexWork:
    work_id: str  # "W123"
    title: str
    abstract: str
    publication_date: date
    visible_from: datetime | None = None  # late indexing: invisible before this moment
    doi: str = ""
    arxiv_id: str = ""  # an arXiv location of the same work
    is_retracted: bool = False
    cited_by_count: int = 0
    referenced_work_ids: tuple[str, ...] = ()  # the works this work cites ("W2", ...)
    related_work_ids: tuple[str, ...] = ()  # what OpenAlex lists as related works
    work_type: str | None = "article"  # OpenAlex `type`; None leaves the field out
    language: str | None = "en"  # OpenAlex `language`; None leaves the field out (unknown)


@dataclass
class FakeSemanticScholarPaper:
    paper_id: str  # 40 hexadecimal digits
    title: str
    abstract: str = "SYNTHETIC recommended paper."
    arxiv_id: str = ""
    doi: str = ""
    publication_date: date | None = None
    citation_count: int = 0
    publication_types: tuple[str, ...] | None = None  # Semantic Scholar `publicationTypes`; None: null


@dataclass
class FakePaperProviders:
    current_time: Callable[[], datetime] | None = None  # returns the test's "now" (for OpenAlex late indexing)
    arxiv_papers: list[FakeArxivPaper] = field(default_factory=list)
    arxiv_html_pages: dict[str, bytes] = field(default_factory=dict)  # versioned id -> page; others answer 404
    feeds: dict[str, tuple[date, list[FeedItem]]] = field(default_factory=dict)  # category -> (announced, items)
    openalex_works: list[FakeOpenAlexWork] = field(default_factory=list)
    # Semantic Scholar: the papers it recommends, best first, and the example ids it knows (others answer 404)
    semantic_scholar_recommendations: list[FakeSemanticScholarPaper] = field(default_factory=list)
    semantic_scholar_known_example_ids: set[str] | None = None  # None: every example is known
    failures_remaining: dict[tuple[str, str], int] = field(default_factory=dict)  # (host, start or cursor) -> count
    # (host, path prefix) -> HTTP statuses answered, one per request, before the normal answer (e.g. [429] for a pause)
    statuses_before_success: dict[tuple[str, str], list[int]] = field(default_factory=dict)
    # HTTP statuses answered to OpenAlex semantic searches, one per request, before the normal answer (the other
    # OpenAlex operations share the path /works and are not affected)
    semantic_search_statuses: list[int] = field(default_factory=list)
    sent_requests: list[httpx.Request] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.transport = httpx.MockTransport(self._respond)

    # ---- routing --------------------------------------------------------------------------------------------------
    def _respond(self, request: httpx.Request) -> httpx.Response:
        self.sent_requests.append(request)
        paging_value = request.url.params.get("start") or request.url.params.get("cursor") or ""
        if self.failures_remaining.get((request.url.host, paging_value), 0) > 0:
            self.failures_remaining[(request.url.host, paging_value)] -= 1
            return _streamed(503, {"content-type": "text/plain"}, b"temporarily unavailable")
        for (host, path_prefix), statuses in self.statuses_before_success.items():
            if request.url.host == host and request.url.path.startswith(path_prefix) and statuses:
                return _streamed(statuses.pop(0), {"content-type": "text/plain"}, b"rate limited")
        if request.url.host == "rss.arxiv.org":
            return self._feed(request)
        if request.url.host == "export.arxiv.org" and request.url.path == "/api/query":
            return self._arxiv_api(request)
        if request.url.host == "export.arxiv.org" and request.url.path.startswith("/html/"):
            page = self.arxiv_html_pages.get(request.url.path.removeprefix("/html/"))
            if page is not None:
                return _streamed(200, {"content-type": "text/html; charset=utf-8"}, page)
        if request.url.host == "export.arxiv.org" and request.url.path.startswith("/pdf/"):
            return _streamed(
                200, {"content-type": "application/pdf"}, b"%PDF-1.4 synthetic " + request.url.path.encode()
            )
        if request.url.host == "api.openalex.org":
            return self._openalex(request)
        if request.url.host == "api.semanticscholar.org" and request.method == "POST":
            return self._semantic_scholar_recommendations(request)
        return _streamed(404, {"content-type": "text/plain"}, b"not found")

    # ---- arXiv feed -----------------------------------------------------------------------------------------------
    def _feed(self, request: httpx.Request) -> httpx.Response:
        category = request.url.path.removeprefix("/atom/")
        announced_on, items = self.feeds.get(category, (None, []))
        feed_bytes = build_feed_xml(category, announced_on, items)
        entity_tag = '"' + hashlib.sha256(feed_bytes).hexdigest()[:32] + '"'
        if request.headers.get("If-None-Match") == entity_tag:
            return _streamed(304, {"ETag": entity_tag}, b"")
        return _streamed(200, {"content-type": "application/atom+xml", "ETag": entity_tag}, feed_bytes)

    # ---- arXiv legacy API -----------------------------------------------------------------------------------------
    def _arxiv_api(self, request: httpx.Request) -> httpx.Response:
        if "id_list" in request.url.params:  # get_work: one paper by its (optionally versioned) id
            wanted_id = re.sub(r"v\d+$", "", request.url.params["id_list"])
            found_papers = [paper for paper in self.arxiv_papers if paper.arxiv_id == wanted_id]
            return _streamed(
                200,
                {"content-type": "application/atom+xml; charset=utf-8"},
                build_api_page_xml(found_papers, len(found_papers), 0),
            )
        query_match = ARXIV_API_QUERY_PATTERN.match(request.url.params["search_query"])
        assert query_match, request.url.params["search_query"]
        matching_papers = [paper for paper in self.arxiv_papers if _arxiv_paper_matches(paper, query_match)]
        matching_papers.sort(key=lambda paper: (paper.submitted_on, paper.arxiv_id), reverse=True)
        start, page_size = int(request.url.params["start"]), int(request.url.params["max_results"])
        return _streamed(
            200,
            {"content-type": "application/atom+xml; charset=utf-8"},
            build_api_page_xml(matching_papers[start : start + page_size], len(matching_papers), start),
        )

    # ---- OpenAlex -------------------------------------------------------------------------------------------------
    def _openalex(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/works/"):
            return self._openalex_single_work(request.url.path.removeprefix("/works/"))
        filters = dict(part.split(":", 1) for part in request.url.params.get("filter", "").split(",") if part)
        if "openalex" in filters:  # a batch of known ids
            wanted_ids = filters["openalex"].split("|")
            document: dict[str, Any] = {
                "meta": {"count": 0, "next_cursor": None, "per_page": len(wanted_ids)},
                "results": [openalex_work_json(work) for work in self.openalex_works if work.work_id in wanted_ids],
            }
            document["meta"]["count"] = len(document["results"])
            return _openalex_list_response(document, OPENALEX_LIST_COST_USD)
        if "search.semantic" in request.url.params:
            if self.semantic_search_statuses:
                return _streamed(self.semantic_search_statuses.pop(0), {"content-type": "text/plain"}, b"")
            return self._openalex_semantic_search(request)
        if "cites" in filters or "related_to" in filters:
            return self._openalex_citation_list(request, filters)
        phrase = (request.url.params.get("search") or filters.get("title_and_abstract.search", "").strip('"')).lower()
        first_date = (
            date.fromisoformat(filters["from_publication_date"]) if "from_publication_date" in filters else date.min
        )
        last_date = date.fromisoformat(filters["to_publication_date"]) if "to_publication_date" in filters else date.max
        now = self.current_time() if self.current_time else None
        visible_works = [
            work
            for work in self.openalex_works
            if (work.visible_from is None or now is None or now >= work.visible_from)
            and first_date <= work.publication_date <= last_date
            and phrase in (work.title + " " + work.abstract).lower()
        ]
        if request.url.params.get("sort") == "cited_by_count:desc":
            visible_works.sort(key=lambda work: (-work.cited_by_count, work.work_id))
        page_size = int(request.url.params["per-page"])
        cursor = request.url.params["cursor"]
        start = 0 if cursor == "*" else int(cursor.removeprefix("page"))
        page_works = visible_works[start : start + page_size]
        next_cursor = f"page{start + page_size}" if start + page_size < len(visible_works) else None
        document = {
            "meta": {"count": len(visible_works), "next_cursor": next_cursor, "per_page": page_size},
            "results": [openalex_work_json(work) for work in page_works],
        }
        search_cost = OPENALEX_SEARCH_COST_USD if "search" in request.url.params else OPENALEX_LIST_COST_USD
        return _openalex_list_response(document, search_cost)

    def _openalex_semantic_search(self, request: httpx.Request) -> httpx.Response:
        """Synthetic "meaning": works sharing more words with the phrase rank higher; at most per-page (<= 50)."""
        phrase_words = set(request.url.params["search.semantic"].lower().split())
        now = self.current_time() if self.current_time else None
        scored_works = [
            (len(phrase_words & set((work.title + " " + work.abstract).lower().split())), work)
            for work in self.openalex_works
            if work.visible_from is None or now is None or now >= work.visible_from  # late indexing
        ]
        ranked_works = [work for score, work in sorted(scored_works, key=lambda pair: -pair[0]) if score > 0]
        page_works = ranked_works[: min(50, int(request.url.params["per-page"]))]
        document = {
            "meta": {"count": len(page_works), "per_page": len(page_works)},
            "results": [openalex_work_json(work) for work in page_works],
        }
        return _openalex_list_response(document, OPENALEX_SEARCH_COST_USD)

    def _openalex_citation_list(self, request: httpx.Request, filters: dict[str, str]) -> httpx.Response:
        """filter=cites:W (works citing W, newest first, date-windowed, `page` paging) or related_to:W."""
        if "related_to" in filters:
            target = next((work for work in self.openalex_works if work.work_id == filters["related_to"]), None)
            listed_works = [
                work for work in self.openalex_works if target is not None and work.work_id in target.related_work_ids
            ]
        else:
            listed_works = [work for work in self.openalex_works if filters["cites"] in work.referenced_work_ids]
        if "from_publication_date" in filters:
            listed_works = [
                work
                for work in listed_works
                if work.publication_date >= date.fromisoformat(filters["from_publication_date"])
            ]
        if "to_publication_date" in filters:
            listed_works = [
                work
                for work in listed_works
                if work.publication_date <= date.fromisoformat(filters["to_publication_date"])
            ]
        if request.url.params.get("sort") == "publication_date:desc":
            listed_works.sort(key=lambda work: (work.publication_date, work.work_id), reverse=True)
        page_size, page_number = int(request.url.params["per-page"]), int(request.url.params.get("page", "1"))
        page_works = listed_works[(page_number - 1) * page_size : page_number * page_size]
        document = {
            "meta": {"count": len(listed_works), "page": page_number, "per_page": page_size},
            "results": [openalex_work_json(work) for work in page_works],
        }
        return _openalex_list_response(document, OPENALEX_LIST_COST_USD)

    def _openalex_single_work(self, work_reference: str) -> httpx.Response:
        for work in self.openalex_works:
            if (
                work_reference == work.work_id
                or (work.doi and work_reference.lower() == f"doi:{work.doi}".lower())
                or (work.arxiv_id and work_reference.lower() == f"doi:10.48550/arxiv.{work.arxiv_id}".lower())
            ):
                return _streamed(
                    200, {"content-type": "application/json"}, json.dumps(openalex_work_json(work)).encode()
                )
        return _streamed(404, {"content-type": "application/json"}, b'{"error": "not found"}')

    # ---- Semantic Scholar -----------------------------------------------------------------------------------------
    def _semantic_scholar_recommendations(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        example_ids = body["positivePaperIds"] + body.get("negativePaperIds", [])
        if self.semantic_scholar_known_example_ids is not None and not set(example_ids) <= set(
            self.semantic_scholar_known_example_ids
        ):
            return _streamed(404, {"content-type": "application/json"}, b'{"error": "Paper not found"}')
        recommended = self.semantic_scholar_recommendations[: int(request.url.params.get("limit", "100"))]
        document = {"recommendedPapers": [semantic_scholar_paper_json(paper) for paper in recommended]}
        return _streamed(200, {"content-type": "application/json"}, json.dumps(document).encode())

    # ---- inspection -----------------------------------------------------------------------------------------------
    def requests_to(self, host: str, path_prefix: str = "") -> list[httpx.Request]:
        return [
            request
            for request in self.sent_requests
            if request.url.host == host and request.url.path.startswith(path_prefix)
        ]


def _arxiv_paper_matches(paper: FakeArxivPaper, query_match: re.Match) -> bool:
    if query_match["category"] and query_match["category"] not in paper.categories:
        return False
    if query_match["phrase"] and query_match["phrase"].lower() not in (paper.title + " " + paper.abstract).lower():
        return False
    if query_match["first"]:
        first_date = date.fromisoformat(query_match["first"])  # YYYYMMDD
        last_date = date.fromisoformat(query_match["last"])
        return first_date <= paper.submitted_on <= last_date
    return True


# --------------------------------------------------------------------------------------------------------------------
# Response bodies in the real formats
# --------------------------------------------------------------------------------------------------------------------


def build_feed_xml(category: str, announced_on: date | None, items: list[FeedItem]) -> bytes:
    announced_day = announced_on.isoformat() if announced_on is not None else ""
    entries = []
    for item in items:
        paper = item.paper
        entries.append(f"""
  <entry>
    <id>oai:arXiv.org:{paper.versioned_id}</id>
    <title>{escape(paper.title)}</title>
    <updated>{announced_day}T05:01:26.819743+00:00</updated>
    <link href="https://arxiv.org/abs/{paper.arxiv_id}"/>
    <summary>arXiv:{paper.versioned_id} Announce Type: {item.announce_type}
Abstract: {escape(paper.abstract)}</summary>
    {"".join(f'<category term="{escape(c)}"/>' for c in paper.categories)}
    <published>{announced_day}T00:00:00-05:00</published>
    <arxiv:announce_type>{item.announce_type}</arxiv:announce_type>
    <dc:rights>http://creativecommons.org/licenses/by/4.0/</dc:rights>
    {f"<arxiv:DOI>{escape(paper.doi)}</arxiv:DOI>" if paper.doi else ""}
    <dc:creator>{escape(", ".join(paper.authors))}</dc:creator>
  </entry>""")
    return f"""<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns:arxiv="http://arxiv.org/schemas/atom" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns="http://www.w3.org/2005/Atom" xml:lang="en-us">
  <id>http://rss.arxiv.org/atom/{category}</id>
  <title>{category} updates on arXiv.org</title>
  <updated>{(announced_on or date(2026, 1, 1)).isoformat()}T05:01:26.819627+00:00</updated>{"".join(entries)}
</feed>""".encode()


def build_api_page_xml(papers: list[FakeArxivPaper], total_results: int, start: int) -> bytes:
    entries = []
    for paper in papers:
        updated_on = paper.updated_on or paper.submitted_on
        entries.append(f"""
  <entry>
    <id>http://arxiv.org/abs/{paper.versioned_id}</id>
    <title>{escape(paper.title)}</title>
    <updated>{updated_on.isoformat()}T18:59:38Z</updated>
    <summary>{escape(paper.abstract)}</summary>
    {"".join(f'<category term="{escape(c)}" scheme="http://arxiv.org/schemas/atom"/>' for c in paper.categories)}
    <published>{paper.submitted_on.isoformat()}T18:59:38Z</published>
    {f"<arxiv:comment>{escape(paper.comment)}</arxiv:comment>" if paper.comment else ""}
    {f"<arxiv:doi>{escape(paper.doi)}</arxiv:doi>" if paper.doi else ""}
    {"".join(f"<author><name>{escape(name)}</name></author>" for name in paper.authors)}
  </entry>""")
    return f"""<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/" xmlns:arxiv="http://arxiv.org/schemas/atom" xmlns="http://www.w3.org/2005/Atom">
  <id>https://arxiv.org/api/synthetic</id>
  <title>arXiv Query</title>
  <opensearch:itemsPerPage>{len(papers)}</opensearch:itemsPerPage>
  <opensearch:totalResults>{total_results}</opensearch:totalResults>
  <opensearch:startIndex>{start}</opensearch:startIndex>{"".join(entries)}
</feed>""".encode()


def openalex_work_json(work: FakeOpenAlexWork) -> dict:
    abstract_words = work.abstract.split()
    inverted_index: dict[str, list[int]] = {}
    for position, word in enumerate(abstract_words):
        inverted_index.setdefault(word, []).append(position)
    locations = []
    if work.doi:
        locations.append(
            {
                "id": f"doi:{work.doi}",
                "doi": f"https://doi.org/{work.doi}",
                "landing_page_url": f"https://doi.org/{work.doi}",
                "pdf_url": None,
                "source": {"display_name": "Synthetic Journal"},
                "version": "publishedVersion",
            }
        )
    if work.arxiv_id:
        locations.append(
            {
                "landing_page_url": f"https://arxiv.org/abs/{work.arxiv_id}",
                "pdf_url": f"https://arxiv.org/pdf/{work.arxiv_id}",
                "source": {"display_name": "arXiv (Cornell University)"},
                "version": "submittedVersion",
            }
        )
        locations.append(
            {
                "id": f"doi:10.48550/arxiv.{work.arxiv_id}",
                "landing_page_url": f"https://doi.org/10.48550/arxiv.{work.arxiv_id}",
            }
        )
    return {
        "id": f"https://openalex.org/{work.work_id}",
        "doi": f"https://doi.org/{work.doi}" if work.doi else None,
        "display_name": work.title,
        "publication_date": work.publication_date.isoformat(),
        "publication_year": work.publication_date.year,
        **({"type": work.work_type} if work.work_type is not None else {}),
        **({"language": work.language} if work.language is not None else {}),
        "is_retracted": work.is_retracted,
        "cited_by_count": work.cited_by_count,
        "authorships": [{"author": {"display_name": "C. Synthetic"}}],
        "abstract_inverted_index": inverted_index,
        "ids": {
            "openalex": f"https://openalex.org/{work.work_id}",
            **({"doi": f"https://doi.org/{work.doi}"} if work.doi else {}),
        },
        "locations": locations,
        "referenced_works": [f"https://openalex.org/{work_id}" for work_id in work.referenced_work_ids],
    }


def semantic_scholar_paper_json(paper: FakeSemanticScholarPaper) -> dict:
    external_ids: dict[str, Any] = {"CorpusId": int(paper.paper_id[:6], 16)}
    if paper.arxiv_id:
        external_ids["ArXiv"] = paper.arxiv_id
    if paper.doi:
        external_ids["DOI"] = paper.doi
    return {
        "paperId": paper.paper_id,
        "externalIds": external_ids,
        "title": paper.title,
        "abstract": paper.abstract,
        "year": paper.publication_date.year if paper.publication_date else None,
        "publicationDate": paper.publication_date.isoformat() if paper.publication_date else None,
        "citationCount": paper.citation_count,
        "publicationTypes": list(paper.publication_types) if paper.publication_types is not None else None,
        "authors": [{"authorId": "1", "name": "D. Synthetic"}],
        "openAccessPdf": {"url": "https://example.org/unrequested.pdf"},  # sent unasked by the real API too
    }


OPENALEX_LIST_COST_USD = 0.0001  # what OpenAlex reports for a filtered list page (live response, 2026-12-18)
OPENALEX_SEARCH_COST_USD = 0.001  # ... and for a keyword or semantic search page


def _openalex_list_response(document: dict[str, Any], cost_usd: float) -> httpx.Response:
    document["meta"]["cost_usd"] = cost_usd
    return _streamed(
        200,
        {"content-type": "application/json", "X-RateLimit-Cost-USD": str(cost_usd)},
        json.dumps(document).encode(),
    )


def _streamed(status_code: int, headers: dict, content: bytes) -> httpx.Response:
    return httpx.Response(status_code, headers=headers, stream=httpx.ByteStream(content))


def search_windows_sent(requests: list[httpx.Request]) -> list[str]:
    """The submittedDate window (or OpenAlex filter) of each search request, in order."""
    windows = []
    for request in requests:
        query_text = request.url.params.get("search_query") or request.url.params.get("filter") or ""
        window_match = re.search(
            r"submittedDate:\[(\d{8})\d{4} TO (\d{8})\d{4}\]|from_publication_date:([\d-]+),"
            r"to_publication_date:([\d-]+)",
            urllib.parse.unquote(query_text),
        )
        windows.append("..".join(group for group in window_match.groups() if group) if window_match else "")
    return windows
