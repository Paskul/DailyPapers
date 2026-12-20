"""Names of discovery routes: how a paper was found. Every catalog sighting carries one (paper_discoveries.route).

A route is "<kind prefix>:<detail>", built only from approved public values (a category, a catalog query id) or
internal keys, never from paper text:
    arxiv-feed:cs.RO                                  arXiv's daily announcement feed of one category   (current)
    arxiv-recovery:cs.RO                              dated arXiv API search after a feed gap            (current)
    openalex-recent:<query id>                        OpenAlex search over a recent publication window   (current)
    history:<query id>                                the finite historical search of a topic            (historical)
    zotero-seed:<collection> / csl-seed:<file key>    the private seed library             (seed)
    topic-example:<topic id>                          an example paper a topic names, looked up by its id (seed)
    fixture:<file name>                               recorded fixtures for tests and replays            (fixture)
    research-branch:<query id>                        a gap search the research role chose               (historical)
    reference:<citing paper id>                       a work cited by a reviewed paper                    (reference)
    openalex-lookup:<paper id>                        a reviewed paper's own OpenAlex record              (reference)
    openalex-citing:<cited paper id>                  a work citing a catalogued paper                    (expansion)
    openalex-semantic:<query id>                      OpenAlex semantic search for an approved phrase     (expansion)
    openalex-related:<paper id>                       a work OpenAlex lists as related to a paper         (expansion)
    s2-recommended:<topic id>                         Semantic Scholar recommendation from example papers (expansion)
    core-reference:<topic id>                         a work cited by several of a topic's best candidates (expansion)
The paper's ORIGINAL route (papers.origin_route) is never rewritten, even when a later route raises its priority.
Current, historical and expansion routes count against the run's candidate safety limit
(collection.candidate_safety_limit_per_run, pipeline/candidate_budget.py); expansion routes are also bounded by their
own discovery settings, and every provider route by the providers' request and cost budgets. Reference routes are
bounded instead by the reference settings (papers fetched per run, ids per paper). Seed and fixture routes are the
operator's own input and are not counted.
"""

from __future__ import annotations

from enum import StrEnum

ARXIV_FEED_ROUTE_PREFIX = "arxiv-feed:"
ARXIV_RECOVERY_ROUTE_PREFIX = "arxiv-recovery:"
OPENALEX_RECENT_ROUTE_PREFIX = "openalex-recent:"
HISTORICAL_SEARCH_ROUTE_PREFIX = "history:"
FIXTURE_ROUTE_PREFIX = "fixture:"
RESEARCH_BRANCH_ROUTE_PREFIX = "research-branch:"
REFERENCE_ROUTE_PREFIX = "reference:"
OPENALEX_LOOKUP_ROUTE_PREFIX = "openalex-lookup:"
OPENALEX_CITING_ROUTE_PREFIX = "openalex-citing:"
OPENALEX_SEMANTIC_ROUTE_PREFIX = "openalex-semantic:"
OPENALEX_RELATED_ROUTE_PREFIX = "openalex-related:"
SEMANTIC_SCHOLAR_RECOMMENDATION_ROUTE_PREFIX = "s2-recommended:"
CORE_REFERENCE_ROUTE_PREFIX = "core-reference:"
# Discovery routes of catalogued seeds. A paper found ONLY by these routes is private to the user's library.
ZOTERO_SEED_ROUTE_PREFIX = "zotero-seed:"
CSL_JSON_SEED_ROUTE_PREFIX = "csl-seed:"
TOPIC_EXAMPLE_ROUTE_PREFIX = "topic-example:"
SEED_DISCOVERY_ROUTE_PREFIXES = (ZOTERO_SEED_ROUTE_PREFIX, CSL_JSON_SEED_ROUTE_PREFIX, TOPIC_EXAMPLE_ROUTE_PREFIX)

CURRENT_RELEASE_ROUTE_PREFIXES = (ARXIV_FEED_ROUTE_PREFIX, ARXIV_RECOVERY_ROUTE_PREFIX, OPENALEX_RECENT_ROUTE_PREFIX)
HISTORICAL_ROUTE_PREFIXES = (HISTORICAL_SEARCH_ROUTE_PREFIX, RESEARCH_BRANCH_ROUTE_PREFIX)
REFERENCE_ROUTE_PREFIXES = (REFERENCE_ROUTE_PREFIX, OPENALEX_LOOKUP_ROUTE_PREFIX)
EXPANSION_ROUTE_PREFIXES = (
    OPENALEX_CITING_ROUTE_PREFIX,
    OPENALEX_SEMANTIC_ROUTE_PREFIX,
    OPENALEX_RELATED_ROUTE_PREFIX,
    SEMANTIC_SCHOLAR_RECOMMENDATION_ROUTE_PREFIX,
    CORE_REFERENCE_ROUTE_PREFIX,
)


class RouteKind(StrEnum):
    CURRENT_RELEASE = "current_release"
    HISTORICAL_SEARCH = "historical_search"
    SEED_LIBRARY = "seed_library"
    RECORDED_FIXTURE = "recorded_fixture"
    REFERENCE = "reference"
    EXPANSION = "expansion"  # citing, similar, related, recommended or core-reference works of known papers and phrases
    OTHER = "other"  # e.g. a test route


def classify_discovery_route(route: str) -> RouteKind:
    if route.startswith(CURRENT_RELEASE_ROUTE_PREFIXES):
        return RouteKind.CURRENT_RELEASE
    if route.startswith(HISTORICAL_ROUTE_PREFIXES):
        return RouteKind.HISTORICAL_SEARCH
    if route.startswith(SEED_DISCOVERY_ROUTE_PREFIXES):
        return RouteKind.SEED_LIBRARY
    if route.startswith(FIXTURE_ROUTE_PREFIX):
        return RouteKind.RECORDED_FIXTURE
    if route.startswith(REFERENCE_ROUTE_PREFIXES):
        return RouteKind.REFERENCE
    if route.startswith(EXPANSION_ROUTE_PREFIXES):
        return RouteKind.EXPANSION
    return RouteKind.OTHER


def arxiv_feed_route(arxiv_category: str) -> str:
    return f"{ARXIV_FEED_ROUTE_PREFIX}{arxiv_category}"


def arxiv_recovery_route(arxiv_category: str) -> str:
    return f"{ARXIV_RECOVERY_ROUTE_PREFIX}{arxiv_category}"


def topic_example_discovery_route(topic_id: str) -> str:
    return f"{TOPIC_EXAMPLE_ROUTE_PREFIX}{topic_id}"


def zotero_seed_discovery_route(collection_key: str) -> str:
    return f"{ZOTERO_SEED_ROUTE_PREFIX}{collection_key}"


def csl_json_seed_discovery_route(csl_file_key: str) -> str:
    return f"{CSL_JSON_SEED_ROUTE_PREFIX}{csl_file_key}"


def openalex_recent_route(query_id: str) -> str:
    return f"{OPENALEX_RECENT_ROUTE_PREFIX}{query_id}"


def historical_search_route(query_id: str) -> str:
    return f"{HISTORICAL_SEARCH_ROUTE_PREFIX}{query_id}"


def research_branch_route(query_id: str) -> str:
    return f"{RESEARCH_BRANCH_ROUTE_PREFIX}{query_id}"


def reference_route(citing_paper_id: str) -> str:
    return f"{REFERENCE_ROUTE_PREFIX}{citing_paper_id}"


def openalex_lookup_route(paper_id: str) -> str:
    return f"{OPENALEX_LOOKUP_ROUTE_PREFIX}{paper_id}"


def openalex_citing_route(cited_paper_id: str) -> str:
    return f"{OPENALEX_CITING_ROUTE_PREFIX}{cited_paper_id}"


def openalex_semantic_route(query_id: str) -> str:
    return f"{OPENALEX_SEMANTIC_ROUTE_PREFIX}{query_id}"


def openalex_related_route(paper_id: str) -> str:
    return f"{OPENALEX_RELATED_ROUTE_PREFIX}{paper_id}"


def semantic_scholar_recommendation_route(topic_id: str) -> str:
    return f"{SEMANTIC_SCHOLAR_RECOMMENDATION_ROUTE_PREFIX}{topic_id}"


def core_reference_route(topic_id: str) -> str:
    return f"{CORE_REFERENCE_ROUTE_PREFIX}{topic_id}"
