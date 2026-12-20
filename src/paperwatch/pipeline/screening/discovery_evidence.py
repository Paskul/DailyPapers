"""The discovery evidence signal: what the way a paper was found says about it, beyond its text.

Every sighting of a paper is a `paper_discoveries` row (route, and for a relevance-ordered list the reported rank).
Two kinds of evidence count, for one paper and one topic:

  * Independent routes. Routes are grouped into families that find papers independently of each other:
        arXiv category feed (feed and recovery)     phrase search (OpenAlex recent and historical)
        research-role gap search                    references of reviewed papers (and their own records)
        citing works    related works    semantic search    recommendations      (one family each)
    Seed-library, fixture and other routes are not evidence. Each family beyond the first adds evidence 0.25.
  * Routes tied to THIS topic (paperwatch.core.discovery_routes):
        cites one of the topic's seed papers         (openalex-citing:<seed paper id>)       strength 0.5
        recommended from the topic's example papers  (s2-recommended:<topic id>)             strength 0.5
        related to one of the topic's seed papers    (openalex-related:<seed paper id>)      strength 0.4
        semantic search for one of the topic's phrases (openalex-semantic:<query id>)        strength 0.3
    A link with a reported rank r counts strength / (1 + (r - 1) / 10): rank 1 counts fully, rank 11 half.
  * Referenced by k of the topic's M best-ranked candidates (the core-references route's parents with a stored
    reference list; storage/core_references.py), a topic link of strength
        0.5 * min(1, k / (0.25 * M))          for k >= 2 and M >= 10, else 0
    so a work cited by a quarter of the topic's best candidates counts as much as citing a seed. It applies to every
    pool paper, whatever route found it, and is capped: a much-cited generic work (a benchmark, a model report)
    gains no more than a paper that cites a seed, so the text signals keep deciding.

The pieces combine like independent probabilities, so the signal stays in 0-1 and every piece raises it:
    evidence = 1 - (1 - 0.25) ** (families - 1) * product over topic links of (1 - link strength)
The core-references route itself (core-reference:<topic id>) is not a family: what it says is the count above.
(0 for a paper found by one family and no topic link). A route kind that has no rows yet contributes nothing; and
the ranker treats the signal as unavailable for a topic whose pool shows no differences (candidate_ranking.py), so
until the expansion routes are in use this signal changes no ranking.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from paperwatch.core.discovery_routes import (
    ARXIV_FEED_ROUTE_PREFIX,
    ARXIV_RECOVERY_ROUTE_PREFIX,
    HISTORICAL_SEARCH_ROUTE_PREFIX,
    OPENALEX_CITING_ROUTE_PREFIX,
    OPENALEX_LOOKUP_ROUTE_PREFIX,
    OPENALEX_RECENT_ROUTE_PREFIX,
    OPENALEX_RELATED_ROUTE_PREFIX,
    OPENALEX_SEMANTIC_ROUTE_PREFIX,
    REFERENCE_ROUTE_PREFIX,
    RESEARCH_BRANCH_ROUTE_PREFIX,
    SEMANTIC_SCHOLAR_RECOMMENDATION_ROUTE_PREFIX,
)

EVIDENCE_PER_ADDITIONAL_ROUTE_FAMILY = 0.25
CITES_A_SEED_STRENGTH = 0.5
RECOMMENDED_FOR_THE_TOPIC_STRENGTH = 0.5
RELATED_TO_A_SEED_STRENGTH = 0.4
SEMANTIC_SEARCH_FOR_THE_TOPIC_STRENGTH = 0.3
RANKS_PER_HALVING = 10  # rank 1 + RANKS_PER_HALVING counts half
CORE_REFERENCE_MAXIMUM_STRENGTH = 0.5  # as much as citing one of the topic's seeds
CORE_REFERENCE_FULL_SHARE = 0.25  # cited by this share of the topic's best candidates counts fully
MINIMUM_REFERENCING_CANDIDATES = 2  # one citing paper is that paper's reference, not the topic's literature
MINIMUM_BEST_CANDIDATES = 10  # below this many parents with a stored list, a share says too little
# Names the signal's definition in the learned fusion's label fingerprint: a stored fit made under another definition
# is fitted anew. Change it whenever the evidence a paper gets changes.
DISCOVERY_EVIDENCE_VERSION = "discovery-evidence-v2"

# Route prefix -> the family of routes that find papers independently of other families.
ROUTE_FAMILY_BY_PREFIX: dict[str, str] = {
    ARXIV_FEED_ROUTE_PREFIX: "arxiv-category",
    ARXIV_RECOVERY_ROUTE_PREFIX: "arxiv-category",
    OPENALEX_RECENT_ROUTE_PREFIX: "phrase-search",
    HISTORICAL_SEARCH_ROUTE_PREFIX: "phrase-search",
    RESEARCH_BRANCH_ROUTE_PREFIX: "research-branch",
    REFERENCE_ROUTE_PREFIX: "reference",
    OPENALEX_LOOKUP_ROUTE_PREFIX: "reference",
    OPENALEX_CITING_ROUTE_PREFIX: "citing-works",
    OPENALEX_RELATED_ROUTE_PREFIX: "related-works",
    OPENALEX_SEMANTIC_ROUTE_PREFIX: "semantic-search",
    SEMANTIC_SCHOLAR_RECOMMENDATION_ROUTE_PREFIX: "recommendations",
}


@dataclass(frozen=True)
class DiscoverySighting:
    """One route that found the paper, with the rank a relevance-ordered list gave it (None if not ranked)."""

    route: str
    reported_rank: int | None = None


@dataclass(frozen=True)
class TopicDiscoveryLinks:
    """What ties a route to one topic: its id, its seeds' catalog paper ids, its approved phrases' query ids, and M,
    the number of its best-ranked candidates whose reference list is stored (0: none)."""

    topic_id: str
    seed_paper_ids: frozenset[str]
    query_ids: frozenset[str]
    best_candidate_count: int = 0


def route_family(route: str) -> str | None:
    for prefix, family in ROUTE_FAMILY_BY_PREFIX.items():
        if route.startswith(prefix):
            return family
    return None


def _rank_factor(reported_rank: int | None) -> float:
    if reported_rank is None or reported_rank < 1:
        return 1.0
    return 1.0 / (1.0 + (reported_rank - 1) / RANKS_PER_HALVING)


def topic_link_strength(sighting: DiscoverySighting, links: TopicDiscoveryLinks) -> float:
    """How strongly this one route ties the paper to the topic (0 when it does not)."""
    route = sighting.route
    if route.startswith(OPENALEX_CITING_ROUTE_PREFIX):
        strength = CITES_A_SEED_STRENGTH * (route.removeprefix(OPENALEX_CITING_ROUTE_PREFIX) in links.seed_paper_ids)
    elif route.startswith(OPENALEX_RELATED_ROUTE_PREFIX):
        strength = RELATED_TO_A_SEED_STRENGTH * (
            route.removeprefix(OPENALEX_RELATED_ROUTE_PREFIX) in links.seed_paper_ids
        )
    elif route.startswith(SEMANTIC_SCHOLAR_RECOMMENDATION_ROUTE_PREFIX):
        strength = RECOMMENDED_FOR_THE_TOPIC_STRENGTH * (
            route.removeprefix(SEMANTIC_SCHOLAR_RECOMMENDATION_ROUTE_PREFIX) == links.topic_id
        )
    elif route.startswith(OPENALEX_SEMANTIC_ROUTE_PREFIX):
        strength = SEMANTIC_SEARCH_FOR_THE_TOPIC_STRENGTH * (
            route.removeprefix(OPENALEX_SEMANTIC_ROUTE_PREFIX) in links.query_ids
        )
    else:
        return 0.0
    return strength * _rank_factor(sighting.reported_rank)


def core_reference_strength(referencing_best_candidates: int, best_candidate_count: int) -> float:
    """The topic-link strength of "referenced by k of the topic's M best-ranked candidates" (module docstring)."""
    if best_candidate_count < MINIMUM_BEST_CANDIDATES or referencing_best_candidates < MINIMUM_REFERENCING_CANDIDATES:
        return 0.0
    share = referencing_best_candidates / (CORE_REFERENCE_FULL_SHARE * best_candidate_count)
    return CORE_REFERENCE_MAXIMUM_STRENGTH * min(1.0, share)


def compute_discovery_evidence(
    sightings: Iterable[DiscoverySighting], links: TopicDiscoveryLinks, referencing_best_candidates: int = 0
) -> float:
    """The signal for one paper and topic (module docstring); sightings are read in sorted order.
    `referencing_best_candidates` is k: how many of the topic's `links.best_candidate_count` best candidates cite it."""
    ordered_sightings = sorted(sightings, key=lambda sighting: (sighting.route, sighting.reported_rank or 0))
    families = {family for sighting in ordered_sightings if (family := route_family(sighting.route)) is not None}
    remaining_doubt = (1.0 - EVIDENCE_PER_ADDITIONAL_ROUTE_FAMILY) ** max(0, len(families) - 1)
    for sighting in ordered_sightings:
        remaining_doubt *= 1.0 - topic_link_strength(sighting, links)
    remaining_doubt *= 1.0 - core_reference_strength(referencing_best_candidates, links.best_candidate_count)
    return 1.0 - remaining_doubt
