"""The approved public query catalog: the ONLY search terms the collector may send to providers.

Built deterministically from the active topics' approved phrases and arXiv categories (paperwatch.topics). Each
entry has a stable id built from the internal topic id, for example
    tpc_5e1f...:arxiv:keywords:3f9a1c0b7d     -> arXiv search for the phrase "multi-robot runtime assurance"
    tpc_5e1f...:openalex:keywords:3f9a1c0b7d  -> OpenAlex search for the same phrase
    tpc_5e1f...:arxiv:category:cs.RO          -> the arXiv category cs.RO
A provider search is requested by catalog id only (`ProviderGateway.search(query_id, cursor)`). The private question,
private notes, Zotero collection names, and model text therefore can never become an outbound query. The research
role may suggest another search only by naming one of these ids. A proposed, rejected, or retired phrase is not in
the catalog. Changing a phrase changes its id, which the collector treats as a new search; a replaced topic has a new
topic id, so none of its searches continue the old topic's.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from paperwatch.core.errors import SourceAccessDenied
from paperwatch.core.text_normalization import collapse_whitespace
from paperwatch.core.topic_records import ActiveTopic

QUERY_KIND_KEYWORDS = "keywords"
QUERY_KIND_CATEGORY = "category"
KEYWORD_SEARCH_PROVIDERS = ("arxiv", "openalex")
CATEGORY_SEARCH_PROVIDERS = ("arxiv",)
KEYWORD_ID_HASH_CHARACTERS = 10


@dataclass(frozen=True)
class PublicQuery:
    query_id: str
    topic_id: str
    provider_name: str
    query_kind: str  # keywords | category
    public_value: str  # exactly what may be sent: the normalized phrase, or the category name


def build_public_query_catalog(topics: tuple[ActiveTopic, ...]) -> dict[str, PublicQuery]:
    """All approved queries of all topics, keyed by query id (ordered by topic, then in the order the phrases were approved)."""
    catalog: dict[str, PublicQuery] = {}
    for topic in topics:
        for raw_phrase in topic.public_queries:
            normalized_phrase = collapse_whitespace(raw_phrase)
            phrase_hash = hashlib.sha256(normalized_phrase.lower().encode("utf-8")).hexdigest()
            for provider_name in KEYWORD_SEARCH_PROVIDERS:
                query_id = (
                    f"{topic.topic_id}:{provider_name}:{QUERY_KIND_KEYWORDS}:{phrase_hash[:KEYWORD_ID_HASH_CHARACTERS]}"
                )
                catalog[query_id] = PublicQuery(
                    query_id, topic.topic_id, provider_name, QUERY_KIND_KEYWORDS, normalized_phrase
                )
        for arxiv_category in topic.arxiv_categories:
            for provider_name in CATEGORY_SEARCH_PROVIDERS:
                query_id = f"{topic.topic_id}:{provider_name}:{QUERY_KIND_CATEGORY}:{arxiv_category}"
                catalog[query_id] = PublicQuery(
                    query_id, topic.topic_id, provider_name, QUERY_KIND_CATEGORY, arxiv_category
                )
    return catalog


def find_public_query(catalog: dict[str, PublicQuery], query_id: str) -> PublicQuery:
    """The approved entry for `query_id`, or SourceAccessDenied. Never builds a query from the id text itself."""
    if not isinstance(query_id, str) or query_id not in catalog:
        raise SourceAccessDenied(
            f"'{query_id}' is not an approved public query id; only ids from the query "
            "catalog (built from approved topic phrases and categories) may be searched"
        )
    return catalog[query_id]
