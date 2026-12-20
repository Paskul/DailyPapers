"""[discovery]: the expansion routes that find papers through papers and phrases the collector already knows.

Each route has its own switch. What each route sends is fixed by the provider rules; this section only says whether a
route runs, how often, and how much of the providers' daily budgets one run may use for it.
"""

from __future__ import annotations

from dataclasses import dataclass

from paperwatch.config.loading import reject_negative_integers
from paperwatch.core.errors import ConfigurationError

MAXIMUM_TOPIC_SCORE = 100  # review_topic_assessments.topic_score is a 0-100 reading priority
MAXIMUM_SUGGESTED_PHRASES_PER_READING = 3  # the suggestion role's schema allows no more
MAXIMUM_CORE_REFERENCE_PARENTS = 1000  # ten reference-list requests per topic and run at most
MINIMUM_CITING_PARENTS = 2


@dataclass(frozen=True)
class DiscoverySettings:
    """Starting values, to be tuned from measurements."""

    # Works citing a topic's seeds and its well-rated readings (OpenAlex `cites:`), newest first. Sends the cited
    # work's OpenAlex id. Pages are shared between topics by priority, least-served first.
    citing_works_enabled: bool = True
    citing_works_pages_per_run: int = 40  # 100 works per page; a list page costs about $0.0001 at OpenAlex
    citing_works_pages_per_work_per_run: int = 3  # so one famous seed cannot take the whole run
    citing_works_minimum_topic_score: int = 70  # a reading counts when its topic assessment reaches this (0-100)
    citing_works_recheck_interval_hours: int = 168  # a fully walked work is checked for new citing works this often
    # Semantic search for each approved phrase (OpenAlex `search.semantic`, the 50 nearest works). Sends the phrase.
    semantic_search_enabled: bool = True
    semantic_search_interval_hours: int = 24  # per phrase
    # Similar to seeds: Semantic Scholar recommendations from a topic's seeds (sends their public identifiers in a
    # POST), and OpenAlex related works of each seed (sends the seed's OpenAlex id).
    recommendations_enabled: bool = True
    related_works_enabled: bool = True
    similar_to_seeds_interval_hours: int = 24  # per topic
    recommendation_examples_per_topic: int = 20  # positive examples per request, best first; negatives up to half
    related_works_seeds_per_run: int = 30  # seeds whose related works one run fetches, shared by priority
    # Seeds and readings whose OpenAlex id is not known yet are looked up by their DOI or arXiv id (a free single-work
    # request). A seed, or a paper the user rated, is looked up only with
    # collector.allow_lookup_by_seed_identifier = true.
    openalex_id_lookups_per_run: int = 20
    # Core references: the works most cited by each topic's best-ranked candidates (OpenAlex reference lists, two
    # requests per 100 parents), added as candidates in the same run. Sends the OpenAlex ids of the topic's best
    # candidates and of the works they cite; with collector.allow_lookup_by_seed_identifier = true also of its seeds.
    core_references_enabled: bool = True
    core_references_parents_per_topic: int = 100  # the topic's best candidates (by fused score) whose lists are read
    core_references_minimum_citing_parents: int = 3  # a work qualifies when this many of those parents cite it ...
    core_references_minimum_citing_seeds: int = 2  # ... or this many of the topic's seeds (with seed lookups on)
    core_references_per_topic_per_run: int = 200  # works looked up per topic and run, most cited first
    core_references_per_topic_total: int = 1000  # works looked up per topic in all
    # Suggested phrases: after readings, the model may propose public search phrases for a topic. They are stored as
    # `proposed` and sent nowhere until approved (`paperwatch topic phrase approve KEY PHRASE`).
    suggest_phrases_enabled: bool = True
    phrase_suggestions_per_run: int = 2  # topics asked per collect run (one model job each)
    phrase_suggestion_interval_hours: int = 168  # per topic
    # WARNING: true approves every suggestion at once. A suggestion is derived by the model from the topic's private
    # question and readings, so with this on, text shaped by the private question leaves the machine as a search.
    auto_approve_suggested_phrases: bool = False


def validate_discovery_settings(discovery_settings: DiscoverySettings) -> None:
    reject_negative_integers("discovery", discovery_settings)
    if not 0 <= discovery_settings.citing_works_minimum_topic_score <= MAXIMUM_TOPIC_SCORE:
        raise ConfigurationError(f"discovery.citing_works_minimum_topic_score must be 0..{MAXIMUM_TOPIC_SCORE}")
    if discovery_settings.recommendation_examples_per_topic > 100:
        raise ConfigurationError("discovery.recommendation_examples_per_topic must be at most 100")
    if not 1 <= discovery_settings.core_references_parents_per_topic <= MAXIMUM_CORE_REFERENCE_PARENTS:
        raise ConfigurationError(
            f"discovery.core_references_parents_per_topic must be 1..{MAXIMUM_CORE_REFERENCE_PARENTS}"
        )
    for setting_name in ("core_references_minimum_citing_parents", "core_references_minimum_citing_seeds"):
        if getattr(discovery_settings, setting_name) < MINIMUM_CITING_PARENTS:
            raise ConfigurationError(
                f"discovery.{setting_name} must be at least {MINIMUM_CITING_PARENTS} (a work cited by one paper is "
                "that paper's reference, not the topic's core literature)"
            )
