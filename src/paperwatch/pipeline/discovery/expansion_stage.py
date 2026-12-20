"""The expansion routes of one collect run, in order: citing works, semantic search, then papers similar to seeds.

Each route has its own switch and budget ([discovery] settings) and records its latest run per topic or phrase in
`discovery_route_runs`, which the coverage report shows. Every request goes through the gateway's fixed operations;
only active topics take part, so a paused or archived topic sends nothing.
"""

from __future__ import annotations

from paperwatch.config.sections.discovery import DiscoverySettings
from paperwatch.pipeline.collection_context import CollectionContext
from paperwatch.pipeline.discovery.citing_works_stage import run_citing_works
from paperwatch.pipeline.discovery.semantic_search_stage import run_semantic_searches
from paperwatch.pipeline.discovery.similar_to_seeds_stage import run_similar_to_seeds


def run_expansion_routes(
    context: CollectionContext, discovery_settings: DiscoverySettings, *, allow_seed_lookups: bool
) -> list[str]:
    """Run every expansion route once. Returns lines for the operator."""
    if not context.topics:
        return []
    report_lines = run_citing_works(context, discovery_settings, allow_seed_lookups=allow_seed_lookups)
    report_lines += run_semantic_searches(context, discovery_settings)
    report_lines += run_similar_to_seeds(context, discovery_settings, allow_seed_lookups=allow_seed_lookups)
    return report_lines
