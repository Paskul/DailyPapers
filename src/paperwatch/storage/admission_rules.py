"""Which catalogued papers may never be promoted for a reading because of what they are.

The admission filter (pipeline/admission_filter.py) keeps NEW records of excluded work types and languages out of the
catalog. A paper that is already catalogued and is learned later (from another provider) to be of an excluded type or
language is not deleted: it keeps its history and links, but it must never be promoted. That rule is here, in ONE
place, as a SQL condition the promotion code adds to its candidate query.

A paper the user chose (a seed from the library, a topic's example paper, a paper found by a seed route, a paper the
user ever marked `relevant` or `seed` in `paper_feedback`) is never caught by it: the user's choice outranks what a
provider says.
"""

from __future__ import annotations

from collections.abc import Iterable

from paperwatch.core.discovery_routes import SEED_DISCOVERY_ROUTE_PREFIXES
from paperwatch.core.work_kinds import LANGUAGE_CODE_PATTERN, WORK_TYPE_PATTERN, normalized_settings_list


def not_promotable_condition(excluded_work_types: Iterable[str], languages: Iterable[str]) -> str:
    """SQL over the alias `paper` (a `papers` row): true when a provider stated a work type in `excluded_work_types`,
    or a language outside `languages` (an empty `languages` admits every language), and the user did not choose the
    paper. Unknown (NULL) type and language never make a paper unpromotable.

    Pass [collection] excluded_work_types and languages. The values are validated settings; anything that does not
    look like a work type or a language code is dropped before it reaches the SQL text."""
    work_types = [value for value in normalized_settings_list(excluded_work_types) if WORK_TYPE_PATTERN.match(value)]
    language_codes = [value for value in normalized_settings_list(languages) if LANGUAGE_CODE_PATTERN.match(value)]
    stated_exclusions = []
    if work_types:
        listed = ", ".join(f"'{value}'" for value in work_types)
        stated_exclusions.append(f"(paper.work_type IS NOT NULL AND lower(paper.work_type) IN ({listed}))")
    if language_codes:
        listed = ", ".join(f"'{value}'" for value in language_codes)
        stated_exclusions.append(f"(paper.language IS NOT NULL AND lower(paper.language) NOT IN ({listed}))")
    if not stated_exclusions:
        return "0"
    seed_route_patterns = " OR ".join(f"discovery.route LIKE '{prefix}%'" for prefix in SEED_DISCOVERY_ROUTE_PREFIXES)
    return f"""(
        ({" OR ".join(stated_exclusions)})
        AND NOT EXISTS (SELECT 1 FROM paper_seed_memberships WHERE paper_seed_memberships.paper_id = paper.paper_id)
        AND NOT EXISTS (SELECT 1 FROM seed_items WHERE seed_items.paper_id = paper.paper_id)
        AND NOT EXISTS (SELECT 1 FROM paper_feedback WHERE paper_feedback.paper_id = paper.paper_id
                            AND paper_feedback.verdict IN ('relevant', 'seed'))
        AND NOT EXISTS (SELECT 1 FROM paper_discoveries AS discovery
                        WHERE discovery.paper_id = paper.paper_id AND ({seed_route_patterns}))
        AND NOT EXISTS (SELECT 1 FROM topic_seed_papers JOIN paper_aliases AS alias
                            ON topic_seed_papers.identifier = alias.provider || ':' || alias.provider_paper_id
                        WHERE alias.paper_id = paper.paper_id)
    )"""  # noqa: S608  # only validated work types and language codes (patterns above) and module constants
