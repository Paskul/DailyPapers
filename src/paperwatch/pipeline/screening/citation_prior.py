"""The citation prior signal: for older papers, how much they are cited compared with papers of similar age.

A paper's citation count is the largest count any provider reported for it (`paper_citation_counts`). Its age is
measured from the earliest day its first-publication date can mean to the ranking moment. Definition:

    age groups     1-2 years, 2-3, 3-5, 5-10, 10 and more (papers younger than one year get no prior)
    signal(d)      the mid-rank percentile of d's count among the counts of the POOL papers in d's age group:
                   (pool papers with a lower count + 0.5 x pool papers with an equal count) / pool papers in the group
                   (d itself is one of them when it is in the pool)
The signal is neutral (None) for a paper younger than a year, without a usable date, without a reported count, or
whose age group holds no pool paper with a count. A neutral signal is left out of that paper's fusion: new work is
never penalized for not having been cited yet, and no paper is penalized for a provider's missing count.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date

from paperwatch.core.publication_dates import earliest_calendar_day, normalize_partial_date

MINIMUM_AGE_YEARS = 1.0
# Lower bounds (years) of the age groups; a paper belongs to the last bound it reaches.
AGE_GROUP_LOWER_BOUNDS_YEARS = (1.0, 2.0, 3.0, 5.0, 10.0)
DAYS_PER_YEAR = 365.25


@dataclass(frozen=True)
class CitationEvidence:
    """What the prior needs of one paper: its first-publication date as reported, and its citation count."""

    first_published_date: str | None
    citation_count: int | None


def age_group(first_published_date: str | None, ranking_day: date) -> int | None:
    """The index of the paper's age group, or None when it is younger than a year or has no usable date."""
    normalized_date = normalize_partial_date(first_published_date)
    if normalized_date is None:
        return None
    age_years = (ranking_day - earliest_calendar_day(normalized_date)).days / DAYS_PER_YEAR
    if age_years < MINIMUM_AGE_YEARS:
        return None
    return max(index for index, bound in enumerate(AGE_GROUP_LOWER_BOUNDS_YEARS) if age_years >= bound)


def compute_citation_priors(
    pool_evidence: Mapping[str, CitationEvidence],
    ranking_day: date,
    outside_evidence: Mapping[str, CitationEvidence] | None = None,
) -> dict[str, float | None]:
    """The signal for every pool paper and every outside paper ({paper id: value or None})."""
    outside_evidence = outside_evidence or {}
    reference_counts_by_group: dict[int, list[int]] = {}
    for evidence in pool_evidence.values():
        group = age_group(evidence.first_published_date, ranking_day)
        if group is not None and evidence.citation_count is not None:
            reference_counts_by_group.setdefault(group, []).append(evidence.citation_count)
    for counts in reference_counts_by_group.values():
        counts.sort()

    def prior(evidence: CitationEvidence) -> float | None:
        group = age_group(evidence.first_published_date, ranking_day)
        if group is None or evidence.citation_count is None or group not in reference_counts_by_group:
            return None
        reference = reference_counts_by_group[group]
        lower = bisect_left(reference, evidence.citation_count)
        equal = bisect_right(reference, evidence.citation_count) - lower
        return (lower + 0.5 * equal) / len(reference)

    priors = {paper_id: prior(evidence) for paper_id, evidence in pool_evidence.items()}
    for paper_id, evidence in outside_evidence.items():
        if paper_id not in priors:
            priors[paper_id] = prior(evidence)
    return priors
