"""[references]: following the important references of completed reviews."""

from __future__ import annotations

from dataclasses import dataclass

from paperwatch.config.loading import reject_negative_integers
from paperwatch.core.errors import ConfigurationError

MAXIMUM_REFERENCES_PER_PAPER = 3  # at most three per paper; the research role's schema allows no more
MAXIMUM_REFERENCES_PER_LOOKUP_REQUEST = 100  # OpenAlex: up to 100 ids in one filter, 100 results per page


@dataclass(frozen=True)
class ReferenceSettings:
    """Following important references of completed reviews. Starting values, to be tuned from measurements.

    After a review, `collect` fetches the paper's outgoing OpenAlex references (and confirms identifiers found in its
    own bibliography with a provider record). The research role then picks up to `references_per_paper` of them that
    the paper's method, theorem, data, or baseline depends on; each pick becomes a class-3 reading. Reference
    readings have their own daily limit on top of screening's; they wait for the next
    `collect` to fetch their full text; only reviews that address part of some topic's question are followed.
    """

    follow_references: bool = True
    max_citation_hops: int = 2  # a reference of a reference is hop 2; references of hop-2 papers are not followed
    references_per_paper: int = 3  # readings the research role may choose per parent paper (at most 3)
    daily_reference_readings: int = 20  # newly admitted reference readings per UTC day, on top of screening's limit
    minimum_parent_question_fit: int = 2  # follow a review's references only if it rated question_fit >= this
    reference_fetches_per_run: int = 10  # reviewed papers whose references one `collect` run fetches
    max_references_fetched_per_paper: int = 200  # OpenAlex ids looked up per paper (100 per request)
    bibliography_lookups_per_paper: int = 10  # identifiers from the paper's own bibliography confirmed per paper
    candidates_offered_per_selection: int = 30  # cited works shown to the research role, best screening score first
    reference_reading_hold_minutes: int = 360  # a chosen reference waits this long for `collect` to fetch its text
    research_branches_per_day: int = 3  # gap searches (unused approved query + year window) per UTC day
    branches_offered_per_selection: int = 12  # unused branches shown to the research role


def validate_reference_settings(reference_settings: ReferenceSettings) -> None:
    reject_negative_integers("references", reference_settings)
    if not 1 <= reference_settings.references_per_paper <= MAXIMUM_REFERENCES_PER_PAPER:
        raise ConfigurationError(
            f"references.references_per_paper must lie between 1 and {MAXIMUM_REFERENCES_PER_PAPER}"
        )
    if not 0 <= reference_settings.minimum_parent_question_fit <= 4:
        raise ConfigurationError("references.minimum_parent_question_fit is a rubric rating between 0 and 4")
    if reference_settings.candidates_offered_per_selection == 0:
        raise ConfigurationError("references.candidates_offered_per_selection must be positive")
