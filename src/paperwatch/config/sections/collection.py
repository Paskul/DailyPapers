"""[collection]: what one `collect` run may admit and fetch."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from paperwatch.config.problems import AllowedRange, reject_out_of_range_settings
from paperwatch.core.errors import ConfigurationError
from paperwatch.core.work_kinds import (
    DEFAULT_EXCLUDED_WORK_TYPES,
    DEFAULT_LANGUAGES,
    LANGUAGE_CODE_PATTERN,
    WORK_TYPE_PATTERN,
)

DEFAULT_HISTORICAL_CANDIDATES_PER_TOPIC = 8000
PREVIOUS_DEFAULT_HISTORICAL_CANDIDATES_PER_TOPIC = 300


@dataclass(frozen=True)
class CollectionSettings:
    """What one `collect` run may admit and fetch. Starting values, to be tuned from measurements.

    Every record a provider route returns becomes a candidate for the screening stage; nothing is filtered by words
    before it. `candidate_safety_limit_per_run` only bounds a runaway provider (see pipeline/candidate_budget.py).
    """

    # New papers one run may add from provider routes (feeds, searches, expansion routes). Generous on purpose: it is
    # a safety bound, not a relevance filter. When it binds, records are cut in the order the provider returned them.
    candidate_safety_limit_per_run: int = 20000
    # A candidate that was never promoted, is no seed, example paper or historical-search find of a live topic, and
    # scores below the promotion range is deleted with its scores and cached embedding this many days after it was
    # found (0 keeps every candidate). A paper found again later is simply a new candidate. See
    # storage/candidate_retention.py.
    candidate_retention_days: int = 90
    # Records a provider states to be of one of these work types (OpenAlex's vocabulary) or in a language not listed
    # here (ISO 639 codes) are not admitted as candidates, and are counted per route. Unknown types and languages
    # always pass; seeds and example papers are never excluded. An empty `languages` admits every language. The
    # pinned embedding model is English-only, so its score for a text in another language means little.
    excluded_work_types: tuple[str, ...] = DEFAULT_EXCLUDED_WORK_TYPES
    languages: tuple[str, ...] = DEFAULT_LANGUAGES
    # Divided equally between the historical plans of a topic's phrases. 8,000 keeps every record of the first page
    # of all (phrase, provider, window) searches of a topic with five phrases (5 x 16 x 100), which are fetched anyway.
    historical_candidates_per_topic: int = DEFAULT_HISTORICAL_CANDIDATES_PER_TOPIC
    # Recency-weighted historical windows (paperwatch.pipeline.discovery.recency_schedule): candidates per publication year
    # decay exponentially with age, halving every `historical_half_life_years`, down to the floor year.
    historical_earliest_year: int = 1940
    historical_half_life_years: float = 6.0
    historical_window_count: int = 8  # equal-mass windows: each gets the same share of the topic's budget
    historical_citation_ordering_min_age_years: float = 5.0  # older windows take their most-cited papers first
    historical_pages_per_topic_per_run: int = 6  # bounds one run's time (arXiv needs 3 s between requests)
    pages_per_search_per_run: int = 10  # missed-release recovery and recent OpenAlex windows
    openalex_recent_window_days: int = 14  # recent window; also how far back each sweep re-checks late indexing
    openalex_recent_sweep_interval_hours: int = 12  # a recent OpenAlex sweep per query at most this often
    # Once a week, per phrase, the publication dates back to this many days are searched again for works OpenAlex
    # listed after the recent window had passed them (0, or not more than the recent window: off).
    openalex_late_window_days: int = 90
    daily_source_text_budget: int = 30  # full-text DOWNLOADS per UTC day (local files are free)
    local_sources_dir: str = "local_sources"  # PDFs/XML you place here, named by arXiv id or DOI
    # Readings that `collect` queues wait until the same run has acquired their source text (so the worker does not
    # read an abstract seconds before the PDF arrives). If that stage never finishes, they become due after this.
    source_text_hold_minutes: int = 60
    # A short provider pause (arXiv's 5 minutes, a PDF host's download limit) would otherwise send papers to the
    # worker without their PDFs. The source-text stage waits out short provider pauses (at most this long per run;
    # a collect may take up to 2 hours) ...
    source_text_pause_wait_seconds: int = 900
    # ... and a reading whose text a provider still owes stays held this long (past the next collect of a six-hour
    # schedule, which settles it again), but never longer than the maximum after it was queued.
    source_text_retry_hold_minutes: int = 400
    source_text_maximum_hold_hours: int = 24
    # Raw downloads (.pdf/.xml) above this total are removed oldest first once their text is extracted
    # and no reading of the paper is pending; the extracted text, the reviews, and the reports are always kept.
    source_cache_limit_megabytes: int = 4096

    def __post_init__(self) -> None:
        # Earlier versions wrote their default as a line in every settings file, so that value means "the default".
        if self.historical_candidates_per_topic == PREVIOUS_DEFAULT_HISTORICAL_CANDIDATES_PER_TOPIC:
            object.__setattr__(self, "historical_candidates_per_topic", DEFAULT_HISTORICAL_CANDIDATES_PER_TOPIC)


COLLECTION_RANGES = {
    "historical_earliest_year": AllowedRange(minimum=1800, maximum=2100),
    "openalex_recent_window_days": AllowedRange(minimum=1),  # a zero-day window finds nothing
}


def validate_collection_settings(collection_settings: CollectionSettings) -> None:
    non_negative_limits = {
        name: value for name, value in dataclasses.asdict(collection_settings).items() if isinstance(value, int)
    }
    for limit_name, limit_value in non_negative_limits.items():
        if limit_value < 0:
            raise ConfigurationError(f"collection.{limit_name} must not be negative")
    reject_out_of_range_settings("collection", collection_settings, COLLECTION_RANGES)
    if collection_settings.candidate_safety_limit_per_run < 1:
        raise ConfigurationError("collection.candidate_safety_limit_per_run must be at least 1")
    if (
        collection_settings.historical_half_life_years <= 0
        or not 1 <= collection_settings.historical_window_count <= 50
        or collection_settings.historical_citation_ordering_min_age_years < 0
    ):
        raise ConfigurationError(
            "collection.historical_half_life_years must be positive, "
            "collection.historical_window_count between 1 and 50, and "
            "collection.historical_citation_ordering_min_age_years not negative"
        )
    for work_type in collection_settings.excluded_work_types:
        if not WORK_TYPE_PATTERN.match(work_type.strip().lower()):
            raise ConfigurationError(
                f"collection.excluded_work_types: {work_type!r} is not a work type such as dataset"
            )
    for language in collection_settings.languages:
        if not LANGUAGE_CODE_PATTERN.match(language.strip().lower()):
            raise ConfigurationError(f"collection.languages: {language!r} is not an ISO 639 code such as en")
    if not collection_settings.local_sources_dir.strip():
        raise ConfigurationError("collection.local_sources_dir must name a directory")
