"""[screening.triage]: the model rates the abstracts of each topic's short list before any paper is read in full.

After `collect` ranks the pools, each topic's short list is marked: its best `shortlist_multiple` x daily slots by
fused score, its new releases within `new_release_window` short lists of the top (at most
`new_release_cap_per_run`), and an exploration sample of `exploration_per_topic` papers from just below the short
list. The worker's `abstract_triage` job lets the model rate each unrated short-listed abstract 0-4 against the
topic's question, and promotion reads in full only papers rated at least `minimum_rating`. A paper rated lower leaves
the list and the next best one takes its place, at most two short lists of papers per topic and day
(paperwatch.pipeline.screening.abstract_triage has the whole flow).
"""

from __future__ import annotations

from dataclasses import dataclass

from paperwatch.core.abstract_triage import MAXIMUM_TRIAGE_RATING
from paperwatch.core.errors import ConfigurationError


@dataclass(frozen=True)
class TriageSettings:
    """Whether promotion waits for the model's abstract ratings, and how large the rated short lists are.

    With `enabled = false` promotion is exactly the fused-score promotion without any rating."""

    enabled: bool = True
    # Promoted by screening only with a current rating of at least this: 2 = "on the wider subject, useful as
    # background"; 3 = only papers likely to change what a reader concludes (fewer, sharper readings).
    minimum_rating: int = 2
    # The short list holds this many times the topic's daily slots, best fused score first.
    shortlist_multiple: int = 3
    # A new release is short-listed when its fused rank is within this many short lists from the top.
    new_release_window: float = 3.0
    new_release_cap_per_run: int = 30  # per topic: new releases added beyond the short list in one run
    # Papers sampled, per topic and UTC day, from the ranks just below the short list (to its fourfold depth).
    exploration_per_topic: int = 5
    # Short-listed papers that wait unrated for longer than this (the model is down, the job keeps failing) let
    # promotion fall back to the fused order for the slots left open.
    max_wait_hours: float = 6.0
    abstract_characters: int = 2000  # an abstract is cut to this many characters for the model
    maximum_batch_size: int = 40  # abstracts per model call at most; fewer when the model's context is small


def validate_triage_settings(triage_settings: TriageSettings) -> None:
    if not 0 <= triage_settings.minimum_rating <= MAXIMUM_TRIAGE_RATING:
        raise ConfigurationError(f"screening.triage.minimum_rating must lie between 0 and {MAXIMUM_TRIAGE_RATING}")
    if triage_settings.shortlist_multiple < 1:
        raise ConfigurationError("screening.triage.shortlist_multiple must be at least 1")
    if triage_settings.new_release_window < 0:
        raise ConfigurationError("screening.triage.new_release_window must not be negative (0 = no new releases)")
    if triage_settings.new_release_cap_per_run < 0 or triage_settings.exploration_per_topic < 0:
        raise ConfigurationError(
            "screening.triage.new_release_cap_per_run and exploration_per_topic must not be negative"
        )
    if triage_settings.max_wait_hours <= 0:
        raise ConfigurationError("screening.triage.max_wait_hours must be positive")
    if triage_settings.abstract_characters < 200:
        raise ConfigurationError("screening.triage.abstract_characters must be at least 200")
    if not 1 <= triage_settings.maximum_batch_size <= 200:
        raise ConfigurationError("screening.triage.maximum_batch_size must lie between 1 and 200")
