"""[reading]: how a promoted paper is cut into passages and reading sections, and its comparison anchors."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from paperwatch.core.errors import ConfigurationError


@dataclass(frozen=True)
class ReadingSettings:
    """How a promoted paper is read. Starting values; tune them with `paperwatch capacity` on your machine.

    A long text is read in bounded reading sections, one model call each, then synthesized; see
    paperwatch.pipeline.reading.reading_plan for the order (methods and results first) and the full_text / partial_text rule.
    """

    section_max_characters: int = 24000  # upper limit of one section (~7k tokens); the model may allow less
    # Upper limit of a text the reviewer reads in one pass when its model's context holds it; 0: the model decides.
    single_pass_max_characters: int = 0
    max_sections_per_paper: int = 10  # reading sections read per paper; more makes the review partial_text
    passage_max_characters: int = 1500  # a longer paragraph is split at sentence ends into several passages
    passage_min_characters: int = 200  # a shorter paragraph is merged with the next one on the same page
    closest_seeds_per_topic: int = 3  # seed papers attached to each topic's assessment as comparison anchors
    comparison_reviews_per_topic: int = 3  # earlier reviews on the same question attached as anchors
    anchor_abstract_characters: int = 800  # each seed anchor's abstract is cut to this length
    # When a topic is added, replaced, or its relevance changes: saved readings re-assessed against it (the topic
    # assessor only, best screening score first, after new readings)
    reassessments_per_topic_change: int = 30


def validate_reading_settings(reading_settings: ReadingSettings) -> None:
    for setting_name, setting_value in dataclasses.asdict(reading_settings).items():
        if setting_value < 0 or (setting_value == 0 and setting_name != "single_pass_max_characters"):
            raise ConfigurationError(f"reading.{setting_name} must be positive")
    if (
        not reading_settings.passage_min_characters
        <= reading_settings.passage_max_characters
        <= reading_settings.section_max_characters
    ):
        raise ConfigurationError(
            "reading.passage_min_characters <= passage_max_characters <= section_max_characters must hold"
        )
