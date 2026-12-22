"""A fixed sample of candidates for the operator to label by hand, as a check of the ranking's quality.

Label a fixed sample of at least 40 candidates across active topics, including near misses, and mark "would read"
and its reason before seeing any system score.

The sample is drawn per topic from three bands of that topic's screened candidates (seeds excluded), so it covers
what screening chose, what it nearly chose, and what it left out:
  chosen       papers screening promoted for the topic;
  near miss    the highest-ranked candidates that were NOT promoted (ranked by the raw screening score);
  the rest     a random draw from everything below the near misses.
The CSV shows title, authors, year, a link built from trusted identifiers, and the abstract, and NO score, rank,
or band; the rows are shuffled, so their order reveals nothing either. Fill in `would_read` (yes/no) and `reason`.
The draw is deterministic for a given --seed, so the same sample can be rebuilt. Scores are compared only later,
from the database, by paper id (label_sheet.py reads the filled-in sheet, operator_grades.py compares it).
"""

from __future__ import annotations

import csv
import json
import math
import random
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from paperwatch.core.topic_records import ActiveTopic
from paperwatch.security.markdown_safety import build_trusted_source_url
from paperwatch.storage.catalog import load_paper
from paperwatch.storage.evaluation_queries import (
    load_paper_aliases_preferred_first,
    load_paper_ids_promoted_for_topic_by_screening,
    load_topic_paper_ids_by_raw_score,
)
from paperwatch.topics.research_profile import load_active_seed_library_paper_ids

LABEL_COLUMNS = (
    "sample_number",
    "topic_key",
    "topic_question",
    "paper_id",
    "title",
    "authors",
    "year",
    "link",
    "abstract",
    "would_read",
    "reason",
)
CHOSEN_SHARE = 0.3
NEAR_MISS_SHARE = 0.3  # the remaining share is drawn from the rest
NEAR_MISS_BAND_WIDTH_FACTOR = 3  # near misses come from the next (3 x their share) unpromoted ranks
MINIMUM_SAMPLE_SIZE = 40


@dataclass(frozen=True)
class SampledCandidate:
    topic_id: str
    paper_id: str
    band: str  # chosen | near_miss | rest; never written to the CSV


def draw_label_sample(
    connection: sqlite3.Connection, topics: tuple[ActiveTopic, ...], *, sample_size: int, seed: int
) -> list[SampledCandidate]:
    generator = random.Random(seed)  # noqa: S311  # a reproducible shuffle for hand labels, not security
    active_topics = list(topics)
    if not active_topics:
        return []
    per_topic_size = math.ceil(max(sample_size, MINIMUM_SAMPLE_SIZE) / len(active_topics))
    seed_paper_ids = load_active_seed_library_paper_ids(connection, topics)
    sample: list[SampledCandidate] = []
    for topic in active_topics:
        ranked_paper_ids = [
            paper_id
            for paper_id in load_topic_paper_ids_by_raw_score(connection, topic.topic_id)
            if paper_id not in seed_paper_ids
        ]
        promoted_paper_ids = load_paper_ids_promoted_for_topic_by_screening(connection, topic.topic_id)
        chosen = [paper_id for paper_id in ranked_paper_ids if paper_id in promoted_paper_ids]
        unchosen = [paper_id for paper_id in ranked_paper_ids if paper_id not in promoted_paper_ids]
        chosen_count = min(len(chosen), round(per_topic_size * CHOSEN_SHARE))
        near_miss_count = round(per_topic_size * NEAR_MISS_SHARE)
        near_miss_band = unchosen[: near_miss_count * NEAR_MISS_BAND_WIDTH_FACTOR]
        near_misses = generator.sample(near_miss_band, min(near_miss_count, len(near_miss_band)))
        rest_pool = unchosen[len(near_miss_band) :]
        rest_count = per_topic_size - chosen_count - len(near_misses)
        drawn_bands = (
            ("chosen", generator.sample(chosen, chosen_count)),
            ("near_miss", near_misses),
            ("rest", generator.sample(rest_pool, min(max(0, rest_count), len(rest_pool)))),
        )
        sample += [
            SampledCandidate(topic.topic_id, paper_id, band)
            for band, paper_ids in drawn_bands
            for paper_id in paper_ids
        ]
    generator.shuffle(sample)
    return sample


def write_label_sheet(
    connection: sqlite3.Connection,
    topics: tuple[ActiveTopic, ...],
    sample: list[SampledCandidate],
    output_path: Path,
) -> None:
    """The CSV the operator fills in. Written only if the file does not exist yet (labels are never overwritten)."""
    question_by_topic = {topic.topic_id: topic.question_for_models for topic in topics}
    key_by_topic = {topic.topic_id: topic.topic_key for topic in topics}
    with output_path.open("x", newline="", encoding="utf-8") as label_file:
        writer = csv.DictWriter(label_file, fieldnames=LABEL_COLUMNS)
        writer.writeheader()
        for sample_number, candidate in enumerate(sample, start=1):
            paper_row = load_paper(connection, candidate.paper_id)
            writer.writerow(
                {
                    "sample_number": sample_number,
                    "topic_key": key_by_topic.get(candidate.topic_id, candidate.topic_id),
                    "topic_question": question_by_topic.get(candidate.topic_id, ""),
                    "paper_id": candidate.paper_id,
                    "title": paper_row.title,
                    "authors": ", ".join(json.loads(paper_row.authors_json)[:6]),
                    "year": (paper_row.first_published_date or "")[:4],
                    "link": _first_trusted_link(connection, candidate.paper_id),
                    "abstract": paper_row.abstract or "(no abstract)",
                    "would_read": "",
                    "reason": "",
                }
            )
    output_path.chmod(0o600)  # holds your private topic questions


def _first_trusted_link(connection: sqlite3.Connection, paper_id: str) -> str:
    for provider, provider_paper_id in load_paper_aliases_preferred_first(connection, paper_id):
        trusted_url = build_trusted_source_url(provider, provider_paper_id)
        if trusted_url:
            return trusted_url
    return ""
