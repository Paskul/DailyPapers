"""The discovery coverage section of `paperwatch status`: per active topic and per route or phrase, the latest run,
what it returned, what was new, how far its historical plan is, and why it stopped or stayed idle."""

from __future__ import annotations

import sqlite3

from paperwatch.core.plurals import count_noun
from paperwatch.core.topic_records import ActiveTopic
from paperwatch.pipeline.admission_filter import describe_left_out
from paperwatch.storage.discovery_coverage import RouteCoverage, load_discovery_coverage

ROUTE_FAMILY_LABELS = {
    "arxiv-feed": "arXiv feed",
    "arxiv-recovery": "arXiv recovery",
    "openalex-recent": "OpenAlex recent",
    "history": "historical search",
    "research-branch": "gap search",
    "openalex-citing": "citing works",
    "openalex-semantic": "semantic search",
    "openalex-related": "related works",
    "s2-recommended": "recommendations",
    "core-references": "core references",
}


def print_discovery_coverage(connection: sqlite3.Connection, topics: tuple[ActiveTopic, ...]) -> None:
    """Print the coverage of the active topics' routes (and the shared feeds), one line per route or phrase."""
    coverage = load_discovery_coverage(connection, tuple(topic.topic_id for topic in topics))
    print("Discovery coverage (latest run of each route):" if coverage else "Discovery coverage: no route has run yet")
    shared_rows = [row for row in coverage if row.topic_id is None]
    for row in shared_rows:
        print(f"  {describe_route_coverage(row)}")
    for topic in topics:
        topic_rows = [row for row in coverage if row.topic_id == topic.topic_id]
        if topic_rows:
            print(f"  {topic.topic_key}:")
            for row in topic_rows:
                print(f"    {describe_route_coverage(row)}")


def describe_route_coverage(row: RouteCoverage) -> str:
    label = ROUTE_FAMILY_LABELS.get(row.route_family, row.route_family)
    subject = f' "{row.public_value}"' if row.public_value else ""
    if row.topic_id is None and row.route_family == "arxiv-feed":
        subject = f" {row.coverage_key.partition(':')[2]}"
    parts = [f"{label}{subject}: {row.outcome} {row.last_run_at}"]
    if row.outcome in ("ran", "blocked") or row.records_returned:
        parts.append(f"{count_noun(row.records_returned, 'record')}, {row.new_records} new")
    if row.left_out_by_reason:
        parts.append(describe_left_out(row.left_out_by_reason))
    if row.plan_progress is not None:
        parts.append(row.plan_progress.describe())
    if row.stop_reason:
        parts.append(row.stop_reason)
    return "; ".join(parts)
