"""Small lookups the dashboard shares: paper titles and the papers behind jobs.

Titles are untrusted text from providers: a page must insert them as text, never as HTML.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass

_LOOKUP_CHUNK_SIZE = 500  # stays below SQLite's limit on bound parameters


@dataclass(frozen=True)
class JobPaperReference:
    """Which paper a job works on and how it is prioritized."""

    job_id: str
    kind: str
    paper_id: str | None
    priority: int


def load_paper_titles(connection: sqlite3.Connection, paper_ids: Iterable[str | None]) -> dict[str, str]:
    """{paper_id: title} for the given papers; unknown ids and None are left out."""
    wanted_ids = sorted({paper_id for paper_id in paper_ids if paper_id})
    titles: dict[str, str] = {}
    for chunk_start in range(0, len(wanted_ids), _LOOKUP_CHUNK_SIZE):
        chunk = wanted_ids[chunk_start : chunk_start + _LOOKUP_CHUNK_SIZE]
        placeholders = ",".join("?" * len(chunk))
        for row in connection.execute(f"SELECT paper_id, title FROM papers WHERE paper_id IN ({placeholders})", chunk):  # noqa: S608  # only ? placeholders are interpolated
            titles[row["paper_id"]] = row["title"]
    return titles


def load_job_paper_references(
    connection: sqlite3.Connection, job_ids: Iterable[str | None]
) -> dict[str, JobPaperReference]:
    """{job_id: kind, paper and priority} for the given jobs; unknown ids and None are left out."""
    wanted_ids = sorted({job_id for job_id in job_ids if job_id})
    references: dict[str, JobPaperReference] = {}
    for chunk_start in range(0, len(wanted_ids), _LOOKUP_CHUNK_SIZE):
        chunk = wanted_ids[chunk_start : chunk_start + _LOOKUP_CHUNK_SIZE]
        placeholders = ",".join("?" * len(chunk))
        for row in connection.execute(
            f"SELECT job_id, kind, paper_id, priority FROM jobs WHERE job_id IN ({placeholders})",  # noqa: S608  # only ? placeholders are interpolated
            chunk,
        ):
            references[row["job_id"]] = JobPaperReference(row["job_id"], row["kind"], row["paper_id"], row["priority"])
    return references
