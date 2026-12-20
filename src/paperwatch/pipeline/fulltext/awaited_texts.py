"""Promoted papers without an abstract: read once their full text arrives, noted when it does not.

Promotion gives a reading slot to a candidate without an abstract only when a text can be read for it
(text_prospects.py). Such a paper has no reading in the queue meanwhile (a title alone is never queued,
paperwatch.storage.reading_queue); the source-text stage looks for its text like for any held reading, and a usable
extracted text queues its full-text reading. `settle_awaited_texts` runs after that stage, where held readings of
papers with an abstract are released to be read from the abstract: a paper still waiting is NOTED instead
(paperwatch.storage.title_only_notes, reason `text_did_not_arrive`), unless its text may still come soon:
  * a provider or the day's download budget owes it (the stage's `papers_waiting_for_text`), or
  * this run could not download at all (`collect --skip-searches`), or
  * its file was stored and waits for the extractor,
and it was promoted less than `collection.source_text_maximum_hold_hours` ago. When the extractor cannot run,
nothing can come and every waiting paper is noted.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta

from paperwatch.core.clock import format_utc_timestamp, parse_utc_timestamp
from paperwatch.storage.title_only_notes import (
    load_promoted_papers_awaiting_text,
    load_text_facts,
    note_promoted_paper_without_text,
)


def settle_awaited_texts(
    connection: sqlite3.Connection,
    *,
    papers_waiting_for_text: frozenset[str],
    downloads_possible_in_this_run: bool,
    extractor_can_run: bool,
    maximum_hold: timedelta,
    moment: datetime,
) -> int:
    """Note every promoted paper without an abstract whose text did not arrive (module docstring). Call inside a
    write transaction. Returns how many were noted."""
    waiting = load_promoted_papers_awaiting_text(connection)
    facts = load_text_facts(connection, [paper.paper_id for paper in waiting])
    noted = 0
    for paper in waiting:
        paper_facts = facts.get(paper.paper_id)
        text_may_still_come = extractor_can_run and (
            paper.paper_id in papers_waiting_for_text
            or not downloads_possible_in_this_run
            or (paper_facts is not None and paper_facts.has_acquired_text_to_extract)
        )
        if text_may_still_come and moment - parse_utc_timestamp(paper.promoted_at) < maximum_hold:
            continue
        note_promoted_paper_without_text(connection, paper.paper_id, format_utc_timestamp(moment))
        noted += 1
    return noted
