"""A request that was sent and failed is not repeated at once: its work, phrase or batch waits for a retry time.

The provider gateway pauses a provider (or one operation) after a request that was sent and failed, and a discovery
stage stops for the run. Without a note of which request failed, a request that always fails would be the first one
asked on every run and would stop its stage for ever. The note is a source checkpoint of its own, so the checkpoint
that holds the stage's progress (a walk's cursor, a completed search) stays as it is. Nothing is given up: after
FAILED_REQUEST_RETRY the request is asked again. A request the gateway refused before sending (a pause in force, a
used-up budget) leaves no note: it did not fail, and the next run asks it again.
"""

from __future__ import annotations

from datetime import timedelta

from paperwatch.core.clock import parse_utc_timestamp
from paperwatch.pipeline.collection_context import CollectionContext
from paperwatch.storage.database import write_transaction
from paperwatch.storage.source_checkpoints import (
    SearchCoverageStatus,
    SourceCheckpoint,
    load_source_checkpoint,
    save_source_checkpoint,
)

FAILED_REQUEST_RETRY = timedelta(days=7)


def is_waiting_after_failed_request(context: CollectionContext, wait_key: str) -> bool:
    """True when the request noted under `wait_key` failed less than FAILED_REQUEST_RETRY before this run started."""
    note = load_source_checkpoint(context.connection, wait_key)
    if note is None or note.last_completed_interval_end is None:
        return False
    return context.started_at - parse_utc_timestamp(note.last_completed_interval_end) < FAILED_REQUEST_RETRY


def note_failed_request(
    context: CollectionContext, wait_key: str, *, source_name: str, reason: str, topic_id: str | None = None
) -> None:
    """Note that the request under `wait_key` was sent and failed at the start of this run."""
    with write_transaction(context.connection):
        save_source_checkpoint(
            context.connection,
            SourceCheckpoint(
                search_key=wait_key,
                source_name=source_name,
                topic_id=topic_id,
                coverage_status=SearchCoverageStatus.EXHAUSTED,
                stop_reason=f"request failed: {reason}",
                last_completed_interval_end=context.started_at_timestamp,
            ),
        )
