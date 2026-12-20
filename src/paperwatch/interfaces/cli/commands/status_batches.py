"""The batch route's section of `paperwatch status`: jobs parked for a batch, requests not yet submitted, and the
open batches with their age."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta

from paperwatch.core.clock import utc_now
from paperwatch.core.plurals import count_noun
from paperwatch.storage.batch_requests import summarize_batch_work


def print_batch_work(connection: sqlite3.Connection, *, now: datetime | None = None) -> None:
    summary = summarize_batch_work(connection)
    if not summary.parked_job_count and not summary.pending_request_count and not summary.open_batches:
        return  # nothing uses the batch route: no line
    moment = now or utc_now()
    parked_age = (
        f", oldest parked {describe_batch_age(moment - summary.oldest_parked_since)} ago"
        if summary.oldest_parked_since
        else ""
    )
    print(
        f"Batches: {count_noun(summary.parked_job_count, 'job')} waiting for a batch{parked_age}; "
        f"{count_noun(summary.pending_request_count, 'request')} not submitted yet; "
        f"{count_noun(len(summary.open_batches), 'open batch', 'open batches')}"
    )
    for open_batch in summary.open_batches:
        batch_name = open_batch.provider_batch_id or "(submission not confirmed yet)"
        print(
            f"  {open_batch.model_name}: {batch_name} {open_batch.status.value}, "
            f"{count_noun(open_batch.request_count, 'request')}, submitted {describe_batch_age(moment - open_batch.submitted_at)} ago"
        )


def describe_batch_age(age: timedelta) -> str:
    minutes = max(int(age.total_seconds() // 60), 0)
    return f"{minutes // 60} h {minutes % 60} min" if minutes >= 60 else f"{minutes} min"
