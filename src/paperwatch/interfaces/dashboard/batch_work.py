"""The batch route's data for the dashboard: parked jobs and open batches with their age, as plain JSON values.

One function, `describe_batch_work`, for the dashboard page to call; nothing else of the page depends on it.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from typing import Any

from paperwatch.core.clock import format_utc_timestamp
from paperwatch.storage.batch_requests import summarize_batch_work


def describe_batch_work(connection: sqlite3.Connection, *, now: datetime) -> dict[str, Any]:
    summary = summarize_batch_work(connection)
    return {
        "parked_jobs": summary.parked_job_count,
        "oldest_parked_since": (
            format_utc_timestamp(summary.oldest_parked_since) if summary.oldest_parked_since else None
        ),
        "oldest_parked_age_seconds": (
            int((now - summary.oldest_parked_since).total_seconds()) if summary.oldest_parked_since else None
        ),
        "requests_not_submitted": summary.pending_request_count,
        "open_batches": [
            {
                "model": open_batch.model_name,
                "batch_id": open_batch.provider_batch_id,
                "status": open_batch.status.value,
                "requests": open_batch.request_count,
                "submitted_at": format_utc_timestamp(open_batch.submitted_at),
                "age_seconds": int((now - open_batch.submitted_at).total_seconds()),
            }
            for open_batch in summary.open_batches
        ],
    }
