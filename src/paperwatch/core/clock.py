"""Single source of "now" plus the one timestamp format stored in SQLite.

All stored timestamps are UTC strings in the fixed-width form 2026-11-19T14:05:00Z, so lexicographic order in SQL
equals chronological order. The report timezone (`[report] timezone`) decides only when a day begins: a report's day,
a day of spending, and the day of every limit paperwatch sets itself (`day_start_timestamp_at`). The paper providers'
request budgets count UTC days, because the providers reset them at midnight UTC (storage/outbound_ledger.py).
Tests can monkeypatch `utc_now` to control time.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time
from zoneinfo import ZoneInfo

STORED_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def utc_now() -> datetime:
    return datetime.now(UTC)


def format_utc_timestamp(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime(STORED_TIMESTAMP_FORMAT)


def utc_now_timestamp() -> str:
    return format_utc_timestamp(utc_now())


def parse_utc_timestamp(stored_timestamp: str) -> datetime:
    return datetime.strptime(stored_timestamp, STORED_TIMESTAMP_FORMAT).replace(tzinfo=UTC)


def start_of_day(day: date, timezone: ZoneInfo) -> datetime:
    """The moment `day` begins in `timezone`. A day can last 23 or 25 hours, so ask for the next one by its date
    instead of adding 24 hours. Where a clock change skips midnight, the day begins at the change."""
    return datetime.combine(day, time(0, 0), tzinfo=timezone)


def day_start_timestamp_at(moment: datetime, report_timezone: ZoneInfo) -> str:
    """When the day around `moment` began in the report timezone, as a stored timestamp. All of paperwatch's own daily
    limits (promotions, reference readings, comparisons, notes, downloads, ...) count from here, and so does
    everything that shows what they used today."""
    return format_utc_timestamp(start_of_day(moment.astimezone(report_timezone).date(), report_timezone))
