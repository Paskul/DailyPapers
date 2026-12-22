"""Walk the works that cite one catalogued work, newest first, across runs, and later re-check for new ones.

A walk is a small state that a caller stores as a checkpoint (`to_checkpoint_text`, e.g. in
source_checkpoints.cursor) and passes back on the next run:

    first walk     no lower bound; each page moves `latest_date` back to the oldest publication date it held, so the
                   next request asks for works published up to that day (inclusive) instead of a deeper page number.
                   New citing works that appear meanwhile are newer, so they never shift the walk.
    re-check       once a walk reaches the end, the next one walks back to RECHECK_LOOKBACK before the newest date
                   seen (inclusive). OpenAlex lists many works weeks after their publication date, so only reading
                   those days again finds them; older citing works are not fetched again.

Only days up to the run's own day count as seen: a citing work dated later (in-press and issue dates are often months
ahead) is catalogued, but it does not move the next re-check's lower bound past today, which would skip every work
published in between until that date passed.
Works published on the walk's boundary day are fetched twice; the catalog merges them. When more than a page of
works share one day, the walk pages within that day. OpenAlex orders works of the same day in no fixed way, so a day
with more citing works than a page holds may be read incompletely; such days are rare for single works.
The state holds only dates and counters, and is validated again when read back, so a damaged checkpoint can only
restart the walk, never shape a request.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from datetime import date, timedelta

from paperwatch.core.errors import SourceAccessDenied
from paperwatch.core.paper_records import ParsedSearchPage
from paperwatch.providers.provider_requests import (
    CITING_WORKS_PAGE_SIZE,
    EARLIEST_PUBLICATION_YEAR,
    OPENALEX_BASIC_PAGING_RESULT_LIMIT,
    CitingWorksWindow,
)

DAY_PRECISION_DATE_LENGTH = len("2026-01-31")
RECHECK_LOOKBACK = timedelta(days=90)  # a citing work listed later than this is not found
MAXIMUM_PAGE_NUMBER = OPENALEX_BASIC_PAGING_RESULT_LIMIT // CITING_WORKS_PAGE_SIZE


@dataclass(frozen=True)
class CitingWorksWalk:
    earliest_date: date | None = None  # the walk's newest date seen before it began; None: the whole history
    latest_date: date | None = None  # works up to this day (inclusive) are still to be read; None: the newest
    page_number: int = 1  # page within the current window (more than one only inside a crowded day)
    newest_date_seen: date | None = None  # newest publication date read so far, never after the run's day
    completed_walks: int = 0  # 0 while the first walk runs; then the number of finished walks

    @property
    def is_rechecking(self) -> bool:
        """True once the full history was walked: the current walk only looks for newer citing works."""
        return self.completed_walks > 0

    def request_window(self) -> CitingWorksWindow:
        earliest_date = self.earliest_date
        if earliest_date and self.is_rechecking:
            earliest_date = max(date(EARLIEST_PUBLICATION_YEAR, 1, 1), earliest_date - RECHECK_LOOKBACK)
        return CitingWorksWindow(earliest_date, self.latest_date, self.page_number)

    def after_page(self, page: ParsedSearchPage, *, run_day: date) -> CitingWorksWalk:
        """The walk after one page of results came back for `request_window()`, on `run_day` (UTC). Dates after
        `run_day` never become `newest_date_seen`, so a re-check never starts in the future."""
        page_dates = sorted(
            date.fromisoformat(record.first_published_date)
            for record in page.records
            if record.first_published_date and len(record.first_published_date) == DAY_PRECISION_DATE_LENGTH
        )
        known_dates = page_dates[-1:] + ([self.newest_date_seen] if self.newest_date_seen else [])
        newest_date_seen = min(max(known_dates), run_day) if known_dates else None
        if page.raw_entry_count < CITING_WORKS_PAGE_SIZE:  # the last page of this walk
            return CitingWorksWalk(
                earliest_date=newest_date_seen or self.earliest_date,
                newest_date_seen=newest_date_seen,
                completed_walks=self.completed_walks + 1,
            )
        if not page_dates:  # a full page without dated works: keep paging the same window
            return self._next_page_or_skip_day(newest_date_seen, self.latest_date)
        oldest_date = page_dates[0]
        if self.latest_date is None or oldest_date < self.latest_date:
            # Continue from the oldest day on this page; if the whole page was that one day, its first page is read.
            whole_page_is_one_day = page_dates[-1] == oldest_date and len(page_dates) == page.raw_entry_count
            return replace(
                self,
                latest_date=oldest_date,
                page_number=2 if whole_page_is_one_day else 1,
                newest_date_seen=newest_date_seen,
            )
        return self._next_page_or_skip_day(newest_date_seen, oldest_date)

    def _next_page_or_skip_day(self, newest_date_seen: date | None, crowded_day: date | None) -> CitingWorksWalk:
        if self.page_number < MAXIMUM_PAGE_NUMBER:
            return replace(self, page_number=self.page_number + 1, newest_date_seen=newest_date_seen)
        # OpenAlex pages no deeper: give up on the rest of this day and continue with the day before it.
        return replace(
            self,
            latest_date=crowded_day - timedelta(days=1) if crowded_day else None,
            page_number=1,
            newest_date_seen=newest_date_seen,
        )

    def to_checkpoint_text(self) -> str:
        return json.dumps(
            {
                "earliest_date": _format_date(self.earliest_date),
                "latest_date": _format_date(self.latest_date),
                "page_number": self.page_number,
                "newest_date_seen": _format_date(self.newest_date_seen),
                "completed_walks": self.completed_walks,
            },
            sort_keys=True,
        )

    @classmethod
    def from_checkpoint_text(cls, checkpoint_text: str | None) -> CitingWorksWalk:
        """The stored walk, or a fresh walk when nothing (or nothing valid) is stored."""
        if not checkpoint_text:
            return cls()
        try:
            stored = json.loads(checkpoint_text)
            walk = cls(
                earliest_date=_parse_date(stored["earliest_date"]),
                latest_date=_parse_date(stored["latest_date"]),
                page_number=_require_count(stored["page_number"], 1, MAXIMUM_PAGE_NUMBER),
                newest_date_seen=_parse_date(stored["newest_date_seen"]),
                completed_walks=_require_count(stored["completed_walks"], 0, 1_000_000),
            )
            walk.request_window()  # validates the dates as a request window
        except (ValueError, TypeError, KeyError, AttributeError, SourceAccessDenied):
            return cls()
        return walk


def _format_date(value: date | None) -> str | None:
    return value.isoformat() if value else None


def _parse_date(raw_value: object) -> date | None:
    if raw_value is None:
        return None
    if not isinstance(raw_value, str) or len(raw_value) != DAY_PRECISION_DATE_LENGTH:
        raise ValueError("not a day")
    return date.fromisoformat(raw_value)


def _require_count(raw_value: object, minimum: int, maximum: int) -> int:
    if isinstance(raw_value, bool) or not isinstance(raw_value, int) or not minimum <= raw_value <= maximum:
        raise ValueError("count out of range")
    return raw_value
