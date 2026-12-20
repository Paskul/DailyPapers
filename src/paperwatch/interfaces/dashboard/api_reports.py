"""GET /api/v1/reports and /api/v1/reports/<YYYY-MM-DD> (docs/DASHBOARD_API.md): stored reports, items as data."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from paperwatch.core.clock import parse_utc_timestamp
from paperwatch.interfaces.dashboard.api_values import (
    DATE_PATTERN,
    ApiRequest,
    encode_cursor,
    not_found,
    page_of,
    parsed_json,
    require_table_cursor,
)
from paperwatch.storage.dashboard_report_queries import (
    ReportSummary,
    load_report_detail,
    load_report_items,
    load_report_summaries,
)


def describe_cutoff_kind(summary: ReportSummary) -> str:
    """Which cutoff a report has: `scheduled`; `early` (published before the scheduled cutoff, cut off then); or
    `one_off` (published after it by `report --now`, e.g. `run --once`, and cut off at that moment). Both off-schedule
    kinds are stored with `published_early` set; only the two cutoffs tell them apart."""
    if not summary.published_early:
        return "scheduled"
    if parse_utc_timestamp(summary.cutoff_at) > parse_utc_timestamp(summary.scheduled_cutoff_at):
        return "one_off"
    return "early"


def report_summary_json(summary: ReportSummary) -> dict[str, Any]:
    return {**asdict(summary), "cutoff_kind": describe_cutoff_kind(summary)}


def build_report_list(request: ApiRequest) -> dict[str, Any]:
    limit = request.page_size()
    cursor = require_table_cursor(request.cursor(), str)
    rows, has_more = page_of(
        load_report_summaries(request.connection, before_report_date=cursor[0] if cursor else None, limit=limit + 1),
        limit,
    )
    return {
        "items": [report_summary_json(summary) for summary in rows],
        "next_cursor": encode_cursor([rows[-1].report_date]) if has_more else None,
        "limit": limit,
    }


def build_report_detail(request: ApiRequest) -> dict[str, Any]:
    report_date = request.path_parameter or ""
    if not DATE_PATTERN.match(report_date):
        raise not_found("no such report")
    detail = load_report_detail(request.connection, report_date)
    if detail is None:
        raise not_found("no such report")
    return {
        **report_summary_json(detail.summary),
        "synthesis": parsed_json(detail.synthesis_json),
        "fallback_reason": detail.fallback_reason,
        "items": [
            {
                **{key: value for key, value in asdict(item).items() if key != "revision_changes_json"},
                "revision_changes": parsed_json(item.revision_changes_json),
            }
            for item in load_report_items(request.connection, report_date)
        ],
    }
