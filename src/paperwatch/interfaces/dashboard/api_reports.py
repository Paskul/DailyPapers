"""GET /api/v1/reports and /api/v1/reports/<YYYY-MM-DD> (docs/DASHBOARD_API.md): stored reports, items as data."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from paperwatch.app.operator_request_kinds import OperatorRequestKind
from paperwatch.config.sections.dashboard import request_inbox_path
from paperwatch.core.clock import parse_utc_timestamp
from paperwatch.interfaces.dashboard.api_papers import paper_links
from paperwatch.interfaces.dashboard.api_values import (
    DATE_PATTERN,
    ApiRequest,
    encode_cursor,
    not_found,
    page_of,
    parsed_json,
    require_table_cursor,
)
from paperwatch.interfaces.dashboard.write_requests import MAXIMUM_PENDING_REQUESTS
from paperwatch.pipeline.reporting.reading_highlights import limitation, main_result
from paperwatch.storage.dashboard_paper_queries import load_paper_feedback
from paperwatch.storage.dashboard_report_queries import (
    ReportItemRecord,
    ReportSummary,
    load_report_detail,
    load_report_items,
    load_report_summaries,
)
from paperwatch.storage.request_inbox import (
    OperatorRequestStatus,
    load_operator_request_page,
    open_request_inbox_read_only,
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
        "items": _report_items_json(request, report_date),
    }


def _report_items_json(request: ApiRequest, report_date: str) -> list[dict[str, Any]]:
    waiting = _waiting_feedback(request)
    return [
        {
            **_item_facts_json(item),
            "feedback": _current_verdicts(request, item.paper_id),
            "feedback_waiting": waiting.get(item.paper_id, []),
        }
        for item in load_report_items(request.connection, report_date)
    ]


def _item_facts_json(item: ReportItemRecord) -> dict[str, Any]:
    item_json = asdict(item)
    for stored_key in ("review_json", "arxiv_id", "doi"):
        del item_json[stored_key]
    item_json["revision_changes"] = parsed_json(item_json.pop("revision_changes_json"))
    content = parsed_json(item.review_json)
    content = content if isinstance(content, dict) else {}
    result = main_result(content)
    found = limitation(content)
    item_json["main_result"] = None if result is None else {"claim": result.claim, "conditions": result.conditions}
    item_json["limitation"] = (
        None if found is None else {"statement": found.statement, "inferred_by_reviewer": found.inferred_by_reviewer}
    )
    item_json["links"] = paper_links(item.arxiv_id, item.doi)
    return item_json


def _current_verdicts(request: ApiRequest, paper_id: str) -> list[dict[str, Any]]:
    """The stored verdicts that count now: the latest per topic, where one for every topic (`topic_key` null)
    replaces all before it. A `seed` verdict names a private example paper: an operator's only."""
    current: dict[str | None, str] = {}
    for feedback in load_paper_feedback(request.connection, paper_id):
        if feedback.verdict == "seed" and not request.viewer.is_operator:
            continue
        if feedback.topic_key is None:
            current.clear()
        current[feedback.topic_key] = feedback.verdict
    return [{"verdict": verdict, "topic_key": topic_key} for topic_key, verdict in current.items()]


def _waiting_feedback(request: ApiRequest) -> dict[str, list[dict[str, Any]]]:
    """Feedback requests the pipeline has not applied yet, by paper, oldest first. Which paper a feedback request
    concerns is the operator's only (write_requests.stored_request_json), so a viewer gets none."""
    if not request.viewer.is_operator:
        return {}
    inbox = open_request_inbox_read_only(request_inbox_path(request.app_config.state_dir))
    if inbox is None:
        return {}
    try:
        pending = load_operator_request_page(
            inbox, status=OperatorRequestStatus.PENDING, before_request_id=None, limit=MAXIMUM_PENDING_REQUESTS
        )
    finally:
        inbox.close()
    waiting: dict[str, list[dict[str, Any]]] = {}
    for stored in sorted(pending, key=lambda item: item.request_id):
        payload = parsed_json(stored.payload_json)
        if stored.kind != OperatorRequestKind.PAPER_FEEDBACK.value or not isinstance(payload, dict):
            continue
        waiting.setdefault(str(payload.get("paper_id")), []).append(
            {"verdict": payload.get("verdict"), "topic_key": payload.get("topic_key")}
        )
    return waiting
