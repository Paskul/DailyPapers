"""Gap searches chosen by the research role: "select an unused approved query or year band when reviews
expose a gap. Record the gap, selected branch, parent review, and returned candidates."

A branch is one unit of a topic's historical search plan (paperwatch.pipeline.discovery.historical_search): one APPROVED
catalog query over one recency window. A unit is unused when it has no checkpoint yet, or its checkpoint has admitted
nothing and can still continue. So the model can only point at a search that already exists in the approved plan; it
never writes a query, and the host checks the branch id against the list it offered.
  * Offered (worker): the unused units of the topics the parent review addresses, oldest windows first, at most
    references.branches_offered_per_selection, and none once references.research_branches_per_day were requested
    today. A unit requested before is never offered again (no repeated searches).
  * Run (collector, `collect`): one page of each requested branch through the unit's own checkpoint, under the route
    research-branch:<query id>. Its new candidates count against the run's candidate safety limit
    (`collection.candidate_safety_limit_per_run`) like those of the historical search, but NOT against the plan's own
    budget: the plan's checkpoint is not updated, so a branch may admit up to a whole page beyond what the plan
    allows. They do count in the unit's checkpoint, so the plan's fair scheduling sees that window as served. The
    returned candidates are recorded on the branch and then screened like every other candidate.
  * Off: with `collection.historical_candidates_per_topic = 0` no branch is offered, and requested branches wait.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any
from zoneinfo import ZoneInfo

from paperwatch.config import CollectionSettings, ReferenceSettings
from paperwatch.core.clock import day_start_timestamp_at
from paperwatch.core.discovery_routes import RouteKind, research_branch_route
from paperwatch.core.errors import SourceAccessDenied
from paperwatch.core.plurals import count_noun
from paperwatch.core.topic_records import ActiveTopic
from paperwatch.pipeline.collection_context import CollectionContext
from paperwatch.pipeline.discovery.historical_search import (
    HISTORICAL_SEARCH_OFF_NOTE,
    HISTORY_WINDOW_CHECKPOINT_PREFIX,
    HistoricalSearchUnit,
    build_search_units,
    historical_query_groups,
    history_plan_key,
    is_historical_search_off,
    plan_windows,
    recency_schedule_settings,
)
from paperwatch.pipeline.discovery.paged_search import (
    SearchTarget,
    is_search_resumable,
    run_search_pages,
    search_parameters,
)
from paperwatch.providers.provider_requests import PublicationWindow, SearchResultOrder
from paperwatch.providers.public_query_catalog import build_public_query_catalog, find_public_query
from paperwatch.storage.database import write_transaction
from paperwatch.storage.discovery_branches import (
    ResearchBranchRequest,
    count_research_branches_requested_since,
    list_research_branches_with_status,
    load_requested_research_branch_keys,
    record_research_branch_request,
    settle_research_branch,
)
from paperwatch.storage.source_checkpoints import SourceCheckpoint, load_source_checkpoint

BRANCH_ID_PREFIX = "B"
BRANCH_STATUS_REQUESTED = "requested"
BRANCH_STATUS_DONE = "done"
BRANCH_STATUS_BLOCKED = "blocked"  # the query left the approved catalog; the branch cannot run
MAXIMUM_STORED_TEXT_CHARACTERS = 600


@dataclass(frozen=True)
class ResearchBranch:
    branch_id: str  # short id shown to the model, e.g. "B3"
    topic_id: str
    query_id: str
    provider_name: str
    public_value: str  # the approved public phrase or category: exactly what may be sent
    window_first_date: date
    window_last_date: date
    result_order: SearchResultOrder

    @property
    def branch_key(self) -> str:
        return f"{self.query_id}@{self.window_first_date.isoformat()}..{self.window_last_date.isoformat()}"

    def as_model_input(self) -> dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "topic_id": self.topic_id,
            "provider": self.provider_name,
            "search_terms": self.public_value,
            "publication_years": f"{self.window_first_date.year}-{self.window_last_date.year}",
        }


def count_branches_requested_today(connection: sqlite3.Connection, moment: datetime, report_timezone: ZoneInfo) -> int:
    return count_research_branches_requested_since(connection, day_start_timestamp_at(moment, report_timezone))


def offer_unused_branches(
    connection: sqlite3.Connection,
    topics: tuple[ActiveTopic, ...],
    collection_settings: CollectionSettings,
    reference_settings: ReferenceSettings,
    topic_ids: list[str],
    moment: datetime,
    report_timezone: ZoneInfo,
) -> list[ResearchBranch]:
    """Unused historical search windows of `topic_ids` (the collection settings define the windows) the research
    role may ask to run as gap searches, within the references section's daily and per-selection limits. None while
    the historical search is off."""
    if is_historical_search_off(collection_settings):
        return []
    requested_today = count_branches_requested_today(connection, moment, report_timezone)
    if requested_today >= reference_settings.research_branches_per_day:
        return []
    requested_branch_keys = load_requested_research_branch_keys(connection)
    query_catalog = build_public_query_catalog(topics)
    schedule_settings = recency_schedule_settings(collection_settings)
    unused_units: list[HistoricalSearchUnit] = []
    for topic_id in topic_ids:
        for historical_queries in historical_query_groups(topic_id, query_catalog):
            plan_checkpoint = load_source_checkpoint(
                connection, history_plan_key(topic_id, historical_queries, schedule_settings)
            )
            if plan_checkpoint is None:
                continue  # this phrase's historical search has not started; nothing to extend yet
            for unit in build_search_units(historical_queries, plan_windows(plan_checkpoint)):
                unit_checkpoint = load_source_checkpoint(connection, unit.checkpoint_key)
                is_unused = unit_checkpoint is None or (
                    unit_checkpoint.candidates_admitted == 0 and is_search_resumable(unit_checkpoint)
                )
                if is_unused and _branch_key_of_unit(unit) not in requested_branch_keys:
                    unused_units.append(unit)
    unused_units.sort(key=lambda unit: (-unit.window_position, unit.public_query.query_id))  # oldest windows first
    return [
        ResearchBranch(
            branch_id=f"{BRANCH_ID_PREFIX}{position}",
            topic_id=unit.public_query.topic_id,
            query_id=unit.public_query.query_id,
            provider_name=unit.public_query.provider_name,
            public_value=unit.public_query.public_value,
            window_first_date=unit.window.first_date,
            window_last_date=unit.window.last_date,
            result_order=unit.window.result_order,
        )
        for position, unit in enumerate(unused_units[: reference_settings.branches_offered_per_selection], start=1)
    ]


def _branch_key_of_unit(unit: HistoricalSearchUnit) -> str:
    return f"{unit.public_query.query_id}@{unit.window.first_date.isoformat()}..{unit.window.last_date.isoformat()}"


def record_branch_request(
    connection: sqlite3.Connection, branch: ResearchBranch, *, parent_review_id: str, gap_statement: str
) -> bool:
    """Store the chosen branch once (INSERT OR IGNORE on its key). Call inside the job's finish transaction."""
    return record_research_branch_request(
        connection,
        ResearchBranchRequest(
            branch_key=branch.branch_key,
            topic_id=branch.topic_id,
            query_id=branch.query_id,
            window_first_date=branch.window_first_date.isoformat(),
            window_last_date=branch.window_last_date.isoformat(),
            result_order=str(branch.result_order),
            parent_review_id=parent_review_id,
            gap_statement=gap_statement[:MAXIMUM_STORED_TEXT_CHARACTERS],
            branch_status=BRANCH_STATUS_REQUESTED,
        ),
    )


# --------------------------------------------------------------------------------------------------------------------
# Collector: run the requested branches
# --------------------------------------------------------------------------------------------------------------------


def run_requested_research_branches(context: CollectionContext) -> list[str]:
    connection = context.connection
    requested_branches = list_research_branches_with_status(connection, BRANCH_STATUS_REQUESTED)
    if not requested_branches:
        return []
    if is_historical_search_off(context.collection_settings):  # they stay requested, and run once it is on again
        return [
            f"Research branches: {len(requested_branches)} requested, not run: historical search {HISTORICAL_SEARCH_OFF_NOTE}"
        ]
    query_catalog = build_public_query_catalog(context.topics)
    report_lines = []
    for branch_row in requested_branches:
        try:
            public_query = find_public_query(query_catalog, branch_row.query_id)
        except SourceAccessDenied:
            _settle_branch(
                connection,
                branch_row.branch_key,
                BRANCH_STATUS_BLOCKED,
                stop_reason="its query is no longer in the approved catalog (its topic or phrase changed)",
            )
            report_lines.append(f"Research branch {branch_row.branch_key}: blocked (query no longer approved)")
            continue
        target = SearchTarget(
            public_query.provider_name,
            public_query.query_id,
            PublicationWindow(
                date.fromisoformat(branch_row.window_first_date), date.fromisoformat(branch_row.window_last_date)
            ),
            research_branch_route(public_query.query_id),
            RouteKind.HISTORICAL_SEARCH,
            SearchResultOrder(branch_row.result_order),
        )
        unit_checkpoint_key = (
            f"{HISTORY_WINDOW_CHECKPOINT_PREFIX}{public_query.query_id}:"
            f"{branch_row.window_first_date}..{branch_row.window_last_date}"
        )
        unit_checkpoint = load_source_checkpoint(connection, unit_checkpoint_key) or SourceCheckpoint(
            search_key=unit_checkpoint_key,
            source_name=public_query.provider_name,
            topic_id=branch_row.topic_id,
            query_parameters=search_parameters(target, public_query.public_value),
        )
        summary = run_search_pages(context, unit_checkpoint, target, maximum_pages=1)
        final_checkpoint = summary.final_checkpoint
        if summary.pages_fetched == 0 and final_checkpoint is not None and is_search_resumable(final_checkpoint):
            # Blocked for now (outage, request budget) or the safety limit reached: it stays requested for next run.
            report_lines.append(
                f"Research branch {branch_row.branch_key}: waiting "
                f"({final_checkpoint.stop_reason or final_checkpoint.coverage_status})"
            )
            continue
        returned_paper_ids = list(dict.fromkeys(summary.ingestion.catalogued_paper_ids))
        _settle_branch(
            connection,
            branch_row.branch_key,
            BRANCH_STATUS_DONE,
            stop_reason=final_checkpoint.stop_reason if final_checkpoint else None,
            returned_record_count=summary.ingestion.records_received,
            new_paper_count=summary.ingestion.new_papers_admitted,
            returned_paper_ids=returned_paper_ids,
        )
        report_lines.append(
            f"Research branch {branch_row.branch_key}: {count_noun(summary.ingestion.records_received, 'record')}, "
            f"{count_noun(summary.ingestion.new_papers_admitted, 'new candidate')}"
        )
    return report_lines


def _settle_branch(
    connection: sqlite3.Connection,
    branch_key: str,
    branch_status: str,
    *,
    stop_reason: str | None,
    returned_record_count: int = 0,
    new_paper_count: int = 0,
    returned_paper_ids: list[str] | None = None,
) -> None:
    with write_transaction(connection):
        settle_research_branch(
            connection,
            branch_key,
            branch_status,
            stop_reason=(stop_reason or "")[:MAXIMUM_STORED_TEXT_CHARACTERS] or None,
            returned_record_count=returned_record_count,
            new_paper_count=new_paper_count,
            returned_paper_ids=returned_paper_ids or [],
        )
