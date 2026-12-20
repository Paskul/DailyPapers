"""Semantic search: the 50 works OpenAlex finds closest in meaning to each approved phrase of each active topic.

Each phrase is searched at most once per discovery.semantic_search_interval_hours (checkpoint
`openalex-semantic:<query id>`). Due phrases run least recently searched first, ties by topic priority, so when
OpenAlex's `searches` cost pool runs short every topic still gets its turn on a later run. Each found paper keeps its
rank in the result list (paper_discoveries.reported_rank) under the route `openalex-semantic:<query id>`.

A phrase whose request was sent and failed waits a week (failed_request_waits.py) while the others go first.

Sends to api.openalex.org: one approved public phrase (search.semantic=...), by catalog id; never the question.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping

from paperwatch.config.sections.discovery import DiscoverySettings
from paperwatch.core.clock import parse_utc_timestamp
from paperwatch.core.discovery_routes import openalex_semantic_route
from paperwatch.core.errors import ProviderUnavailable, SourceAccessDenied, SourceInputError
from paperwatch.core.plurals import count_noun
from paperwatch.pipeline.admission_filter import describe_left_out
from paperwatch.pipeline.collection_context import CollectionContext
from paperwatch.pipeline.discovery.expansion_sources import is_due, record_switched_off
from paperwatch.pipeline.discovery.failed_request_waits import is_waiting_after_failed_request, note_failed_request
from paperwatch.pipeline.page_ingestion import PageIngestionResult, ingest_records_with_checkpoints
from paperwatch.providers.discovery_pages import fetch_semantic_search_results
from paperwatch.providers.provider_pauses import counts_against_the_record, describe_stop_by_provider_problem
from paperwatch.providers.public_query_catalog import QUERY_KIND_KEYWORDS, PublicQuery, build_public_query_catalog
from paperwatch.storage.discovery_route_runs import RouteRun, RouteRunOutcome, record_route_run
from paperwatch.storage.source_checkpoints import SearchCoverageStatus, SourceCheckpoint, load_source_checkpoint

ROUTE_FAMILY = "openalex-semantic"
SEMANTIC_SEARCH_CHECKPOINT_PREFIX = "openalex-semantic:"
SEMANTIC_SEARCH_RETRY_PREFIX = (
    "openalex-semantic-retry:"  # a phrase whose request failed waits (failed_request_waits.py)
)


def run_semantic_searches(context: CollectionContext, discovery_settings: DiscoverySettings) -> list[str]:
    """Search every due phrase once. Returns lines for the operator."""
    if not discovery_settings.semantic_search_enabled:
        return [record_switched_off(context, ROUTE_FAMILY, "discovery.semantic_search_enabled")]
    due_searches: list[tuple[PublicQuery, SourceCheckpoint]] = []
    for public_query in _approved_openalex_phrases(context):
        checkpoint = load_source_checkpoint(
            context.connection, SEMANTIC_SEARCH_CHECKPOINT_PREFIX + public_query.query_id
        )
        if is_due(
            checkpoint, context, discovery_settings.semantic_search_interval_hours
        ) and not is_waiting_after_failed_request(context, SEMANTIC_SEARCH_RETRY_PREFIX + public_query.query_id):
            due_searches.append((public_query, checkpoint or _new_checkpoint(public_query)))
    priorities = {topic.topic_id: topic.priority for topic in context.topics}
    due_searches.sort(
        key=lambda due: (
            due[1].last_completed_interval_end is not None,
            parse_utc_timestamp(due[1].last_completed_interval_end) if due[1].last_completed_interval_end else 0,
            -priorities.get(due[0].topic_id, 1.0),
        )
    )
    searched = records_returned = new_records = 0
    left_out_by_reason: Counter[str] = Counter()
    stopped_reason: str | None = None
    for public_query, checkpoint in due_searches:
        if stopped_reason is not None:
            _record(context, public_query, RouteRunOutcome.BLOCKED, stop_reason=f"not run: {stopped_reason}")
            continue
        discovery_route = openalex_semantic_route(public_query.query_id)
        admission_limit = context.candidate_budget.remaining_for_route(discovery_route)
        if admission_limit == 0:
            stopped_reason = "the run's candidate safety limit was reached"
            _record(context, public_query, RouteRunOutcome.BLOCKED, stop_reason=stopped_reason)
            continue
        try:
            parsed_page = fetch_semantic_search_results(
                context.gateway, query_id=public_query.query_id, discovery_route=discovery_route
            )
        except ProviderUnavailable as provider_wide_problem:
            if counts_against_the_record(provider_wide_problem):
                # This phrase's own request failed: it waits, so the next run searches the other phrases first.
                note_failed_request(
                    context,
                    SEMANTIC_SEARCH_RETRY_PREFIX + public_query.query_id,
                    source_name="openalex",
                    reason=str(provider_wide_problem),
                    topic_id=public_query.topic_id,
                )
            stopped_reason = describe_stop_by_provider_problem(provider_wide_problem)
            _record(context, public_query, RouteRunOutcome.BLOCKED, stop_reason=stopped_reason)
            continue
        except (SourceAccessDenied, SourceInputError) as refusal:  # a used-up cost pool is an access refusal too
            stopped_reason = f"[{refusal.failed_component}] {refusal}"
            _record(context, public_query, RouteRunOutcome.BLOCKED, stop_reason=stopped_reason)
            continue

        def completed_checkpoint(
            page_result: PageIngestionResult,
            checkpoint: SourceCheckpoint = checkpoint,
            total: int = len(parsed_page.records),
        ) -> list[SourceCheckpoint]:
            if page_result.was_stopped_by_admission_limit:
                return []  # not complete: the next run searches the phrase again
            return [
                SourceCheckpoint(
                    search_key=checkpoint.search_key,
                    source_name="openalex",
                    topic_id=checkpoint.topic_id,
                    query_parameters=checkpoint.query_parameters,
                    coverage_status=SearchCoverageStatus.EXHAUSTED,
                    stop_reason=f"{count_noun(total, 'nearest work')} returned (OpenAlex serves at most 50)",
                    candidates_admitted=checkpoint.candidates_admitted + page_result.new_papers_admitted,
                    last_completed_interval_end=context.started_at_timestamp,
                )
            ]

        page_result = ingest_records_with_checkpoints(
            context.connection,
            parsed_page.records,  # in rank order; a cut keeps the best ranks
            admission_limit=admission_limit,
            active_seed_paper_ids=context.active_seed_paper_ids,
            admission_filter=context.admission_filter,
            max_attempts_per_job=context.max_attempts_per_job,
            checkpoints_after_page=completed_checkpoint,
        )
        context.candidate_budget.record_route_admissions(discovery_route, page_result.new_papers_admitted)
        if page_result.was_stopped_by_admission_limit:
            context.candidate_budget.record_cut(discovery_route, page_result.skipped_over_admission_limit)
        searched += 1
        records_returned += page_result.records_received
        new_records += page_result.new_papers_admitted
        left_out_by_reason.update(page_result.left_out_by_reason)
        _record(
            context,
            public_query,
            RouteRunOutcome.RAN,
            records_returned=page_result.records_received,
            new_records=page_result.new_papers_admitted,
            left_out_by_reason=page_result.left_out_by_reason,
            stop_reason="cut by the run's candidate safety limit"
            if page_result.was_stopped_by_admission_limit
            else None,
        )
    line = (
        f"Semantic search: {searched} of {count_noun(len(due_searches), 'due phrase')} searched, {count_noun(records_returned, 'record')}, "
        f"{new_records} new"
        + "".join(f", {left_out}" for left_out in (describe_left_out(left_out_by_reason),) if left_out)
    )
    return [line + (f"; stopped: {stopped_reason}" if stopped_reason else "")]


def _approved_openalex_phrases(context: CollectionContext) -> list[PublicQuery]:
    """Each active topic's approved OpenAlex phrases (the catalog holds only approved phrases of active topics)."""
    return [
        public_query
        for public_query in build_public_query_catalog(context.topics).values()
        if public_query.provider_name == "openalex" and public_query.query_kind == QUERY_KIND_KEYWORDS
    ]


def _new_checkpoint(public_query: PublicQuery) -> SourceCheckpoint:
    return SourceCheckpoint(
        search_key=SEMANTIC_SEARCH_CHECKPOINT_PREFIX + public_query.query_id,
        source_name="openalex",
        topic_id=public_query.topic_id,
        query_parameters={"query_id": public_query.query_id, "public_value": public_query.public_value},
    )


def _record(
    context: CollectionContext,
    public_query: PublicQuery,
    outcome: RouteRunOutcome,
    *,
    records_returned: int = 0,
    new_records: int = 0,
    left_out_by_reason: Mapping[str, int] | None = None,
    stop_reason: str | None = None,
) -> None:
    record_route_run(
        context.connection,
        RouteRun(
            coverage_key=openalex_semantic_route(public_query.query_id),
            route_family=ROUTE_FAMILY,
            run_started_at=context.started_at_timestamp,
            outcome=outcome,
            topic_id=public_query.topic_id,
            query_id=public_query.query_id,
            records_returned=records_returned,
            new_records=new_records,
            left_out_by_reason=left_out_by_reason or {},
            stop_reason=stop_reason,
        ),
    )
