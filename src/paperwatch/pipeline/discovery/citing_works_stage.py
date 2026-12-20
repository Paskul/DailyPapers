"""Forward citations: the works that cite each topic's seeds and well-rated readings, newest first.

Per cited paper, the walk state (providers/citing_works_walk.py) is the cursor of the checkpoint
`openalex-citing:<paper id>`, saved with each page's records in one transaction. A first walk reads the whole history
across runs; a finished walk is re-checked for newer citing works every discovery.citing_works_recheck_interval_hours.
Each found paper gets the discovery route `openalex-citing:<cited paper id>` and a citation edge to the cited paper.

Budget: discovery.citing_works_pages_per_run pages per run, shared between topics by priority (least served first),
at most discovery.citing_works_pages_per_work_per_run pages per cited paper. OpenAlex's own request and cost budgets
apply on top (the `lists` cost pool). An outage or a used-up budget stops the stage for this run; the walks resume. A work, phrase or batch whose own request was sent and failed waits a week (failed_request_waits.py) while the others go first.

Sends to api.openalex.org: the cited paper's OpenAlex id (filter=cites:W...), a publication-date window, a page.
"""

from __future__ import annotations

import sqlite3
from collections import Counter
from dataclasses import dataclass, field

from paperwatch.config.sections.discovery import DiscoverySettings
from paperwatch.core.discovery_routes import openalex_citing_route
from paperwatch.core.errors import (
    ProviderUnavailable,
    SourceAccessDenied,
    SourceInputError,
    SourceRequestBudgetExhausted,
)
from paperwatch.core.plurals import choose_by_count, count_noun
from paperwatch.core.scholarly_identifiers import OPENALEX_SCHEME, normalize_identifier
from paperwatch.pipeline.admission_filter import describe_left_out
from paperwatch.pipeline.collection_context import CollectionContext
from paperwatch.pipeline.discovery.expansion_sources import (
    ExpansionSource,
    OpenAlexIdResolver,
    TopicSources,
    collect_topic_sources,
    is_due,
    pick_least_served_topic,
    record_switched_off,
)
from paperwatch.pipeline.discovery.failed_request_waits import is_waiting_after_failed_request, note_failed_request
from paperwatch.pipeline.page_ingestion import PageIngestionResult, ingest_records_with_checkpoints
from paperwatch.providers.citing_works_walk import CitingWorksWalk
from paperwatch.providers.discovery_pages import fetch_citing_works_page
from paperwatch.providers.provider_pauses import counts_against_the_record, describe_stop_by_provider_problem
from paperwatch.storage.discovery_route_runs import RouteRun, RouteRunOutcome, record_route_run
from paperwatch.storage.research_graph import record_citation_edge
from paperwatch.storage.source_checkpoints import SearchCoverageStatus, SourceCheckpoint, load_source_checkpoint

ROUTE_FAMILY = "openalex-citing"
CITING_WORKS_PROVENANCE = "openalex:cites"
CITING_WORKS_CHECKPOINT_PREFIX = "openalex-citing:"
CITING_WORKS_RETRY_PREFIX = "openalex-citing-retry:"  # a work whose request failed waits (failed_request_waits.py)


@dataclass
class TopicCitingWork:
    """One topic's part in this run: the works still to walk, and what was fetched for it."""

    sources: TopicSources
    works_to_walk: list[tuple[ExpansionSource, str]]  # (source, OpenAlex work id), in walking order
    pages_fetched: int = 0
    records_returned: int = 0
    new_records: int = 0
    left_out_by_reason: Counter[str] = field(default_factory=Counter)
    works_walked: int = 0
    sources_without_openalex_id: int = 0
    works_waiting_after_failure: int = 0
    notes: list[str] = field(default_factory=list)


def run_citing_works(
    context: CollectionContext, discovery_settings: DiscoverySettings, *, allow_seed_lookups: bool
) -> list[str]:
    """Walk citing works for every active topic within the run's page budget. Returns lines for the operator."""
    if not discovery_settings.citing_works_enabled:
        return [record_switched_off(context, ROUTE_FAMILY, "discovery.citing_works_enabled")]
    resolver = OpenAlexIdResolver(context, discovery_settings.openalex_id_lookups_per_run)
    plans = {
        topic_sources.topic.topic_id: _plan_topic(context, discovery_settings, topic_sources, resolver)
        for topic_sources in collect_topic_sources(context, discovery_settings, allow_seed_lookups=allow_seed_lookups)
    }
    pages_left = discovery_settings.citing_works_pages_per_run
    walked_this_run: set[str] = set()  # a work shared by two topics is walked once
    stopped_reason = resolver.stopped_reason
    while pages_left > 0 and stopped_reason is None:
        topic_id = pick_least_served_topic(
            [topic_id for topic_id, plan in plans.items() if plan.works_to_walk],
            {topic_id: plan.pages_fetched for topic_id, plan in plans.items()},
            context.topics,
        )
        if topic_id is None:
            break
        plan = plans[topic_id]
        source, work_id = plan.works_to_walk.pop(0)
        if source.paper_id in walked_this_run:
            continue
        walked_this_run.add(source.paper_id)
        pages_used, stopped_reason = _walk_one_work(
            context,
            plan,
            source,
            work_id,
            min(pages_left, discovery_settings.citing_works_pages_per_work_per_run),
        )
        pages_left -= pages_used
    return [_finish_topic(context, plan, stopped_reason, pages_left) for plan in plans.values()]


def _plan_topic(
    context: CollectionContext,
    discovery_settings: DiscoverySettings,
    topic_sources: TopicSources,
    resolver: OpenAlexIdResolver,
) -> TopicCitingWork:
    """The topic's works that are due, unfinished walks first, then never-walked works, then due re-checks."""
    unfinished, never_walked, rechecks = [], [], []
    plan = TopicCitingWork(topic_sources, [])
    for source in topic_sources.eligible:
        work_id = resolver.openalex_work_id(source.paper_id)
        if work_id is None:
            plan.sources_without_openalex_id += 1
            continue
        if is_waiting_after_failed_request(context, CITING_WORKS_RETRY_PREFIX + source.paper_id):
            plan.works_waiting_after_failure += 1
            continue
        checkpoint = load_source_checkpoint(context.connection, CITING_WORKS_CHECKPOINT_PREFIX + source.paper_id)
        if checkpoint is None:
            never_walked.append((source, work_id))
        elif checkpoint.coverage_status != SearchCoverageStatus.EXHAUSTED:
            unfinished.append((source, work_id))
        elif is_due(checkpoint, context, discovery_settings.citing_works_recheck_interval_hours):
            rechecks.append((source, work_id))
    plan.works_to_walk = unfinished + never_walked + rechecks
    return plan


def _walk_one_work(
    context: CollectionContext, plan: TopicCitingWork, source: ExpansionSource, work_id: str, maximum_pages: int
) -> tuple[int, str | None]:
    """Fetch up to `maximum_pages` pages of one work's citing works. Returns (pages fetched, reason the whole stage
    must stop, or None)."""
    checkpoint_key = CITING_WORKS_CHECKPOINT_PREFIX + source.paper_id
    checkpoint = load_source_checkpoint(context.connection, checkpoint_key) or SourceCheckpoint(
        search_key=checkpoint_key, source_name="openalex", query_parameters={"cited_paper_id": source.paper_id}
    )
    walk = CitingWorksWalk.from_checkpoint_text(checkpoint.cursor)
    discovery_route = openalex_citing_route(source.paper_id)
    cited_identifier = normalize_identifier(OPENALEX_SCHEME, work_id)
    pages_fetched = 0
    plan.works_walked += 1
    while pages_fetched < maximum_pages:
        admission_limit = context.candidate_budget.remaining_for_route(discovery_route)
        if admission_limit == 0:
            return pages_fetched, "the run's candidate safety limit was reached"
        try:
            citing_page = fetch_citing_works_page(
                context.gateway,
                cited_openalex_provider_id=f"{OPENALEX_SCHEME}:{work_id}",
                walk=walk,
                discovery_route=discovery_route,
                run_day=context.started_at.date(),
            )
        except (SourceRequestBudgetExhausted, ProviderUnavailable) as provider_wide_problem:
            if isinstance(provider_wide_problem, ProviderUnavailable) and counts_against_the_record(
                provider_wide_problem
            ):
                # This work's own request failed: it waits, so the next run walks other works first.
                note_failed_request(
                    context,
                    CITING_WORKS_RETRY_PREFIX + source.paper_id,
                    source_name="openalex",
                    reason=str(provider_wide_problem),
                )
            return pages_fetched, (
                describe_stop_by_provider_problem(provider_wide_problem)
                if isinstance(provider_wide_problem, ProviderUnavailable)
                else f"[{provider_wide_problem.failed_component}] {provider_wide_problem}"
            )
        except (SourceAccessDenied, SourceInputError) as work_problem:
            plan.notes.append(f"a cited paper was skipped: {work_problem}")
            return pages_fetched, None
        pages_fetched += 1
        plan.pages_fetched += 1
        walk_after_page = citing_page.next_walk
        walk_finished = walk_after_page.completed_walks > walk.completed_walks

        def record_edges(connection: sqlite3.Connection, page_result: PageIngestionResult) -> None:
            for citing_paper_id in dict.fromkeys(page_result.catalogued_paper_ids):
                if citing_paper_id != source.paper_id:
                    record_citation_edge(
                        connection,
                        citing_paper_id=citing_paper_id,
                        cited_identifier=cited_identifier,  # called synchronously in this iteration
                        provenance=CITING_WORKS_PROVENANCE,
                    )

        def checkpoint_after_page(page_result: PageIngestionResult) -> list[SourceCheckpoint]:
            if page_result.was_stopped_by_admission_limit:  # the safety limit cut the page: read it again later
                return [checkpoint]  # noqa: B023  # called synchronously in this iteration
            return [
                SourceCheckpoint(
                    search_key=checkpoint_key,
                    source_name="openalex",
                    query_parameters={"cited_paper_id": source.paper_id},
                    cursor=walk_after_page.to_checkpoint_text(),  # noqa: B023  # called synchronously
                    coverage_status=SearchCoverageStatus.EXHAUSTED
                    if walk_finished  # noqa: B023  # called synchronously in this iteration
                    else SearchCoverageStatus.ACTIVE,
                    stop_reason="walked to the oldest citing work" if walk_finished else None,  # noqa: B023
                    candidates_admitted=checkpoint.candidates_admitted + page_result.new_papers_admitted,  # noqa: B023
                    last_completed_interval_end=context.started_at_timestamp
                    if walk_finished  # noqa: B023  # called synchronously in this iteration
                    else checkpoint.last_completed_interval_end,  # noqa: B023
                )
            ]

        page_result = ingest_records_with_checkpoints(
            context.connection,
            citing_page.page.records,
            admission_limit=admission_limit,
            active_seed_paper_ids=context.active_seed_paper_ids,
            admission_filter=context.admission_filter,
            max_attempts_per_job=context.max_attempts_per_job,
            checkpoints_after_page=checkpoint_after_page,
            after_records_in_transaction=record_edges,
        )
        context.candidate_budget.record_route_admissions(discovery_route, page_result.new_papers_admitted)
        plan.records_returned += page_result.records_received
        plan.new_records += page_result.new_papers_admitted
        plan.left_out_by_reason.update(page_result.left_out_by_reason)
        if page_result.was_stopped_by_admission_limit:
            context.candidate_budget.record_cut(discovery_route, page_result.skipped_over_admission_limit)
            return pages_fetched, "the run's candidate safety limit was reached"
        checkpoint = load_source_checkpoint(context.connection, checkpoint_key) or checkpoint
        walk = walk_after_page
        if walk_finished:
            break
    return pages_fetched, None


def _finish_topic(
    context: CollectionContext, plan: TopicCitingWork, stopped_reason: str | None, pages_left: int
) -> str:
    """Record the topic's route run and describe it in one line."""
    topic = plan.sources.topic
    reasons: list[str] = []
    if stopped_reason:
        reasons.append(f"stopped: {stopped_reason}")
    elif plan.works_to_walk and pages_left <= 0:
        reasons.append(
            f"{count_noun(len(plan.works_to_walk), 'due work')} {choose_by_count(len(plan.works_to_walk), 'waits', 'wait')} for the next run (page budget used)"
        )
    private_seeds = plan.sources.describe_private_seeds()
    if private_seeds:
        reasons.append(private_seeds)
    if plan.sources_without_openalex_id:
        reasons.append(f"{count_noun(plan.sources_without_openalex_id, 'source')} without a known OpenAlex id yet")
    if plan.works_waiting_after_failure:
        reasons.append(
            f"{count_noun(plan.works_waiting_after_failure, 'work')} waiting to be asked again after a failed request"
        )
    reasons += plan.notes[:3]
    if plan.pages_fetched:
        outcome = RouteRunOutcome.BLOCKED if stopped_reason else RouteRunOutcome.RAN
    elif stopped_reason:
        outcome = RouteRunOutcome.BLOCKED
    else:
        outcome = RouteRunOutcome.IDLE
        if not plan.sources.eligible and not plan.sources.private_seed_count:
            reasons.insert(0, "no seed and no reading rated high enough to follow yet")
        elif not plan.works_walked:
            reasons.insert(0, "nothing due")
    record_route_run(
        context.connection,
        RouteRun(
            coverage_key=f"{ROUTE_FAMILY}@{topic.topic_id}",
            route_family=ROUTE_FAMILY,
            run_started_at=context.started_at_timestamp,
            outcome=outcome,
            topic_id=topic.topic_id,
            records_returned=plan.records_returned,
            new_records=plan.new_records,
            stop_reason="; ".join(reasons) or None,
            left_out_by_reason=plan.left_out_by_reason,
        ),
    )
    return (
        f"Citing works [{topic.topic_key}]: {count_noun(plan.works_walked, 'work')}, {count_noun(plan.pages_fetched, 'page')}, "
        f"{count_noun(plan.records_returned, 'record')}, {plan.new_records} new"
        + "".join(f", {left_out}" for left_out in (describe_left_out(plan.left_out_by_reason),) if left_out)
        + (f"; {'; '.join(reasons)}" if reasons else "")
    )
