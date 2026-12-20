"""Papers similar to a topic's seeds: Semantic Scholar recommendations, and OpenAlex related works.

Sources are the topic's usable seeds and its well-rated readings (pipeline/discovery/expansion_sources.py); a seed,
and a reading the user rated, take part only with collector.allow_lookup_by_seed_identifier = true.

Recommendations (route `s2-recommended:<topic id>`, checkpoint of the same name), once per
discovery.similar_to_seeds_interval_hours per topic: ONE request whose JSON body lists up to
discovery.recommendation_examples_per_topic positive examples (each source's arXiv id, else its DOI), and as many
negatives (at most 50), only with collector.allow_lookup_by_seed_identifier = true: papers whose verdict for the
topic is `not_relevant` and that a public route found (storage/expansion_sources.list_negative_example_paper_ids),
never one that is also a positive example, and only those with an arXiv id or DOI. A busy shared pool (429), an outage, or examples Semantic Scholar does not know
mean "nothing today": the run goes on, and the topic is asked again on the next run (or, for unknown examples, on
the next interval).
Sends to api.semanticscholar.org: the examples' public identifiers in a POST body; nothing else.

Related works (route `openalex-related:<paper id>`, checkpoint of the same name), once per interval per source, at
most discovery.related_works_seeds_per_run sources per run shared between topics by priority.
A source whose request was sent and failed waits a week (failed_request_waits.py) while the others go first.
Sends to api.openalex.org: the source's OpenAlex id (filter=related_to:W...).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field

from paperwatch.config.sections.discovery import DiscoverySettings
from paperwatch.core.discovery_routes import openalex_related_route, semantic_scholar_recommendation_route
from paperwatch.core.errors import (
    ProviderUnavailable,
    SourceAccessDenied,
    SourceInputError,
    SourceRequestBudgetExhausted,
)
from paperwatch.core.paper_records import CollectedPaperRecord
from paperwatch.core.plurals import choose_by_count, count_noun
from paperwatch.core.scholarly_identifiers import OPENALEX_SCHEME
from paperwatch.pipeline.admission_filter import describe_left_out
from paperwatch.pipeline.collection_context import CollectionContext
from paperwatch.pipeline.discovery.expansion_sources import (
    OpenAlexIdResolver,
    TopicSources,
    collect_topic_sources,
    is_due,
    pick_least_served_topic,
    record_switched_off,
)
from paperwatch.pipeline.discovery.failed_request_waits import is_waiting_after_failed_request, note_failed_request
from paperwatch.pipeline.page_ingestion import PageIngestionResult, ingest_records_with_checkpoints
from paperwatch.providers.discovery_pages import fetch_recommendations, fetch_related_works
from paperwatch.providers.provider_pauses import counts_against_the_record, describe_stop_by_provider_problem
from paperwatch.providers.provider_requests import MAXIMUM_RECOMMENDATION_EXAMPLES
from paperwatch.storage.database import write_transaction
from paperwatch.storage.discovery_route_runs import RouteRun, RouteRunOutcome, record_route_run
from paperwatch.storage.expansion_sources import list_negative_example_paper_ids, load_recommendation_identifiers
from paperwatch.storage.source_checkpoints import (
    SearchCoverageStatus,
    SourceCheckpoint,
    load_source_checkpoint,
    save_source_checkpoint,
)

RECOMMENDATIONS_ROUTE_FAMILY = "s2-recommended"
RELATED_WORKS_ROUTE_FAMILY = "openalex-related"
RECOMMENDATIONS_RETRY_PREFIX = "s2-recommended-retry:"  # a topic whose request failed waits
RELATED_WORKS_RETRY_PREFIX = "openalex-related-retry:"  # a source whose request failed waits (failed_request_waits.py)


def run_similar_to_seeds(
    context: CollectionContext, discovery_settings: DiscoverySettings, *, allow_seed_lookups: bool
) -> list[str]:
    """Recommendations, then related works. Returns lines for the operator."""
    topic_sources = collect_topic_sources(context, discovery_settings, allow_seed_lookups=allow_seed_lookups)
    if discovery_settings.recommendations_enabled:
        report_lines = _run_recommendations(
            context, discovery_settings, topic_sources, verdicts_may_label_examples=allow_seed_lookups
        )
    else:
        report_lines = [record_switched_off(context, RECOMMENDATIONS_ROUTE_FAMILY, "discovery.recommendations_enabled")]
    if discovery_settings.related_works_enabled:
        report_lines += _run_related_works(context, discovery_settings, topic_sources)
    else:
        report_lines.append(record_switched_off(context, RELATED_WORKS_ROUTE_FAMILY, "discovery.related_works_enabled"))
    return report_lines


# --------------------------------------------------------------------------------------------------------------------
# Semantic Scholar recommendations
# --------------------------------------------------------------------------------------------------------------------


def _run_recommendations(
    context: CollectionContext,
    discovery_settings: DiscoverySettings,
    all_topic_sources: list[TopicSources],
    *,
    verdicts_may_label_examples: bool,
) -> list[str]:
    report_lines: list[str] = []
    stopped_reason: str | None = None
    for topic_sources in sorted(all_topic_sources, key=lambda sources: -sources.topic.priority):
        topic = topic_sources.topic
        route = semantic_scholar_recommendation_route(topic.topic_id)
        checkpoint = load_source_checkpoint(context.connection, route) or SourceCheckpoint(
            search_key=route, source_name="semanticscholar", topic_id=topic.topic_id
        )
        if not is_due(checkpoint, context, discovery_settings.similar_to_seeds_interval_hours):
            continue
        if is_waiting_after_failed_request(context, RECOMMENDATIONS_RETRY_PREFIX + topic.topic_id):
            report_lines.append(
                f"Recommendations [{topic.topic_key}]: waiting to be asked again after a failed request"
            )
            continue
        positive_paper_ids = [source.paper_id for source in topic_sources.eligible]
        positives = _example_identifiers(
            context, positive_paper_ids, discovery_settings.recommendation_examples_per_topic
        )
        negatives = [  # never a paper that is also a positive example: the gateway refuses such a request
            identifier
            for identifier in _example_identifiers(
                context,
                [
                    paper_id
                    for paper_id in (
                        list_negative_example_paper_ids(context.connection, topic.topic_id)
                        if verdicts_may_label_examples
                        else []
                    )
                    if paper_id not in positive_paper_ids
                ],
                min(MAXIMUM_RECOMMENDATION_EXAMPLES, discovery_settings.recommendation_examples_per_topic),
            )
            if identifier not in positives
        ]
        notes = [note for note in (topic_sources.describe_private_seeds(),) if note]
        if stopped_reason is not None:
            _record(
                context, route, RECOMMENDATIONS_ROUTE_FAMILY, topic.topic_id, RouteRunOutcome.BLOCKED, [stopped_reason]
            )
            continue
        if not positives:
            reason = "no seed or well-rated reading with an arXiv id or DOI to send as an example"
            _record(
                context, route, RECOMMENDATIONS_ROUTE_FAMILY, topic.topic_id, RouteRunOutcome.IDLE, [reason, *notes]
            )
            report_lines.append(f"Recommendations [{topic.topic_key}]: idle; {'; '.join([reason, *notes])}")
            continue
        try:
            result = fetch_recommendations(
                context.gateway, positive_provider_ids=positives, negative_provider_ids=negatives, discovery_route=route
            )
        except SourceRequestBudgetExhausted as budget_problem:
            stopped_reason = f"[{budget_problem.failed_component}] {budget_problem}"
            _record(
                context, route, RECOMMENDATIONS_ROUTE_FAMILY, topic.topic_id, RouteRunOutcome.BLOCKED, [stopped_reason]
            )
            continue
        except (SourceAccessDenied, SourceInputError) as refusal:
            _record(
                context, route, RECOMMENDATIONS_ROUTE_FAMILY, topic.topic_id, RouteRunOutcome.BLOCKED, [str(refusal)]
            )
            report_lines.append(f"Recommendations [{topic.topic_key}]: refused ({refusal})")
            continue
        if result.page is None:
            unknown_examples = "does not know" in (result.unavailable_reason or "")
            if not unknown_examples:  # busy or down: nothing today, and nothing more this run
                stopped_reason = result.unavailable_reason
            if result.failure_counts_against_the_request:  # this topic's own request failed: it waits
                note_failed_request(
                    context,
                    RECOMMENDATIONS_RETRY_PREFIX + topic.topic_id,
                    source_name="semanticscholar",
                    reason=result.unavailable_reason or "unavailable",
                    topic_id=topic.topic_id,
                )
            if unknown_examples:  # asked again only on the next interval
                _save_completed(context, checkpoint, 0)
            _record(
                context,
                route,
                RECOMMENDATIONS_ROUTE_FAMILY,
                topic.topic_id,
                RouteRunOutcome.RAN if unknown_examples else RouteRunOutcome.BLOCKED,
                [result.unavailable_reason or "nothing today"],
            )
            report_lines.append(f"Recommendations [{topic.topic_key}]: nothing today ({result.unavailable_reason})")
            continue
        page_result = _ingest(context, route, result.page.records, checkpoint)
        _record(
            context,
            route,
            RECOMMENDATIONS_ROUTE_FAMILY,
            topic.topic_id,
            RouteRunOutcome.RAN,
            notes,
            records_returned=page_result.records_received,
            new_records=page_result.new_papers_admitted,
            left_out_by_reason=page_result.left_out_by_reason,
        )
        left_out = describe_left_out(page_result.left_out_by_reason)
        report_lines.append(
            f"Recommendations [{topic.topic_key}]: {count_noun(len(positives), 'example')} sent, "
            f"{count_noun(page_result.records_received, 'record')}, {page_result.new_papers_admitted} new"
            + (f", {left_out}" if left_out else "")
        )
    return report_lines


def _example_identifiers(context: CollectionContext, paper_ids: list[str], limit: int) -> list[str]:
    """One public identifier per paper (arXiv id, else DOI), for at most `limit` papers, in the given order."""
    identifiers: list[str] = []
    for paper_id in paper_ids:
        if len(identifiers) >= limit:
            break
        paper_identifiers = load_recommendation_identifiers(context.connection, paper_id)
        if paper_identifiers:
            identifiers.append(paper_identifiers[0])
    return identifiers


# --------------------------------------------------------------------------------------------------------------------
# OpenAlex related works
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class TopicRelatedWorks:
    sources: TopicSources
    due_papers: list[tuple[str, str]]  # (paper id, OpenAlex work id)
    sources_fetched: int = 0
    records_returned: int = 0
    new_records: int = 0
    left_out_by_reason: Counter[str] = field(default_factory=Counter)
    without_openalex_id: int = 0
    waiting_after_failure: int = 0


def _run_related_works(
    context: CollectionContext, discovery_settings: DiscoverySettings, all_topic_sources: list[TopicSources]
) -> list[str]:
    resolver = OpenAlexIdResolver(context, discovery_settings.openalex_id_lookups_per_run)
    plans: dict[str, TopicRelatedWorks] = {}
    for topic_sources in all_topic_sources:
        plan = TopicRelatedWorks(topic_sources, [])
        for source in topic_sources.eligible:
            checkpoint = load_source_checkpoint(context.connection, openalex_related_route(source.paper_id))
            if not is_due(checkpoint, context, discovery_settings.similar_to_seeds_interval_hours):
                continue
            if is_waiting_after_failed_request(context, RELATED_WORKS_RETRY_PREFIX + source.paper_id):
                plan.waiting_after_failure += 1
                continue
            work_id = resolver.openalex_work_id(source.paper_id)
            if work_id is None:
                plan.without_openalex_id += 1
            else:
                plan.due_papers.append((source.paper_id, work_id))
        plans[topic_sources.topic.topic_id] = plan
    sources_left = discovery_settings.related_works_seeds_per_run
    fetched_this_run: set[str] = set()
    stopped_reason = resolver.stopped_reason
    while sources_left > 0 and stopped_reason is None:
        topic_id = pick_least_served_topic(
            [topic_id for topic_id, plan in plans.items() if plan.due_papers],
            {topic_id: plan.sources_fetched for topic_id, plan in plans.items()},
            context.topics,
        )
        if topic_id is None:
            break
        plan = plans[topic_id]
        paper_id, work_id = plan.due_papers.pop(0)
        if paper_id in fetched_this_run:
            continue
        fetched_this_run.add(paper_id)
        route = openalex_related_route(paper_id)
        if context.candidate_budget.remaining_for_route(route) == 0:
            stopped_reason = "the run's candidate safety limit was reached"
            break
        try:
            parsed_page = fetch_related_works(
                context.gateway, openalex_provider_id=f"{OPENALEX_SCHEME}:{work_id}", discovery_route=route
            )
        except (SourceRequestBudgetExhausted, ProviderUnavailable) as provider_wide_problem:
            if isinstance(provider_wide_problem, ProviderUnavailable) and counts_against_the_record(
                provider_wide_problem
            ):
                note_failed_request(
                    context,
                    RELATED_WORKS_RETRY_PREFIX + paper_id,
                    source_name="openalex",
                    reason=str(provider_wide_problem),
                )
            stopped_reason = (
                describe_stop_by_provider_problem(provider_wide_problem)
                if isinstance(provider_wide_problem, ProviderUnavailable)
                else f"[{provider_wide_problem.failed_component}] {provider_wide_problem}"
            )
            break
        except (SourceAccessDenied, SourceInputError):
            continue  # this paper only (e.g. a refusal by the gateway); nothing was sent
        sources_left -= 1
        checkpoint = load_source_checkpoint(context.connection, route) or SourceCheckpoint(
            search_key=route, source_name="openalex", query_parameters={"paper_id": paper_id}
        )
        page_result = _ingest(context, route, parsed_page.records, checkpoint)
        plan.sources_fetched += 1
        plan.records_returned += page_result.records_received
        plan.new_records += page_result.new_papers_admitted
        plan.left_out_by_reason.update(page_result.left_out_by_reason)
    report_lines = []
    for plan in plans.values():
        topic = plan.sources.topic
        notes = [note for note in (plan.sources.describe_private_seeds(),) if note]
        if plan.without_openalex_id:
            notes.append(f"{count_noun(plan.without_openalex_id, 'source')} without a known OpenAlex id yet")
        if plan.waiting_after_failure:
            notes.append(
                f"{count_noun(plan.waiting_after_failure, 'source')} waiting to be asked again after a failed request"
            )
        if stopped_reason:
            notes.insert(0, f"stopped: {stopped_reason}")
        elif plan.due_papers:
            notes.append(
                f"{count_noun(len(plan.due_papers), 'due source')} {choose_by_count(len(plan.due_papers), 'waits', 'wait')} for the next run"
            )
        if plan.sources_fetched:
            outcome = RouteRunOutcome.BLOCKED if stopped_reason else RouteRunOutcome.RAN
        else:
            outcome = RouteRunOutcome.BLOCKED if stopped_reason else RouteRunOutcome.IDLE
            if not plan.sources.eligible and not stopped_reason:
                notes.insert(0, "no usable seed or well-rated reading yet")
        _record(
            context,
            f"{RELATED_WORKS_ROUTE_FAMILY}@{topic.topic_id}",
            RELATED_WORKS_ROUTE_FAMILY,
            topic.topic_id,
            outcome,
            notes,
            records_returned=plan.records_returned,
            new_records=plan.new_records,
            left_out_by_reason=plan.left_out_by_reason,
        )
        report_lines.append(
            f"Related works [{topic.topic_key}]: {count_noun(plan.sources_fetched, 'source')}, {count_noun(plan.records_returned, 'record')}, "
            f"{plan.new_records} new"
            + "".join(f", {left_out}" for left_out in (describe_left_out(plan.left_out_by_reason),) if left_out)
            + (f"; {'; '.join(notes)}" if notes else "")
        )
    return report_lines


# --------------------------------------------------------------------------------------------------------------------
# Shared
# --------------------------------------------------------------------------------------------------------------------


def _ingest(
    context: CollectionContext, route: str, records: list[CollectedPaperRecord], checkpoint: SourceCheckpoint
) -> PageIngestionResult:
    """Store one result list, in the provider's order, and mark its checkpoint complete in the same transaction
    (unless the run's candidate safety limit cut it, so the next run asks again)."""

    def completed(page_result: PageIngestionResult) -> list[SourceCheckpoint]:
        if page_result.was_stopped_by_admission_limit:
            return []
        return [_completed_checkpoint(context, checkpoint, page_result.new_papers_admitted)]

    admission_limit = context.candidate_budget.remaining_for_route(route)
    page_result = ingest_records_with_checkpoints(
        context.connection,
        records,
        admission_limit=admission_limit,
        active_seed_paper_ids=context.active_seed_paper_ids,
        admission_filter=context.admission_filter,
        max_attempts_per_job=context.max_attempts_per_job,
        checkpoints_after_page=completed,
    )
    context.candidate_budget.record_route_admissions(route, page_result.new_papers_admitted)
    if page_result.was_stopped_by_admission_limit:
        context.candidate_budget.record_cut(route, page_result.skipped_over_admission_limit)
    return page_result


def _completed_checkpoint(
    context: CollectionContext, checkpoint: SourceCheckpoint, newly_admitted: int
) -> SourceCheckpoint:
    return SourceCheckpoint(
        search_key=checkpoint.search_key,
        source_name=checkpoint.source_name,
        topic_id=checkpoint.topic_id,
        query_parameters=checkpoint.query_parameters,
        coverage_status=SearchCoverageStatus.EXHAUSTED,
        candidates_admitted=checkpoint.candidates_admitted + newly_admitted,
        last_completed_interval_end=context.started_at_timestamp,
    )


def _save_completed(context: CollectionContext, checkpoint: SourceCheckpoint, newly_admitted: int) -> None:
    with write_transaction(context.connection):
        save_source_checkpoint(context.connection, _completed_checkpoint(context, checkpoint, newly_admitted))


def _record(
    context: CollectionContext,
    coverage_key: str,
    route_family: str,
    topic_id: str,
    outcome: RouteRunOutcome,
    reasons: list[str],
    *,
    records_returned: int = 0,
    new_records: int = 0,
    left_out_by_reason: Mapping[str, int] | None = None,
) -> None:
    record_route_run(
        context.connection,
        RouteRun(
            coverage_key=coverage_key,
            route_family=route_family,
            run_started_at=context.started_at_timestamp,
            outcome=outcome,
            topic_id=topic_id,
            records_returned=records_returned,
            new_records=new_records,
            left_out_by_reason=left_out_by_reason or {},
            stop_reason="; ".join(reasons) or None,
        ),
    )
