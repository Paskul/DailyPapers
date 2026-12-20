"""Core references: the works a topic's best-ranked candidates cite most become candidates in the same run.

For every active topic (docs/RANKING.md, "Core references"):
  1. Parents (core_reference_selection.choose_parents): the first discovery.core_references_parents_per_topic
     candidates of the topic's pool by fused score that have an OpenAlex alias and may be asked for, and, with
     collector.allow_lookup_by_seed_identifier, its seeds. Stored in `core_reference_parents`. The ranking comes from
     the caller (`rank_pools`): the app ranks with the screening stage, which a discovery stage may not import.
  2. Reference lists: the parents whose list is not stored yet are asked for in batches of 100 with the gateway's
     `reference_lists` operation (`select=id,referenced_works`, every id a catalogued alias). Each list is stored as
     citation edges (provenance openalex:referenced_works) and recorded in `reference_list_fetches`, so it is never
     asked for twice and the reference stage reuses it when the paper is read. A parent the answer leaves out (an
     empty answer, or its work under another id after a merge, which `select=id,referenced_works` cannot show) is
     asked for again on later runs, at most one request's worth of such parents per run, and stored as having no
     provider record after MAXIMUM_ANSWERS_WITHOUT_RECORD answers without it.
  3. Works: cited by at least discovery.core_references_minimum_citing_parents candidate parents (or
     core_references_minimum_citing_seeds seed parents), not in the catalog, never looked up before; most citing
     parents first, at most core_references_per_topic_per_run per topic and run and core_references_per_topic_total
     in all. Looked up with `get_works` (each id is a stored citation edge) and catalogued through the normal
     ingestion under the route core-reference:<topic id>, within the run's candidate safety limit. Every id asked for
     is recorded in `core_reference_lookups`, so a work retention removes later is not asked for again.
A used-up budget, a paused or unavailable provider stops the stage for the run; what was stored stays. The parents of a
batch whose request was sent and failed wait a week (failed_request_waits.py) while other parents are asked. Makes no model
call. Sends to api.openalex.org only OpenAlex ids: of the parents, then of the works they cite.
"""

from __future__ import annotations

import sqlite3
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from paperwatch.config.sections.discovery import DiscoverySettings
from paperwatch.core.discovery_routes import core_reference_route
from paperwatch.core.errors import (
    ProviderUnavailable,
    SourceAccessDenied,
    SourceInputError,
    SourceRequestBudgetExhausted,
)
from paperwatch.core.plurals import count_noun
from paperwatch.core.scholarly_identifiers import OPENALEX_SCHEME, NormalizedIdentifier
from paperwatch.pipeline.admission_filter import describe_left_out
from paperwatch.pipeline.collection_context import CollectionContext
from paperwatch.pipeline.discovery.core_reference_selection import (
    MAXIMUM_ANSWERS_WITHOUT_RECORD,
    ChosenParent,
    choose_parents,
    choose_parents_to_ask_for,
    count_qualifying,
    select_works_to_look_up,
)
from paperwatch.pipeline.discovery.expansion_sources import record_switched_off
from paperwatch.pipeline.discovery.failed_request_waits import is_waiting_after_failed_request, note_failed_request
from paperwatch.pipeline.page_ingestion import ingest_records_with_checkpoints
from paperwatch.providers.openalex_works import parse_reference_lists_page, parse_works_page
from paperwatch.providers.provider_pauses import counts_against_the_record, describe_stop_by_provider_problem
from paperwatch.providers.provider_requests import MAXIMUM_OPENALEX_IDS_PER_REQUEST
from paperwatch.storage.catalog import is_paper_withdrawn
from paperwatch.storage.core_references import (
    FETCH_STATUS_FETCHED,
    PARENT_KIND_CANDIDATE,
    REFERENCE_LIST_PROVENANCE,
    count_looked_up_works_of_topic,
    is_named_by_the_user_for_any_topic,
    load_cited_work_counts,
    load_looked_up_work_ids,
    load_paper_ids_to_ask_again,
    load_paper_ids_with_stored_reference_list,
    record_core_reference_lookups,
    record_reference_list_fetch,
    record_reference_list_not_returned,
    replace_core_reference_parents,
)
from paperwatch.storage.database import write_transaction
from paperwatch.storage.discovery_route_runs import RouteRun, RouteRunOutcome, record_route_run
from paperwatch.storage.expansion_sources import load_openalex_work_id
from paperwatch.storage.research_graph import record_citation_edge, resolve_citation_edges
from paperwatch.topics.research_profile import build_research_profiles

ROUTE_FAMILY = "core-references"
SWITCH_SETTING = "discovery.core_references_enabled"
CITED_WORKS_RETRY_PREFIX = "openalex-cited-work-retry:"  # a cited work whose batch failed waits
REFERENCE_LIST_RETRY_PREFIX = "openalex-reference-list-retry:"  # a parent whose batch failed waits

# {topic id: the topic's pool paper ids, best fused score first}; None when no ranking could be made (no embedder).
TopicPoolOrder = Mapping[str, Sequence[str]]


class _StageStopped(Exception):
    """A provider-wide problem or the run's candidate limit: nothing more is asked for in this run."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass
class TopicCoreReferences:
    """One topic's part in this run."""

    topic_id: str
    topic_key: str
    parents: list[ChosenParent] = field(default_factory=list)
    candidate_parents: int = 0
    seed_parents: int = 0
    lists_fetched: int = 0
    lists_without_record: int = 0
    lists_to_ask_again: int = 0
    qualifying_works: int = 0
    works_looked_up: int = 0
    records_returned: int = 0
    new_records: int = 0
    left_out_by_reason: Counter[str] = field(default_factory=Counter)
    notes: list[str] = field(default_factory=list)


def run_core_references(
    context: CollectionContext,
    discovery_settings: DiscoverySettings,
    *,
    allow_seed_lookups: bool,
    rank_pools: Callable[[], TopicPoolOrder | None],
) -> list[str]:
    """Run the route for every active topic (module docstring). Returns lines for the operator."""
    if not context.topics:
        return []
    if not discovery_settings.core_references_enabled:
        return [record_switched_off(context, ROUTE_FAMILY, SWITCH_SETTING)]
    pool_order = rank_pools()
    if pool_order is None:
        return _finish_all_blocked(context, "the topics could not be ranked (see the screening line)")
    with write_transaction(context.connection):
        resolve_citation_edges(context.connection)
    plans = _choose_parents_of_every_topic(context, discovery_settings, pool_order, allow_seed_lookups)
    stopped_reason: str | None = None
    try:
        _fetch_missing_reference_lists(context, plans)
        for plan in plans:
            _look_up_qualifying_works(context, discovery_settings, plan)
    except _StageStopped as stop:
        stopped_reason = stop.reason
    return [_finish_topic(context, plan, stopped_reason) for plan in plans]


# --------------------------------------------------------------------------------------------------------------------
# 1. Parents
# --------------------------------------------------------------------------------------------------------------------


def _choose_parents_of_every_topic(
    context: CollectionContext,
    discovery_settings: DiscoverySettings,
    pool_order: TopicPoolOrder,
    allow_seed_lookups: bool,
) -> list[TopicCoreReferences]:
    connection = context.connection
    profiles = {profile.topic_id: profile for profile in build_research_profiles(connection, context.topics)}

    seed_paper_ids_of_active_topics = {seed.paper_id for profile in profiles.values() for seed in profile.active_seeds}

    def may_be_asked_for(paper_id: str) -> bool:
        """A seed parent: its own topic's seed (chosen only with seed lookups on). A candidate parent: never a paper
        the user named for any topic, active or not."""
        work_id = load_openalex_work_id(connection, paper_id)
        return (
            work_id is not None
            and not is_paper_withdrawn(connection, paper_id)
            and (
                paper_id in seed_paper_ids_of_active_topics
                or not is_named_by_the_user_for_any_topic(connection, paper_id)
            )
            and not context.gateway.withholds_users_own_identifier(f"{OPENALEX_SCHEME}:{work_id}")
        )

    plans = []
    for topic in context.topics:
        profile = profiles.get(topic.topic_id)
        plan = TopicCoreReferences(topic.topic_id, topic.topic_key)
        plan.parents = choose_parents(
            pool_order.get(topic.topic_id, ()),
            (seed.paper_id for seed in profile.active_seeds) if profile else (),
            parents_per_topic=discovery_settings.core_references_parents_per_topic,
            openalex_work_id_of=lambda paper_id: load_openalex_work_id(connection, paper_id),
            may_be_asked_for=may_be_asked_for,
            include_seeds=allow_seed_lookups,
        )
        plan.candidate_parents = sum(choice.parent.parent_kind == PARENT_KIND_CANDIDATE for choice in plan.parents)
        plan.seed_parents = len(plan.parents) - plan.candidate_parents
        if profile and profile.active_seeds and not allow_seed_lookups:
            plan.notes.append(
                f"{count_noun(len(profile.active_seeds), 'seed')} of yours not used as parents; set "
                "collector.allow_lookup_by_seed_identifier = true to use them"
            )
        with write_transaction(connection):
            replace_core_reference_parents(
                connection, topic.topic_id, (choice.parent for choice in plan.parents), context.started_at_timestamp
            )
        plans.append(plan)
    return plans


# --------------------------------------------------------------------------------------------------------------------
# 2. Reference lists
# --------------------------------------------------------------------------------------------------------------------


def _fetch_missing_reference_lists(context: CollectionContext, plans: list[TopicCoreReferences]) -> None:
    """Ask for the lists of every parent (of any topic) whose list is not stored, 100 per request."""
    work_id_by_paper: dict[str, str] = {}
    plans_by_paper: dict[str, list[TopicCoreReferences]] = {}
    for plan in plans:
        for choice in plan.parents:
            work_id_by_paper.setdefault(choice.parent.paper_id, choice.openalex_work_id)
            plans_by_paper.setdefault(choice.parent.paper_id, []).append(plan)
    settled = load_paper_ids_with_stored_reference_list(context.connection, work_id_by_paper)
    left_out_before = load_paper_ids_to_ask_again(context.connection, work_id_by_paper)
    waiting = {
        paper_id
        for paper_id in work_id_by_paper
        if paper_id not in settled and is_waiting_after_failed_request(context, REFERENCE_LIST_RETRY_PREFIX + paper_id)
    }  # in a batch whose request failed: the other parents are asked first
    missing = choose_parents_to_ask_for(
        [
            paper_id
            for paper_id in work_id_by_paper
            if paper_id not in settled and paper_id not in left_out_before and paper_id not in waiting
        ],
        [paper_id for paper_id in work_id_by_paper if paper_id in left_out_before and paper_id not in waiting],
        ids_per_request=MAXIMUM_OPENALEX_IDS_PER_REQUEST,
    )
    for batch_start in range(0, len(missing), MAXIMUM_OPENALEX_IDS_PER_REQUEST):
        batch = missing[batch_start : batch_start + MAXIMUM_OPENALEX_IDS_PER_REQUEST]
        try:
            response = context.gateway.reference_lists(
                [f"{OPENALEX_SCHEME}:{work_id_by_paper[paper_id]}" for paper_id in batch]
            )
            reference_lists = parse_reference_lists_page(response.body_bytes)
        except (ProviderUnavailable, SourceRequestBudgetExhausted) as provider_wide_problem:
            if isinstance(provider_wide_problem, ProviderUnavailable) and counts_against_the_record(
                provider_wide_problem
            ):
                # The error cannot say which parent caused it, so every parent of the batch waits.
                for paper_id in batch:
                    note_failed_request(
                        context,
                        REFERENCE_LIST_RETRY_PREFIX + paper_id,
                        source_name="openalex",
                        reason=str(provider_wide_problem),
                    )
            raise _StageStopped(_describe_provider_wide_problem(provider_wide_problem)) from None
        except (SourceAccessDenied, SourceInputError) as batch_problem:
            for plan in {id(plan): plan for paper_id in batch for plan in plans_by_paper[paper_id]}.values():
                plan.notes.append(f"a batch of reference lists was skipped: {batch_problem}")
            continue
        given_up = _store_reference_lists(context, batch, work_id_by_paper, reference_lists)
        for paper_id in batch:
            for plan in plans_by_paper[paper_id]:
                if work_id_by_paper[paper_id] in reference_lists:
                    plan.lists_fetched += 1
                elif paper_id in given_up:
                    plan.lists_without_record += 1
                else:
                    plan.lists_to_ask_again += 1


def _store_reference_lists(
    context: CollectionContext,
    batch: list[str],
    work_id_by_paper: dict[str, str],
    reference_lists: dict[str, tuple[str, ...]],
) -> set[str]:
    """Store the lists the answer holds; count an answer without the work for the others. A work in the answer that
    was not asked for is ignored: nothing in it says which parent it stands for. Returns the parents given up now."""
    connection = context.connection
    given_up: set[str] = set()
    with write_transaction(connection):
        for paper_id in batch:
            work_id = work_id_by_paper[paper_id]
            referenced = reference_lists.get(work_id)
            if referenced is None:
                if record_reference_list_not_returned(
                    connection,
                    paper_id=paper_id,
                    openalex_work_id=work_id,
                    maximum_answers_without_record=MAXIMUM_ANSWERS_WITHOUT_RECORD,
                    fetched_at=context.started_at_timestamp,
                ):
                    given_up.add(paper_id)
                continue
            for cited_work_id in referenced:
                record_citation_edge(
                    connection,
                    citing_paper_id=paper_id,
                    cited_identifier=NormalizedIdentifier(OPENALEX_SCHEME, cited_work_id),
                    provenance=REFERENCE_LIST_PROVENANCE,
                )
            record_reference_list_fetch(
                connection,
                paper_id=paper_id,
                openalex_work_id=work_id,
                fetch_status=FETCH_STATUS_FETCHED,
                referenced_work_count=len(referenced),
                fetched_at=context.started_at_timestamp,
            )
    return given_up


# --------------------------------------------------------------------------------------------------------------------
# 3. Works
# --------------------------------------------------------------------------------------------------------------------


def _look_up_qualifying_works(
    context: CollectionContext, discovery_settings: DiscoverySettings, plan: TopicCoreReferences
) -> None:
    connection = context.connection
    counts = load_cited_work_counts(connection, plan.topic_id)
    minimum_parents = discovery_settings.core_references_minimum_citing_parents
    minimum_seeds = discovery_settings.core_references_minimum_citing_seeds
    plan.qualifying_works = count_qualifying(
        counts, minimum_citing_parents=minimum_parents, minimum_citing_seeds=minimum_seeds
    )
    total_left = discovery_settings.core_references_per_topic_total - count_looked_up_works_of_topic(
        connection, plan.topic_id
    )
    selected = select_works_to_look_up(
        [
            count
            for count in counts
            if not is_waiting_after_failed_request(context, CITED_WORKS_RETRY_PREFIX + count.openalex_work_id)
        ],
        minimum_citing_parents=minimum_parents,
        minimum_citing_seeds=minimum_seeds,
        looked_up_before=load_looked_up_work_ids(connection, (count.openalex_work_id for count in counts)),
        may_be_asked_for=lambda work_id: (
            not context.gateway.withholds_users_own_identifier(f"{OPENALEX_SCHEME}:{work_id}")
        ),
        per_run_cap=discovery_settings.core_references_per_topic_per_run,
        total_left=total_left,
    )
    if total_left <= 0 and plan.qualifying_works:
        plan.notes.append(
            f"the total of {discovery_settings.core_references_per_topic_total} works per topic is reached "
            "(discovery.core_references_per_topic_total)"
        )
    route = core_reference_route(plan.topic_id)
    position = 0
    while position < len(selected):
        admission_limit = context.candidate_budget.remaining_for_route(route)
        if admission_limit == 0:
            context.candidate_budget.record_cut(route, len(selected) - position)
            raise _StageStopped("the run's candidate safety limit was reached")
        # Never more ids than the run may still admit: every id sent is recorded as looked up.
        batch = selected[position : position + min(MAXIMUM_OPENALEX_IDS_PER_REQUEST, admission_limit)]
        position += len(batch)
        try:
            response = context.gateway.get_works([f"{OPENALEX_SCHEME}:{count.openalex_work_id}" for count in batch])
            page = parse_works_page(response.body_bytes, route)
        except (ProviderUnavailable, SourceRequestBudgetExhausted) as provider_wide_problem:
            if isinstance(provider_wide_problem, ProviderUnavailable) and counts_against_the_record(
                provider_wide_problem
            ):
                for count in batch:  # the error does not say which work caused it
                    note_failed_request(
                        context,
                        CITED_WORKS_RETRY_PREFIX + count.openalex_work_id,
                        source_name="openalex",
                        reason=str(provider_wide_problem),
                        topic_id=plan.topic_id,
                    )
            raise _StageStopped(_describe_provider_wide_problem(provider_wide_problem)) from None
        except (SourceAccessDenied, SourceInputError) as batch_problem:
            plan.notes.append(f"a batch of cited works was skipped: {batch_problem}")
            continue
        citing_by_work = {count.openalex_work_id: count.citing_parents for count in batch}

        def record_lookups(transaction_connection: sqlite3.Connection, _page_result: object) -> None:
            record_core_reference_lookups(
                transaction_connection,
                plan.topic_id,
                citing_by_work,  # noqa: B023  # called synchronously in this iteration
                context.started_at_timestamp,
            )

        page_result = ingest_records_with_checkpoints(
            connection,
            page.records,
            admission_limit=admission_limit,
            active_seed_paper_ids=context.active_seed_paper_ids,
            admission_filter=context.admission_filter,
            max_attempts_per_job=context.max_attempts_per_job,
            after_records_in_transaction=record_lookups,
        )
        context.candidate_budget.record_route_admissions(route, page_result.new_papers_admitted)
        plan.works_looked_up += len(batch)
        plan.records_returned += page_result.records_received
        plan.new_records += page_result.new_papers_admitted
        plan.left_out_by_reason.update(page_result.left_out_by_reason)
    with write_transaction(connection):
        resolve_citation_edges(connection)


# --------------------------------------------------------------------------------------------------------------------
# The route run of each topic
# --------------------------------------------------------------------------------------------------------------------


def _finish_topic(context: CollectionContext, plan: TopicCoreReferences, stopped_reason: str | None) -> str:
    reasons: list[str] = []
    if stopped_reason:
        reasons.append(f"stopped: {stopped_reason}")
    if not plan.parents:
        reasons.insert(0, "no candidate with an OpenAlex id to start from yet")
    reasons += plan.notes[:3]
    sent_something = plan.lists_fetched or plan.works_looked_up
    if stopped_reason:
        outcome = RouteRunOutcome.BLOCKED
    elif sent_something:
        outcome = RouteRunOutcome.RAN
    else:
        outcome = RouteRunOutcome.IDLE
        if plan.parents and not reasons:
            reasons.append("nothing new to look up")
    record_route_run(
        context.connection,
        RouteRun(
            coverage_key=f"{ROUTE_FAMILY}@{plan.topic_id}",
            route_family=ROUTE_FAMILY,
            run_started_at=context.started_at_timestamp,
            outcome=outcome,
            topic_id=plan.topic_id,
            records_returned=plan.records_returned,
            new_records=plan.new_records,
            stop_reason="; ".join(reasons) or None,
            left_out_by_reason=plan.left_out_by_reason,
        ),
    )
    left_out = describe_left_out(plan.left_out_by_reason)
    return (
        f"Core references [{plan.topic_key}]: {count_noun(plan.candidate_parents, 'parent')}"
        + (f" and {count_noun(plan.seed_parents, 'seed')}" if plan.seed_parents else "")
        + f", {count_noun(plan.lists_fetched, 'reference list')} fetched"
        + (f" ({plan.lists_without_record} without a provider record)" if plan.lists_without_record else "")
        + (
            f" ({plan.lists_to_ask_again} not in the answer, asked for again next run)"
            if plan.lists_to_ask_again
            else ""
        )
        + f", {count_noun(plan.qualifying_works, 'work')} cited often enough, {plan.works_looked_up} looked up, "
        f"{plan.new_records} new"
        + (f", {left_out}" if left_out else "")
        + (f"; {'; '.join(reasons)}" if reasons else "")
    )


def _finish_all_blocked(context: CollectionContext, reason: str) -> list[str]:
    lines = []
    for topic in context.topics:
        record_route_run(
            context.connection,
            RouteRun(
                coverage_key=f"{ROUTE_FAMILY}@{topic.topic_id}",
                route_family=ROUTE_FAMILY,
                run_started_at=context.started_at_timestamp,
                outcome=RouteRunOutcome.BLOCKED,
                topic_id=topic.topic_id,
                stop_reason=reason,
            ),
        )
        lines.append(f"Core references [{topic.topic_key}]: skipped: {reason}")
    return lines


def _describe_provider_wide_problem(problem: ProviderUnavailable | SourceRequestBudgetExhausted) -> str:
    if isinstance(problem, ProviderUnavailable):
        return describe_stop_by_provider_problem(problem)  # says when the route resumes
    return f"[{problem.failed_component}] {problem}"
