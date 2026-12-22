"""`paperwatch status`: a read-only summary of the research profile (topics and seeds), catalog, queue (count and age
per priority class), screening and today's promotions, model health, provider access, and the last report."""

from __future__ import annotations

import argparse
import functools
import sqlite3
from collections import Counter
from collections.abc import Callable
from datetime import timedelta

from paperwatch.app.context import AppContext
from paperwatch.app.operator_alerts import is_embedding_model_missing
from paperwatch.app.unfinished_reports import describe_unfinished_report
from paperwatch.config import TOPICS_FILE_NAME
from paperwatch.core.clock import day_start_timestamp_at, format_utc_timestamp, utc_now
from paperwatch.core.plurals import count_noun
from paperwatch.core.topic_records import ActiveTopic, TopicStatus
from paperwatch.interfaces.cli.commands.command_arguments import STATUS_SECTION_NAMES
from paperwatch.interfaces.cli.commands.model_overview import (
    any_hosted_model,
    describe_hosted_spend,
    describe_model,
    read_current_hosted_spend,
    roles_run_by_model,
)
from paperwatch.interfaces.cli.commands.provider_pause_lines import print_provider_pauses
from paperwatch.interfaces.cli.commands.security_status import print_security_and_spend_safety
from paperwatch.interfaces.cli.commands.status_batches import print_batch_work
from paperwatch.interfaces.cli.commands.status_discovery_coverage import print_discovery_coverage
from paperwatch.interfaces.cli.commands.status_summary import print_status_summary
from paperwatch.interfaces.cli.commands.status_title_only_notes import print_title_only_notes_today
from paperwatch.interfaces.cli.commands.triage_status import print_triage_status
from paperwatch.models.text_embedders import EMBEDDING_BACKEND_HASHING
from paperwatch.pipeline.candidate_budget import CandidateAdmissionBudget
from paperwatch.pipeline.comparisons.comparison_queue import count_comparison_jobs_created_today
from paperwatch.pipeline.discovery.current_releases import (
    ARXIV_FEED_CHECKPOINT_PREFIX,
    ARXIV_RECOVERY_CHECKPOINT_PREFIX,
    OPENALEX_LATE_CHECKPOINT_PREFIX,
    OPENALEX_RECENT_CHECKPOINT_PREFIX,
)
from paperwatch.pipeline.discovery.historical_search import (
    historical_query_groups,
    history_plan_key,
    plan_windows,
    recency_schedule_settings,
)
from paperwatch.pipeline.discovery.reference_selection import count_reference_admissions_today
from paperwatch.pipeline.discovery.research_branches import count_branches_requested_today
from paperwatch.pipeline.fulltext.sandboxed_extractor import describe_extractor_readiness
from paperwatch.pipeline.fulltext.source_cache_limit import measure_source_cache
from paperwatch.pipeline.fulltext.source_text import print_full_text_availability
from paperwatch.pipeline.screening.review_promotion import count_screening_promotions_today
from paperwatch.providers.public_query_catalog import build_public_query_catalog
from paperwatch.storage.dispatch_order import PRIORITY_CLASS_LABELS
from paperwatch.storage.example_papers import resolve_example_papers
from paperwatch.storage.jobs import summarize_queued_jobs_by_class
from paperwatch.storage.outbound_ledger import (
    summarize_outbound_requests_today,
    summarize_provider_cost_spending_today,
)
from paperwatch.storage.process_liveness import is_process_token_alive
from paperwatch.storage.promotion_exclusions import count_stored_exclusions_by_kind
from paperwatch.storage.reading_stage_results import count_saved_stages_of_unfinished_readings
from paperwatch.storage.reports import load_unfinished_reports
from paperwatch.storage.seed_store import count_active_seeds_by_source, seed_sources_of_all_topics
from paperwatch.storage.service_health import read_service_health_state
from paperwatch.storage.source_checkpoints import (
    SourceCheckpoint,
    load_source_checkpoint,
    load_source_checkpoints_with_prefix,
)
from paperwatch.storage.status_queries import (
    count_candidates_admitted_by_search_window,
    count_citation_edges,
    count_comparisons,
    count_paper_aliases,
    count_paper_editions,
    count_papers_by_status,
    count_papers_with_topic_scores,
    count_promotions_by_reason_and_topic_since,
    count_reference_fetches_by_status,
    count_reference_selections_by_admission_status,
    count_research_branches_by_status,
    count_reviews_by_coverage,
    count_running_jobs_with_expired_lease,
    count_search_windows_by_coverage_status,
    count_source_text_downloads_since,
    count_source_texts_by_status,
    count_unresolved_bibliography_identifiers,
    count_waiting_papers_without_topic_score,
    count_withdrawn_papers,
    load_last_fetch_per_provider,
    load_last_report_summary,
    load_last_successful_model_call,
    load_most_recently_failed_jobs,
    load_unresolved_possible_matches,
    summarize_jobs_by_kind_and_status,
    summarize_reading_priorities,
)
from paperwatch.storage.topic_store import TopicResultCounts, count_topic_results, load_topic_keys_by_id, load_topics
from paperwatch.storage.unwritable_notes import count_rows_with_unwritable_notes
from paperwatch.topics.research_profile import (
    TopicResearchProfile,
    build_research_profiles,
    explain_empty_research_profile,
    load_active_seed_library_paper_ids,
)
from paperwatch.topics.seeds.example_lookup import describe_example_papers


def run_status_command(app: AppContext, arguments: argparse.Namespace) -> int:
    """Print the compact summary, or every line (`--all`), or the named sections."""
    print(f"paperwatch home: {app.config.home_dir}")
    print(f"Report time zone: {app.config.report.timezone} (report days, collection times and spend periods)")
    requested_sections: list[str] = list(getattr(arguments, "sections", None) or [])
    if getattr(arguments, "show_everything", False) or "all" in requested_sections:
        requested_sections = list(STATUS_SECTION_NAMES)
    if not requested_sections:
        print_status_summary(app)
        return 0
    topics = app.load_active_topics()
    topic_keys = load_topic_keys_by_id(app.connection)
    for section_name in STATUS_SECTION_NAMES:
        if section_name in requested_sections:
            _SECTION_PRINTERS[section_name](app, topics, topic_keys)
    return 0


def _print_topics_section(app: AppContext, topics: tuple[ActiveTopic, ...], topic_keys: dict[str, str]) -> None:
    _print_topics(app, topics)


def _print_papers_section(app: AppContext, topics: tuple[ActiveTopic, ...], topic_keys: dict[str, str]) -> None:
    connection = app.connection
    paper_counts = count_papers_by_status(connection)
    total_papers = sum(paper_count for _status, paper_count in paper_counts)
    print(
        f"Papers: {total_papers} total"
        + (
            " (" + ", ".join(f"{status} {paper_count}" for status, paper_count in paper_counts) + ")"
            if paper_counts
            else ""
        )
    )

    edition_count = count_paper_editions(connection)
    alias_count = count_paper_aliases(connection)
    print(
        f"Identity: {count_noun(edition_count, 'edition')}, {count_noun(alias_count, 'identifier alias', 'identifier aliases')}"
    )
    active_seed_paper_count = len(load_active_seed_library_paper_ids(connection, topics))
    if active_seed_paper_count:
        print(
            f"  of the papers, {active_seed_paper_count} {'is' if active_seed_paper_count == 1 else 'are'} in your "
            "active seed library (comparison anchors; never queued for review or recommended)"
        )
    unresolved_matches = load_unresolved_possible_matches(connection)
    if unresolved_matches:
        print(f"Possible duplicate papers (not merged): {len(unresolved_matches)} unresolved")
        for possible_match in unresolved_matches[:5]:
            print(
                f"  {possible_match.first_paper_id} ~ {possible_match.second_paper_id} ({possible_match.match_reason})"
            )
    kept_out_by_kind = count_stored_exclusions_by_kind(connection)
    if kept_out_by_kind:
        print(
            "Not ranked at the last promotion: "
            + ", ".join(f"{count} {kind.replace('_', ' ')}" for kind, count in kept_out_by_kind.items())
            + " (`paperwatch explain PAPER` says why)"
        )
    print_title_only_notes_today(connection, app.config.report_timezone)


def _print_jobs_section(app: AppContext, topics: tuple[ActiveTopic, ...], topic_keys: dict[str, str]) -> None:
    connection = app.connection
    job_groups = summarize_jobs_by_kind_and_status(connection)
    if not job_groups:
        print("Jobs: none")
    for job_group in job_groups:
        oldest_label = f", oldest due {job_group.oldest_due_at}" if job_group.status == "queued" else ""
        print(f"Jobs: {job_group.kind} {job_group.status} {job_group.job_count}{oldest_label}")
    now_timestamp = format_utc_timestamp(utc_now())
    expired_lease_count = count_running_jobs_with_expired_lease(connection, now_timestamp)
    if expired_lease_count:
        print(
            f"  {count_noun(expired_lease_count, 'running job')} {'has' if expired_lease_count == 1 else 'have'} an "
            "expired lease (worker stopped); the next worker reclaims them"
        )
    for failed_job in load_most_recently_failed_jobs(connection, limit=5):
        print(
            f"  failed {failed_job.job_id} (paper {failed_job.paper_id}): "
            f"[{failed_job.last_error_component}] {failed_job.last_error}"
        )


def _print_queue_section(app: AppContext, topics: tuple[ActiveTopic, ...], topic_keys: dict[str, str]) -> None:
    _print_queue_by_priority_class(app)
    print_batch_work(app.connection)
    print_security_and_spend_safety(app)


def _print_screening_section(app: AppContext, topics: tuple[ActiveTopic, ...], topic_keys: dict[str, str]) -> None:
    _print_screening_summary(app, topic_keys)
    print_triage_status(app.connection)


def _print_reading_section(app: AppContext, topics: tuple[ActiveTopic, ...], topic_keys: dict[str, str]) -> None:
    review_counts = count_reviews_by_coverage(app.connection)
    print("Reviews: " + (", ".join(f"{coverage} {review_count}" for coverage, review_count in review_counts) or "none"))
    unwritable_notes = count_rows_with_unwritable_notes(app.connection)
    if unwritable_notes.total:
        print(
            f"! Notes never written: {count_noun(unwritable_notes.reviews, 'review')} and "
            f"{count_noun(unwritable_notes.comparisons, 'comparison')} have an id that is not an internal id, so "
            "the database was changed outside paperwatch; the log names each row"
        )
    _print_reading_progress(app)
    _print_references_and_comparisons(app)


def _print_models_section(app: AppContext, topics: tuple[ActiveTopic, ...], topic_keys: dict[str, str]) -> None:
    _print_models(app)
    last_successful_call = load_last_successful_model_call(app.connection)
    if last_successful_call:
        print(
            f"Last successful model call: {last_successful_call.started_at} role "
            f"{last_successful_call.role_name} ({last_successful_call.prompt_version}) on "
            f"{last_successful_call.model_identity}, build {last_successful_call.backend_build}"
        )
    else:
        print("Last successful model call: never")


def _print_collection_section(app: AppContext, topics: tuple[ActiveTopic, ...], topic_keys: dict[str, str]) -> None:
    _print_collection_coverage(app, topics, topic_keys)
    print_discovery_coverage(app.connection, topics)
    print_provider_pauses(app.connection)


def _print_providers_section(app: AppContext, topics: tuple[ActiveTopic, ...], topic_keys: dict[str, str]) -> None:
    _print_provider_access_summary(app)


def _print_report_section(app: AppContext, topics: tuple[ActiveTopic, ...], topic_keys: dict[str, str]) -> None:
    last_report = load_last_report_summary(app.connection)
    print(
        f"Last report: {last_report.report_date} {last_report.status}, "
        f"{count_noun(last_report.paper_count, 'paper')}, "
        f"synthesis {last_report.synthesis_status or 'not made yet'} -> {last_report.output_path}"
        if last_report
        else "Last report: none yet"
    )
    is_writer_alive = functools.partial(is_process_token_alive, app.config.process_run_dir)
    for unfinished_report in load_unfinished_reports(app.connection, is_writer_alive):
        print(f"Unfinished: {'; '.join(describe_unfinished_report(unfinished_report))}")


_SECTION_PRINTERS: dict[str, Callable[[AppContext, tuple[ActiveTopic, ...], dict[str, str]], None]] = {
    "topics": _print_topics_section,
    "papers": _print_papers_section,
    "jobs": _print_jobs_section,
    "queue": _print_queue_section,
    "screening": _print_screening_section,
    "reading": _print_reading_section,
    "models": _print_models_section,
    "collection": _print_collection_section,
    "providers": _print_providers_section,
    "report": _print_report_section,
}


def _print_models(app: AppContext) -> None:
    """Every configured model, whether it is paused, and the hosted spend against the [spend] limits."""
    now = utc_now()
    for model in app.model_registry.models:
        health = read_service_health_state(app.connection, model.service_name)
        paused_until = health.pause_end_at(now)
        pause_text = (
            f"PAUSED until {format_utc_timestamp(paused_until)} after {count_noun(health.consecutive_failures, 'failure')}; "
            f"last error: {health.last_error}"
            if paused_until is not None
            else "not paused"
        )
        print(
            f"Model {model.name}: {describe_model(model, roles_run_by_model(app, model.name), connection=app.connection)}; {pause_text}"
        )
    if any_hosted_model(app):
        print(f"Hosted spend: {describe_hosted_spend(app, read_current_hosted_spend(app))}")
    else:
        print("Hosted models: off ([privacy] allow_hosted_models = false); nothing is sent to a hosted service")


def _print_queue_by_priority_class(app: AppContext) -> None:
    """Count and age per worker class, so sustained new arrivals delaying older work are visible."""
    now = utc_now()
    class_summaries = summarize_queued_jobs_by_class(app.connection, now)
    if not class_summaries:
        return
    print(
        "Queue by class (claimed in this order): "
        + "; ".join(
            f"{int(summary.priority_class)} {PRIORITY_CLASS_LABELS[summary.priority_class]} {summary.queued_count}, "
            f"oldest {_describe_age(now - summary.oldest_queued_at)}"
            for summary in class_summaries
        )
    )


def _describe_age(age: timedelta) -> str:
    total_hours = age.total_seconds() / 3600
    return f"{total_hours / 24:.1f} d" if total_hours >= 48 else f"{total_hours:.1f} h"


def _print_screening_summary(app: AppContext, topic_keys: dict[str, str]) -> None:
    """The embedding model, how many candidates are scored, and today's promotions per reason and topic."""
    connection, screening_settings = app.connection, app.config.screening
    model_description = screening_settings.embedding_backend
    if screening_settings.embedding_backend == EMBEDDING_BACKEND_HASHING:
        model_description += " (offline TEST embedder, not for real screening)"
    else:
        model_description += (
            f" {screening_settings.embedding_model} in {app.config.embedding_model_dir} "
            f"({'MISSING: run `paperwatch embedder install`' if is_embedding_model_missing(app.config) else 'installed'})"
        )
    scored_paper_count = count_papers_with_topic_scores(connection)
    waiting_count = count_waiting_papers_without_topic_score(connection)
    print(
        f"Screening: {model_description}; {count_noun(scored_paper_count, 'paper')} scored; "
        f"{count_noun(waiting_count, 'paper')} without a score (new since the last collect, seeds, or waiting for "
        "the embedding model)"
    )
    moment, report_timezone = utc_now(), app.config.report_timezone
    promotion_groups = count_promotions_by_reason_and_topic_since(
        connection, day_start_timestamp_at(moment, report_timezone)
    )
    print(
        f"  promoted today: {count_screening_promotions_today(connection, moment, report_timezone)} of "
        f"{screening_settings.daily_promotion_limit}; minimum score "
        f"{screening_settings.minimum_screening_score:g} (pool percentile), raw-score floor "
        f"{screening_settings.minimum_unnormalized_score:g}"
        + (
            "; by reason and topic: "
            + ", ".join(
                f"{group.promotion_reason} {topic_keys.get(group.topic_id, group.topic_id)} {group.promotion_count}"
                for group in promotion_groups
            )
            if promotion_groups
            else ""
        )
    )


def _print_topics(app: AppContext, topics: tuple[ActiveTopic, ...]) -> None:
    """Every topic in the database with its status, revision, and stored results; for the active ones their input
    mode and anything missing; then each seed source's sync state."""
    stored_topics = load_topics(app.connection)
    if not stored_topics:
        print(
            "Topics: none yet. Add one with `paperwatch topic add KEY --question ... --phrase ... --category ...`, "
            f"or apply a topics file: `paperwatch topic apply {app.config.home_dir / TOPICS_FILE_NAME}`."
        )
        return
    status_counts = Counter(topic.status.value for topic in stored_topics)
    print(
        "Topics: " + ", ".join(f"{status_counts[status]} {status}" for status in TopicStatus if status_counts[status])
    )
    result_counts = count_topic_results(app.connection)
    profiles_by_topic_id = {profile.topic_id: profile for profile in build_research_profiles(app.connection, topics)}
    for stored_topic in stored_topics:
        if stored_topic.status == TopicStatus.ARCHIVED:
            continue
        counts = result_counts.get(stored_topic.topic_id, TopicResultCounts())
        print(
            f"  {stored_topic.topic_key} ({stored_topic.status}, revision {stored_topic.current_revision}, priority "
            f"{stored_topic.priority:g}"
            + (f", expires after {stored_topic.expires_on}" if stored_topic.expires_on else "")
            + f"): {count_noun(counts.scored_candidates, 'candidate score')}, "
            f"{count_noun(counts.assessed_reviews, 'assessed reading')}, "
            f"{count_noun(counts.promoted_papers, 'promotion')}"
        )
        profile = profiles_by_topic_id.get(stored_topic.topic_id)
        if profile is None:
            continue
        print(f"    [{profile.input_mode}] {_describe_topic_inputs(profile)}")
        for explanation in profile.explain_missing_inputs():
            print(f"    ! {explanation}")
        for example_line in describe_example_papers(
            resolve_example_papers(app.connection, profile.topic)[1],
            lookups_allowed=app.config.collector.allow_lookup_by_seed_identifier,
            with_identifiers=False,  # private: `paperwatch topic show KEY` lists them
        ):
            print(f"    {example_line}")
    empty_profile_explanation = explain_empty_research_profile(tuple(profiles_by_topic_id.values()))
    if empty_profile_explanation:
        print(f"  {empty_profile_explanation}")

    for seed_source_reference in seed_sources_of_all_topics(topics):
        active_count, title_only_count = count_active_seeds_by_source(app.connection, seed_source_reference)
        checkpoint = load_source_checkpoint(app.connection, seed_source_reference.checkpoint_key)
        if checkpoint is None:
            sync_state = "never synced (run `paperwatch collect`)"
        else:
            last_complete = checkpoint.last_completed_interval_end or "never"
            sync_state = f"last complete sync {last_complete}"
            if checkpoint.cursor and seed_source_reference.seed_source == "zotero":
                sync_state += f", library version {checkpoint.cursor}"
            if checkpoint.coverage_status == "blocked":
                sync_state += f"; LAST ATTEMPT FAILED: {checkpoint.stop_reason} (using the cached seed set)"
        print(
            f"Seed source {seed_source_reference.display_label}: {count_noun(active_count, 'active seed')}, "
            f"{title_only_count} title-only; {sync_state}"
        )


def _describe_topic_inputs(profile: TopicResearchProfile) -> str:
    topic = profile.topic
    seed_part = count_noun(len(profile.active_seeds), "active seed")
    if profile.title_only_seed_count:
        seed_part += f" ({profile.title_only_seed_count} title-only)"
    return (
        f"question {'set' if topic.has_written_question else 'none'}; "
        f"{count_noun(len(topic.public_queries), 'public phrase')}; "
        f"{count_noun(len(topic.arxiv_categories), 'arXiv category', 'arXiv categories')}; {seed_part} from "
        f"{count_noun(len(profile.seed_sources), 'seed source')}"
    )


def _print_provider_access_summary(app: AppContext) -> None:
    """Outbound traffic today (only the collector makes any), request budgets used, and paused providers."""
    outbound_rows = summarize_outbound_requests_today(app.connection)
    if not outbound_rows:
        print("Outbound requests today: none")
    else:
        print(
            "Outbound requests today: "
            + ", ".join(f"{row.provider_name} {row.outcome} {row.request_count}" for row in outbound_rows)
        )
    # The last successful fetch per source, so a silent outage is visible even on a quiet day.
    for last_fetch in load_last_fetch_per_provider(app.connection):
        failure_text = (
            f"; last failure {last_fetch.last_failure_at}"
            if last_fetch.last_failure_at and last_fetch.last_failure_at > last_fetch.last_success_at
            else ""
        )
        print(f"  Last successful fetch from {last_fetch.provider_name}: {last_fetch.last_success_at}{failure_text}")
    cost_rows = summarize_provider_cost_spending_today(app.connection)
    if cost_rows:
        print(
            "  Provider cost today: "
            + ", ".join(f"{row.provider_name} {row.cost_pool} {row.cost_spent:.4f}" for row in cost_rows)
        )
    blocked_count = sum(row.request_count for row in outbound_rows if row.outcome == "blocked")
    if blocked_count:
        print(
            f"  {count_noun(blocked_count, 'request')} refused by the access rules today (see the outbound_requests table)"
        )
    print_provider_pauses(app.connection)


def _print_reading_progress(app: AppContext) -> None:
    """Saved steps of readings not finished yet (they resume, not restart) and the reading priorities."""
    saved_stage_count = count_saved_stages_of_unfinished_readings(app.connection)
    if saved_stage_count:
        print(
            f"  {count_noun(saved_stage_count, 'saved reading step')} of unfinished readings "
            "(a retry resumes from them)"
        )
    minimum_priority = app.config.report.minimum_reading_priority
    reading_priorities = summarize_reading_priorities(app.connection, minimum_priority)
    if reading_priorities.assessed_review_count:
        print(
            f"  Reading priority: {count_noun(reading_priorities.assessed_review_count, 'review')} scored for an "
            f"active topic, {reading_priorities.at_or_above_minimum_count} at {minimum_priority}/100 or more for "
            "their best topic (report.minimum_reading_priority)"
        )


def _print_references_and_comparisons(app: AppContext) -> None:
    """Reference fetches, the research role's choices and today's admissions against the limit, gap
    searches, unresolved bibliography references, and comparisons with today's jobs against their limit."""
    connection, moment, report_timezone = app.connection, utc_now(), app.config.report_timezone
    fetch_counts = count_reference_fetches_by_status(connection)
    edge_counts = count_citation_edges(connection)
    unresolved_bibliography = count_unresolved_bibliography_identifiers(connection)
    print(
        f"References: {count_noun(fetch_counts.get('fetched', 0), 'paper')} fetched, "
        f"{fetch_counts.get('no_provider_record', 0)} without a provider record, {fetch_counts.get('blocked', 0)} "
        f"blocked; {count_noun(edge_counts.edge_count, 'citation edge')} "
        f"({edge_counts.unresolved_edge_count} not in the catalog); "
        f"{count_noun(unresolved_bibliography, 'bibliography identifier')} unresolved"
    )
    selection_counts = count_reference_selections_by_admission_status(connection)
    print(
        f"  Chosen references: {selection_counts.get('admitted', 0)} admitted, "
        f"{selection_counts.get('waiting_daily_cap', 0)} waiting for the daily limit, "
        f"{selection_counts.get('skipped', 0)} skipped; "
        f"{count_reference_admissions_today(connection, moment, report_timezone)} of "
        f"{app.config.references.daily_reference_readings} admitted today"
    )
    branch_counts = count_research_branches_by_status(connection)
    if branch_counts:
        print(
            f"  Gap searches: {branch_counts.get('requested', 0)} requested, {branch_counts.get('done', 0)} done, "
            f"{branch_counts.get('blocked', 0)} blocked; "
            f"{count_branches_requested_today(connection, moment, report_timezone)} of "
            f"{app.config.references.research_branches_per_day} requested today"
        )
    comparison_count = count_comparisons(connection)
    print(
        f"Comparisons: {comparison_count} saved; "
        f"{count_comparison_jobs_created_today(connection, moment, report_timezone)} of "
        f"{count_noun(app.config.comparisons.daily_comparison_jobs, 'comparison job')} queued today"
    )


def _print_collection_coverage(app: AppContext, topics: tuple[ActiveTopic, ...], topic_keys: dict[str, str]) -> None:
    """What each search covered, where it stopped and why, open gaps, budgets, and source text."""
    connection, collection_settings = app.connection, app.config.collection
    moment, report_timezone = utc_now(), app.config.report_timezone
    candidate_budget = CandidateAdmissionBudget.load_for_day(connection, collection_settings, moment, report_timezone)
    print(f"Collection: {candidate_budget.describe()}")

    for feed_checkpoint in load_source_checkpoints_with_prefix(connection, ARXIV_FEED_CHECKPOINT_PREFIX):
        print(
            f"  arXiv feed {feed_checkpoint.search_key.removeprefix(ARXIV_FEED_CHECKPOINT_PREFIX)}: last complete "
            f"poll {feed_checkpoint.last_completed_interval_end or 'never'}; {_describe_coverage(feed_checkpoint)}"
        )
    open_recoveries = [
        checkpoint
        for checkpoint in load_source_checkpoints_with_prefix(connection, ARXIV_RECOVERY_CHECKPOINT_PREFIX)
        if checkpoint.coverage_status != "exhausted"
    ]
    if open_recoveries:
        print(
            f"  Open coverage gaps: {count_noun(len(open_recoveries), 'missed-release recovery search', 'missed-release recovery searches')}"
        )
        for recovery_checkpoint in open_recoveries:
            print(
                f"    {recovery_checkpoint.search_key}: {recovery_checkpoint.candidates_admitted} recovered so far; "
                f"{_describe_coverage(recovery_checkpoint)}"
            )
    for label, checkpoint_prefix in (
        ("OpenAlex recent", OPENALEX_RECENT_CHECKPOINT_PREFIX),
        ("OpenAlex late listings", OPENALEX_LATE_CHECKPOINT_PREFIX),
    ):
        for window_checkpoint in load_source_checkpoints_with_prefix(connection, checkpoint_prefix):
            window = (
                f"{window_checkpoint.query_parameters.get('window_first_date')}.."
                f"{window_checkpoint.query_parameters.get('window_last_date')}"
            )
            print(
                f'  {label} "{window_checkpoint.query_parameters.get("public_value")}" '
                f"[{topic_keys.get(window_checkpoint.topic_id or '', '-')}]: window {window}, last complete sweep "
                f"{window_checkpoint.last_completed_interval_end or 'never'}; {_describe_coverage(window_checkpoint)}"
            )

    query_catalog = build_public_query_catalog(topics)
    for topic in topics:
        query_groups = historical_query_groups(topic.topic_id, query_catalog)
        if not query_groups:
            continue
        plan_checkpoints = [
            load_source_checkpoint(
                connection,
                history_plan_key(topic.topic_id, historical_queries, recency_schedule_settings(collection_settings)),
            )
            for historical_queries in query_groups
        ]
        started_plans = [plan for plan in plan_checkpoints if plan is not None]
        if not started_plans:
            print(f"  Historical search {topic.topic_key}: not started (runs on the next `collect`)")
            continue
        band_counts = count_search_windows_by_coverage_status(connection, topic.topic_id)
        band_summary = ", ".join(f"{coverage_status} {band_count}" for coverage_status, band_count in band_counts)
        band_summary = band_summary or "none yet"
        print(
            f"  Historical search {topic.topic_key}: {len(started_plans)} of "
            f"{count_noun(len(query_groups), 'phrase plan')} started; "
            f"{sum(plan.candidates_admitted for plan in started_plans)} of "
            f"{count_noun(sum(plan.candidate_budget or 0 for plan in started_plans), 'candidate')}; window searches: "
            f"{band_summary}"
        )
        for historical_queries, plan_checkpoint in zip(query_groups, plan_checkpoints, strict=True):
            public_value = historical_queries[0].public_value
            if plan_checkpoint is None:
                print(f'    "{public_value}": not started (runs on the next `collect`)')
                continue
            print(
                f'    "{public_value}": {plan_checkpoint.candidates_admitted} of '
                f"{count_noun(plan_checkpoint.candidate_budget or 0, 'candidate')}; {_describe_coverage(plan_checkpoint)}"
            )
        _print_admitted_by_window(connection, topic.topic_id, started_plans[0])

    text_groups = count_source_texts_by_status(connection)
    downloads_today = count_source_text_downloads_since(connection, day_start_timestamp_at(moment, report_timezone))
    print(
        "Source text: "
        + (
            ", ".join(
                f"{group.acquisition_status}"
                + (f"/{group.extraction_status}" if group.acquisition_status == "acquired" else "")
                + f" {group.edition_count}"
                for group in text_groups
            )
            or "none yet"
        )
        + f"; {downloads_today} of {count_noun(collection_settings.daily_source_text_budget, 'download')} used "
        f"today; local files from {app.config.local_sources_dir}"
    )
    print(measure_source_cache(app.config.source_cache_dir, app.config.collection).describe())
    extractor_readiness = describe_extractor_readiness(app.config.extractor)
    print(f"PDF/XML extractor: {extractor_readiness.detail}")
    print_full_text_availability(app.config.collection, app.config.extractor, app.config.local_sources_dir)
    withdrawn_count = count_withdrawn_papers(connection)
    if withdrawn_count:
        print(
            f"Withdrawn or retracted papers: {withdrawn_count} (never recommended; a previously reported one gets a "
            "correction in the next report)"
        )


def _describe_coverage(checkpoint: SourceCheckpoint) -> str:
    return f"{checkpoint.coverage_status}" + (f" ({checkpoint.stop_reason})" if checkpoint.stop_reason else "")


def _print_admitted_by_window(connection: sqlite3.Connection, topic_id: str, plan_checkpoint: SourceCheckpoint) -> None:
    """How the topic's historical candidates spread over its recency-weighted windows (newest first)."""
    admitted_by_window = []
    for window in plan_windows(plan_checkpoint):
        admitted_count = count_candidates_admitted_by_search_window(connection, topic_id, window.label)
        admitted_by_window.append(f"{window.first_date.year}-{window.last_date.year} {admitted_count}")
    print("    admitted per window (newest first): " + ", ".join(admitted_by_window))
