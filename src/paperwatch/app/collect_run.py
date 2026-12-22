"""One collection run (`paperwatch collect`): sync seeds, collect current and older papers, screen them, acquire
source text, and queue review jobs, in this order.

The collector is the only component allowed to contact paper providers (its process arms the collector egress
policy), and it does so only through paperwatch.providers.provider_gateway.ProviderGateway's fixed operations.

Stages of one run:
  1. Seeds: sync every configured Zotero collection and CSL JSON file (paperwatch.topics.seeds.seed_sync).
     A source that cannot be read keeps its last successful seed set; collection continues either way.
  2. Papers (paperwatch.pipeline.discovery): current releases first (arXiv category feeds, recovery of releases
     missed during downtime, recent OpenAlex windows), then each topic's finite historical search, all within the
     run's candidate safety limit (every record a provider returns is a candidate; screening decides relevance).
     `--fixture FILE` replaces these live searches with recorded records (a replay); `--skip-searches` skips them
     (what follows a rating step: the papers it promotes still get their text in step 4).
  2a. Expansion routes (live runs only, paperwatch.pipeline.discovery.expansion_stage): works citing each topic's
     seeds and well-rated readings, semantic search for each approved phrase, and papers similar to the seeds
     (Semantic Scholar recommendations, OpenAlex related works), each with its own switch in [discovery].
  2b. References and gap searches (live runs only): fetch the outgoing references of reviewed papers
     that address a topic's question (paperwatch.pipeline.discovery.reference_fetch), and run the gap searches the research
     role requested (paperwatch.pipeline.discovery.research_branches). Cited works and branch results join the catalog and
     are screened in step 3 like every other candidate.
  2c. Core references (live runs only, paperwatch.pipeline.discovery.core_references_stage): the pools are scored and
     ranked as promotion would rank them, and the works most cited by each topic's best-ranked candidates join the
     catalog; step 3 screens and ranks them in the same run (the embeddings computed here are cached for it).
  3. Screening (paperwatch.pipeline.screening): score every candidate for every topic on the CPU with the pinned
     local embedding model plus the phrase signal, then promote up to the daily limit (slots divided across topics
     first) and queue each reading in its priority class. Nothing leaves the machine and no model call is made.
  3a. Retention: delete old candidates that were never promoted, are no seed, and score below the promotion range
     (paperwatch.storage.candidate_retention), in batches; skipped when screening could not score.
  3b. Follow-up work (no network): queue the research role's choice of references for each fetched
     parent, admit choices that waited for the daily reference limit, and queue comparisons the daily comparison
     limit held back for recent reviews.
  4. Source text: for papers queued for review (reference readings included), a local file, else (not in a replay) a
     capped download: arXiv's HTML version, or a PDF, whose text is extracted in the sandbox when the extractor image
     is configured. A paper whose full text arrived gets its reading switched to the full text. The readings promoted
     in step 3, and the reference readings chosen since the last run, are held until this stage ends, so the worker
     does not read an abstract seconds before the text arrives. A paper whose text a provider could not deliver yet
     (paused, out of budget) keeps its reading held for the next run, for at most
     collection.source_text_maximum_hold_hours.
  5. Research profile: print each topic's input mode (keywords, seeds, or both) and anything missing.

Re-collecting is always safe: the catalog resolves each record to its canonical paper, every page commits with its
checkpoint, and a reading is queued only for a promoted paper whose preferred edition has text that was never read.
If the embedding model is unavailable, every other stage still runs, candidates wait unscored, and the command ends
with the screening failure (exit code 12) so the problem is visible.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from datetime import timedelta
from pathlib import Path

from paperwatch.app.context import (
    AppContext,
    comparison_queue_settings,
    extracted_text_settings,
    provider_gateway_settings,
    source_text_settings,
)
from paperwatch.core.clock import utc_now
from paperwatch.core.errors import PaperwatchError
from paperwatch.core.plurals import count_noun
from paperwatch.core.topic_records import ActiveTopic
from paperwatch.pipeline.collection_context import CollectionContext
from paperwatch.pipeline.comparisons.comparison_queue import queue_comparisons_for_recent_reviews
from paperwatch.pipeline.discovery.core_references_stage import TopicPoolOrder, run_core_references
from paperwatch.pipeline.discovery.current_releases import collect_current_releases
from paperwatch.pipeline.discovery.expansion_stage import run_expansion_routes
from paperwatch.pipeline.discovery.historical_search import run_historical_searches
from paperwatch.pipeline.discovery.phrase_suggestions import queue_phrase_suggestions
from paperwatch.pipeline.discovery.reference_fetch import fetch_references_of_reviewed_papers
from paperwatch.pipeline.discovery.reference_selection import (
    admit_waiting_reference_selections,
    queue_reference_selection_jobs,
)
from paperwatch.pipeline.discovery.research_branches import run_requested_research_branches
from paperwatch.pipeline.fulltext.awaited_texts import settle_awaited_texts
from paperwatch.pipeline.fulltext.sandboxed_extractor import describe_extractor_readiness
from paperwatch.pipeline.fulltext.source_text import SourceTextRunResult, acquire_source_texts
from paperwatch.pipeline.fulltext.text_prospects import readable_text_finder, text_prospects_from_settings
from paperwatch.pipeline.page_ingestion import ingest_records_with_checkpoints
from paperwatch.pipeline.reading.topic_reassessment import queue_topic_reassessments
from paperwatch.pipeline.screening.screening_stage import rank_active_topic_pools, run_screening_and_promotion
from paperwatch.providers.fixture_source import RecordedFixtureSource
from paperwatch.providers.provider_gateway import ProviderGateway
from paperwatch.storage.activity_log import COMPONENT_COLLECT, ActivityHandle, prune_old_activity, recorded_activity
from paperwatch.storage.candidate_retention import delete_expired_candidates
from paperwatch.storage.database import write_transaction
from paperwatch.storage.reading_queue import compute_source_text_hold_until, settle_readings_held_for_source_text
from paperwatch.storage.seed_store import seed_sources_of_all_topics
from paperwatch.topics.research_profile import (
    build_research_profiles,
    explain_empty_research_profile,
    load_active_seed_library_paper_ids,
)
from paperwatch.topics.seeds.example_lookup import look_up_example_papers
from paperwatch.topics.seeds.seed_sync import synchronize_all_seed_sources


def run_collection(
    app: AppContext,
    *,
    fixture_paths: list[Path],
    run_live_searches: bool,
    fetch_source_texts: bool = False,
    run_mode: str,
    report_line: Callable[[str], None],
    build_gateway: Callable[[], ProviderGateway] | None = None,
    await_ratings: bool = False,
) -> PaperwatchError | None:
    """Run every stage of one collection and return the screening failure, if the embedding model was unavailable
    (every other stage still ran). `report_line` receives the run's report for the operator, line by line.

    `fetch_source_texts`: whether providers may be asked for the text of the papers queued for review, with or
    without searches. Without both the run contacts nobody (a replay, the demo).

    `build_gateway` lets tests inject a gateway with a recorded transport; production uses the collector's. One
    gateway serves the whole run; it (and the credentials file) is created only if a stage needs a provider.

    `await_ratings`: a follow-up pass without searches comes after the rating step (`paperwatch run`), so a topic
    whose new short list waits for abstract ratings keeps its slots open for it. A run without searches never waits."""
    shared_gateway: list[ProviderGateway] = []
    topics = app.load_active_topics(pause_expired=True)

    def build_gateway_once() -> ProviderGateway:
        if not shared_gateway:
            shared_gateway.append(
                build_gateway()
                if build_gateway
                else ProviderGateway.for_collector(app.connection, provider_gateway_settings(app.config, topics))
            )
        return shared_gateway[0]

    prune_old_activity(app.connection)
    with recorded_activity(app.connection, "run", {"mode": run_mode}, component=COMPONENT_COLLECT) as run_activity:
        screening_failure = _run_collect_stages(
            app,
            topics,
            build_gateway_once,
            fixture_paths,
            run_live_searches,
            report_line,
            fetch_source_texts=fetch_source_texts,
            await_ratings=await_ratings and (run_live_searches or bool(fixture_paths)),
        )
        if screening_failure is not None:
            run_activity.end_as("failed", note=f"exit code {screening_failure.process_exit_code} (see the service log)")
    return screening_failure


def _run_collect_stages(
    app: AppContext,
    topics: tuple[ActiveTopic, ...],
    build_gateway_once: Callable[[], ProviderGateway],
    fixture_paths: list[Path],
    run_live_searches: bool,
    report_line: Callable[[str], None],
    *,
    fetch_source_texts: bool,
    await_ratings: bool,
) -> PaperwatchError | None:
    """The stages of one run, each recorded in the activity log (the dashboard shows which one is running)."""

    def stage(step_name: str) -> AbstractContextManager[ActivityHandle]:
        return recorded_activity(app.connection, step_name)

    with stage("seeds"):
        _synchronize_seed_sources(app, topics, build_gateway_once, report_line, allow_network=run_live_searches)
    collection_context = CollectionContext.start(
        app.connection,
        topics,
        app.config.collection,
        max_attempts_per_job=app.config.worker.max_attempts_per_job,
        build_gateway=build_gateway_once,
        report_timezone=app.config.report_timezone,
        active_seed_paper_ids=load_active_seed_library_paper_ids(app.connection, topics),
    )
    if fixture_paths:
        with stage("fixtures"):
            _import_recorded_fixtures(collection_context, fixture_paths, report_line)
    elif run_live_searches:
        # The provider stages can take minutes (each provider's request spacing); say what starts before it runs.
        report_line("Papers: searching current releases and each topic's searches ...")
        with stage("current_releases"):
            _report_lines(report_line, collect_current_releases(collection_context))
        with stage("historical_search"):
            _report_lines(report_line, run_historical_searches(collection_context))
        with stage("gap_searches"):
            _report_lines(report_line, run_requested_research_branches(collection_context))
        report_line("Expansion: citing works, semantic search and similar papers ...")
        with stage("expansion"):
            _report_lines(
                report_line,
                run_expansion_routes(
                    collection_context,
                    app.config.discovery,
                    allow_seed_lookups=app.config.collector.allow_lookup_by_seed_identifier,
                ),
            )
        report_line(f"Candidates: {collection_context.candidate_budget.describe()}")
        _report_lines(report_line, collection_context.candidate_budget.describe_cuts())
        with stage("references"):
            _report_lines(
                report_line,
                fetch_references_of_reviewed_papers(
                    collection_context, app.config.references, extracted_text_settings(app.config)
                ),
            )
        with stage("core_references"):
            _report_lines(
                report_line, run_core_references_stage(app, topics, collection_context, report_progress=report_line)
            )
    else:
        report_line("Papers: live arXiv / OpenAlex searches skipped (--skip-searches)")
    with stage("screening") as screening_activity:
        screening_result = run_screening_and_promotion(
            app.connection,
            topics,
            app.config.screening,
            embedding_model_dir=app.config.embedding_model_dir,
            max_attempts_per_job=app.config.worker.max_attempts_per_job,
            # Fresh: a topic's example paper found by a public route in this very run is a seed, not a candidate.
            active_seed_paper_ids=load_active_seed_library_paper_ids(app.connection, topics),
            report_timezone=app.config.report_timezone,
            moment=collection_context.started_at,
            hold_new_readings_until=compute_source_text_hold_until(
                utc_now(), app.config.collection.source_text_hold_minutes
            ),
            admission_filter=collection_context.admission_filter,
            triage_settings=app.config.triage,
            # A candidate without an abstract takes a reading slot only when a text can be read for it.
            readable_text_finder=readable_text_finder(
                text_prospects_from_settings(app.config.collection, app.config.extractor, app.config.local_sources_dir)
            ),
            report_progress=report_line,  # a long embedding step says so before and while it runs
            await_ratings=await_ratings,
        )
        if screening_result.embedder_failure is not None:
            screening_activity.end_as("failed", note=str(screening_result.embedder_failure))
    _report_lines(report_line, screening_result.report_lines)
    if screening_result.embedder_failure is None:  # stale scores must not decide what is deleted
        with stage("retention"):
            retention_days = app.config.collection.candidate_retention_days
            report_line(
                delete_expired_candidates(app.connection, retention_days=retention_days, moment=utc_now()).describe(
                    retention_days
                )
            )
    with stage("follow_up"):
        _report_lines(report_line, _queue_follow_up_work(app, topics, collection_context))
    source_text_result: SourceTextRunResult | None = None
    try:
        with stage("source_text"):
            source_text_result = acquire_source_texts(
                collection_context,
                source_text_settings(app.config),
                allow_network=fetch_source_texts,
                report_progress=report_line,
            )
        _report_lines(report_line, source_text_result.report_lines)
    finally:  # the held readings become due now, except those whose text a provider still owes
        collection_settings = app.config.collection
        with write_transaction(app.connection):
            held_readings = settle_readings_held_for_source_text(
                app.connection,
                papers_waiting_for_text=source_text_result.papers_waiting_for_text
                if source_text_result is not None
                else frozenset(),
                keep_held_until=utc_now() + timedelta(minutes=collection_settings.source_text_retry_hold_minutes),
                maximum_hold=timedelta(hours=collection_settings.source_text_maximum_hold_hours),
            )
        if held_readings.released or held_readings.kept_waiting_for_text:
            report_line(
                f"Readings: {count_noun(held_readings.released, 'held reading')} released to the worker, "
                f"{held_readings.kept_waiting_for_text} kept for the next run (their text is still on its way)"
            )
        with write_transaction(app.connection):  # a promoted paper without an abstract is noted, never read bare
            noted_without_text = settle_awaited_texts(
                app.connection,
                papers_waiting_for_text=source_text_result.papers_waiting_for_text
                if source_text_result is not None
                else frozenset(),
                downloads_possible_in_this_run=fetch_source_texts,
                extractor_can_run=describe_extractor_readiness(app.config.extractor).ready,
                maximum_hold=timedelta(hours=collection_settings.source_text_maximum_hold_hours),
                moment=utc_now(),
            )
        if noted_without_text:
            report_line(
                f"Readings: {count_noun(noted_without_text, 'promoted paper')} without an abstract noted, not read: "
                "their full text did not arrive"
            )
    _report_research_profile_summary(app, topics, report_line)
    return screening_result.embedder_failure


def run_core_references_stage(
    app: AppContext,
    topics: tuple[ActiveTopic, ...],
    collection_context: CollectionContext,
    *,
    report_progress: Callable[[str], None] | None = None,
) -> list[str]:
    """The core-references route, with the pools ranked by the screening stage's own code (step 2c).
    `report_progress` hears about a long embedding step (ranking the pools scores the new candidates first)."""

    def rank_pools() -> TopicPoolOrder | None:
        return rank_active_topic_pools(
            app.connection,
            topics,
            app.config.screening,
            embedding_model_dir=app.config.embedding_model_dir,
            active_seed_paper_ids=load_active_seed_library_paper_ids(app.connection, topics),
            moment=collection_context.started_at,
            admission_filter=collection_context.admission_filter,
            readable_text_finder=readable_text_finder(
                text_prospects_from_settings(app.config.collection, app.config.extractor, app.config.local_sources_dir)
            ),
            report_progress=report_progress,
        )

    return run_core_references(
        collection_context,
        app.config.discovery,
        allow_seed_lookups=app.config.collector.allow_lookup_by_seed_identifier,
        rank_pools=rank_pools,
    )


def _queue_follow_up_work(
    app: AppContext, topics: tuple[ActiveTopic, ...], collection_context: CollectionContext
) -> list[str]:
    """Follow-up queueing that needs no network: reference choices, waiting admissions, comparisons."""
    with write_transaction(app.connection):
        selection_jobs = queue_reference_selection_jobs(
            app.connection,
            app.config.references,
            max_attempts_per_job=app.config.worker.max_attempts_per_job,
            active_seed_paper_ids=collection_context.active_seed_paper_ids,
        )
        admitted, waiting, _skipped = admit_waiting_reference_selections(
            app.connection,
            app.config.references,
            max_attempts_per_job=app.config.worker.max_attempts_per_job,
            active_seed_paper_ids=collection_context.active_seed_paper_ids,
            moment=utc_now(),
            report_timezone=app.config.report_timezone,
        )
        comparison_jobs = queue_comparisons_for_recent_reviews(
            app.connection, comparison_queue_settings(app.config, topics), utc_now()
        )
        reassessment_jobs = queue_topic_reassessments(
            app.connection,
            topics,
            reassessments_per_topic_change=app.config.reading.reassessments_per_topic_change,
            max_attempts_per_job=app.config.worker.max_attempts_per_job,
        )
        suggestion_jobs = queue_phrase_suggestions(
            app.connection,
            topics,
            app.config.discovery,
            utc_now(),
            max_attempts_per_job=app.config.worker.max_attempts_per_job,
        )
    return [
        (
            f"Follow-up: {count_noun(selection_jobs, 'reference choice')} queued for the research role, "
            f"{count_noun(admitted, 'waiting reference reading')} admitted ({waiting} still waiting for the daily "
            f"limit), {count_noun(comparison_jobs, 'comparison')} queued, "
            f"{count_noun(reassessment_jobs, 'saved reading')} queued for re-assessment against new or changed "
            f"topics, {count_noun(suggestion_jobs, 'topic')} queued for phrase suggestions"
        )
    ]


def _synchronize_seed_sources(
    app: AppContext,
    topics: tuple[ActiveTopic, ...],
    build_gateway: Callable[[], ProviderGateway],
    report_line: Callable[[str], None],
    *,
    allow_network: bool,
) -> None:
    if not seed_sources_of_all_topics(topics):
        report_line("Seeds: no active topic names a Zotero collection or CSL JSON file")
    else:
        for seed_sync_outcome in synchronize_all_seed_sources(
            app.connection, topics, app.config.home_dir, build_gateway=build_gateway
        ):
            report_line(f"Seeds: {seed_sync_outcome.describe()}")
    for example_line in look_up_example_papers(
        app.connection,
        topics,
        lookups_allowed=app.config.collector.allow_lookup_by_seed_identifier,
        allow_network=allow_network,
        build_gateway=build_gateway,
    ):
        report_line(example_line)


def _import_recorded_fixtures(
    collection_context: CollectionContext, fixture_paths: list[Path], report_line: Callable[[str], None]
) -> None:
    """A replay: recorded records go through the same catalog, screening, promotion, and queueing as live pages."""
    for fixture_path in fixture_paths:
        paper_source = RecordedFixtureSource(fixture_path)
        page_result = ingest_records_with_checkpoints(
            collection_context.connection,
            paper_source.fetch_records(),
            admission_limit=None,
            active_seed_paper_ids=collection_context.active_seed_paper_ids,
            admission_filter=collection_context.admission_filter,
            max_attempts_per_job=collection_context.max_attempts_per_job,
        )
        report_line(page_result.describe(paper_source.source_name))


def _report_research_profile_summary(
    app: AppContext, topics: tuple[ActiveTopic, ...], report_line: Callable[[str], None]
) -> None:
    if not topics:
        report_line("Topics: none is active; nothing was searched or screened (see `paperwatch topic list`)")
    profiles = build_research_profiles(app.connection, topics)
    for profile in profiles:
        report_line(
            f"Topic {profile.topic_key}: {profile.input_mode}; "
            f"{count_noun(len(profile.active_seeds), 'active seed')}; "
            f"{count_noun(len(profile.topic.public_queries), 'approved phrase')}, "
            f"{count_noun(len(profile.topic.arxiv_categories), 'arXiv category', 'arXiv categories')} "
            f"({count_noun(len(profile.approved_public_query_ids), 'search', 'searches')})"
        )
        for explanation in profile.explain_missing_inputs():
            report_line(f"  note: {explanation}")
    empty_profile_explanation = explain_empty_research_profile(profiles)
    if empty_profile_explanation:
        report_line(empty_profile_explanation)


def _report_lines(report_line: Callable[[str], None], lines: list[str]) -> None:
    for line in lines:
        report_line(line)
