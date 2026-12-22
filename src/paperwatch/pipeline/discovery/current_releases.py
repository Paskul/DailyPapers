"""Current releases: arXiv category feeds, missed-release recovery, and recent OpenAlex windows.

arXiv category feeds (checkpoint `arxiv-feed:<category>`)
  * Every approved category is polled once per run with If-None-Match, so an unchanged feed costs one 304.
    The feed changes once per announcement day; a later poll of the same feed finds the same records (no-ops).
  * Each item is labelled new, cross-listed, or revised (paper_discoveries / paper_editions.announcement_kind).
  * The checkpoint's `last_completed_interval_end` is the last poll whose items were all stored.
  * Every record of a feed becomes a candidate, in the feed's order; the screening stage decides relevance. Only
    the run's candidate safety limit (pipeline/candidate_budget.py) can stop a feed part-way, and then the rest of
    the announcement is left to a recovery search.

Missed releases (checkpoints `arxiv-recovery:<category>:<first day>..<last day>`)
  A feed shows only the latest announcement, which stays up at least a day. So a release can be missed only if no poll
  completed for longer than ARXIV_FEED_SAFE_GAP, or if the daily candidate budget cut a poll short. In both cases a
  dated arXiv API search over submission dates (from ARXIV_SUBMISSION_LAG before the last complete poll up to now)
  is recorded as its own checkpoint: an open coverage gap until it is exhausted. It pages from saved cursors across
  runs, within the run's candidate safety limit. Revisions of papers never seen are not recovered (the API selects by first
  submission date); revisions of known papers arrive with their next sighting.

Recent OpenAlex windows (checkpoint `openalex-recent:<query id>`)
  Journal and conference work outside arXiv: each approved OpenAlex phrase is searched over publication dates from
  `openalex_recent_window_days` before the last completed sweep up to today, at most once per
  `openalex_recent_sweep_interval_hours`. The overlap re-checks works OpenAlex indexed late. An interrupted window keeps
  its window and cursor and resumes before a new window starts.

Late-listed works (checkpoint `openalex-late:<query id>`)
  OpenAlex lists some works weeks after their publication date, after the recent windows have passed it. Once per
  OPENALEX_LATE_SWEEP_INTERVAL, each phrase is searched again from `openalex_late_window_days` before the last
  completed pass up to the start of the recent window. Results come by relevance, which says nothing about when a work
  was listed, so a page without anything new does not end the pass; a pass reads at most
  OPENALEX_LATE_SWEEP_PAGES pages per phrase (at most `pages_per_search_per_run` in one run). A pass cut short by a
  budget, an outage or the run's limits keeps its window and cursor and continues on the next run.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta

from paperwatch.core.clock import parse_utc_timestamp
from paperwatch.core.discovery_routes import RouteKind, arxiv_feed_route, arxiv_recovery_route, openalex_recent_route
from paperwatch.core.errors import ProviderUnavailable, SourceAccessDenied, SourceInputError
from paperwatch.core.paper_records import CollectedPaperRecord
from paperwatch.pipeline.collection_context import CollectionContext
from paperwatch.pipeline.discovery.paged_search import (
    PARAMETER_PUBLIC_VALUE,
    SearchRunSummary,
    SearchTarget,
    is_search_resumable,
    mark_search_blocked,
    run_search_pages,
    search_parameters,
    stopped_for_a_missing_credential,
    window_from_parameters,
)
from paperwatch.pipeline.page_ingestion import PageIngestionResult, ingest_records_with_checkpoints
from paperwatch.providers.arxiv_atom import ParsedFeed, parse_category_feed
from paperwatch.providers.provider_gateway import ProviderResponse
from paperwatch.providers.provider_requests import PublicationWindow
from paperwatch.providers.public_query_catalog import (
    QUERY_KIND_CATEGORY,
    QUERY_KIND_KEYWORDS,
    PublicQuery,
    build_public_query_catalog,
)
from paperwatch.storage.database import write_transaction
from paperwatch.storage.discovery_route_runs import RouteRun, RouteRunOutcome, record_route_run
from paperwatch.storage.source_checkpoints import (
    SearchCoverageStatus,
    SourceCheckpoint,
    load_source_checkpoint,
    load_source_checkpoints_with_prefix,
    save_source_checkpoint,
)

ARXIV_FEED_SAFE_GAP = timedelta(hours=24)  # a feed shows each announcement for at least this long
ARXIV_SUBMISSION_LAG = timedelta(days=4)  # submissions are announced up to ~4 days later (weekends)
ARXIV_FEED_CHECKPOINT_PREFIX = "arxiv-feed:"
ARXIV_RECOVERY_CHECKPOINT_PREFIX = "arxiv-recovery:"
OPENALEX_RECENT_CHECKPOINT_PREFIX = "openalex-recent:"
OPENALEX_LATE_CHECKPOINT_PREFIX = "openalex-late:"
OPENALEX_LATE_SWEEP_INTERVAL = timedelta(days=7)
OPENALEX_LATE_SWEEP_PAGES = 10  # per phrase and pass: the 1,000 most relevant works of the window
PARAMETER_PAGES_FETCHED = "pages_fetched"
FEED_ETAG_RESPONSE_HEADER = "etag"
ARXIV_FEED_ROUTE_FAMILY = "arxiv-feed"


def collect_current_releases(context: CollectionContext) -> list[str]:
    """Feeds first, then any open recovery windows, recent OpenAlex windows, and the weekly pass for late-listed
    works. Returns lines for the operator."""
    report_lines = [
        poll_category_feed(context, arxiv_category) for arxiv_category in approved_arxiv_categories(context)
    ]
    report_lines += run_open_recovery_searches(context)
    report_lines += sweep_recent_openalex_windows(context)
    report_lines += sweep_late_listed_openalex_works(context)
    return report_lines


def poll_category_feed(context: CollectionContext, arxiv_category: str) -> str:
    """Fetch one category feed and store every record it lists."""
    return store_category_feed(context, fetch_category_feed(context, arxiv_category))


def approved_arxiv_categories(context: CollectionContext) -> list[str]:
    """Each approved category once, in topic order (several topics may share one)."""
    categories = [
        public_query.public_value
        for public_query in build_public_query_catalog(context.topics).values()
        if public_query.query_kind == QUERY_KIND_CATEGORY
    ]
    return list(dict.fromkeys(categories))


# --------------------------------------------------------------------------------------------------------------------
# arXiv category feeds
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class PolledCategoryFeed:
    """One category feed after its request: the parsed feed (None = HTTP 304), or the line saying why it was not
    polled (blocked)."""

    arxiv_category: str
    feed_checkpoint: SourceCheckpoint
    previous_complete_poll: str | None
    stored_etag: str | None
    feed_response: ProviderResponse | None = None
    parsed_feed: ParsedFeed | None = None
    blocked_report_line: str | None = None

    @property
    def feed_records(self) -> list[CollectedPaperRecord]:
        return self.parsed_feed.records if self.parsed_feed else []

    def has_coverage_gap(self, run_started_at: datetime) -> bool:
        """No complete poll for longer than a feed shows an announcement: a recovery search will be scheduled."""
        return (
            self.previous_complete_poll is not None
            and run_started_at - parse_utc_timestamp(self.previous_complete_poll) > ARXIV_FEED_SAFE_GAP
        )


def fetch_category_feed(context: CollectionContext, arxiv_category: str) -> PolledCategoryFeed:
    feed_key = f"{ARXIV_FEED_CHECKPOINT_PREFIX}{arxiv_category}"
    feed_checkpoint = load_source_checkpoint(context.connection, feed_key) or SourceCheckpoint(
        search_key=feed_key, source_name="arxiv", query_parameters={"category": arxiv_category}
    )
    previous_complete_poll = feed_checkpoint.last_completed_interval_end
    polled_feed = PolledCategoryFeed(
        arxiv_category,
        feed_checkpoint,
        previous_complete_poll,
        feed_checkpoint.cursor if previous_complete_poll else None,
    )
    try:
        polled_feed.feed_response = context.gateway.poll_category_feed(
            arxiv_category, if_none_match_etag=polled_feed.stored_etag
        )
        polled_feed.parsed_feed = (
            None
            if polled_feed.feed_response.was_not_modified
            else parse_category_feed(polled_feed.feed_response.body_bytes, arxiv_feed_route(arxiv_category))
        )
    except (ProviderUnavailable, SourceAccessDenied, SourceInputError) as problem:
        blocked_checkpoint = mark_search_blocked(context, feed_checkpoint, problem)
        polled_feed.blocked_report_line = (
            f"arXiv feed {arxiv_category}: NOT polled ({blocked_checkpoint.stop_reason}"
            f"); the last complete poll was {previous_complete_poll or 'never'}"
        )
        record_route_run(
            context.connection,
            RouteRun(
                coverage_key=arxiv_feed_route(arxiv_category),
                route_family=ARXIV_FEED_ROUTE_FAMILY,
                run_started_at=context.started_at_timestamp,
                outcome=RouteRunOutcome.BLOCKED,
                stop_reason=blocked_checkpoint.stop_reason,
            ),
        )
    return polled_feed


def store_category_feed(context: CollectionContext, polled_feed: PolledCategoryFeed) -> str:
    if polled_feed.blocked_report_line is not None:
        return polled_feed.blocked_report_line
    arxiv_category, feed_checkpoint = polled_feed.arxiv_category, polled_feed.feed_checkpoint
    previous_complete_poll, parsed_feed = polled_feed.previous_complete_poll, polled_feed.parsed_feed
    feed_route = arxiv_feed_route(arxiv_category)
    gap_is_too_long = polled_feed.has_coverage_gap(context.started_at)
    feed_response_headers = polled_feed.feed_response.response_headers if polled_feed.feed_response else {}
    response_etag = feed_response_headers.get(FEED_ETAG_RESPONSE_HEADER) or polled_feed.stored_etag
    admission_limit = context.candidate_budget.remaining_for_route(feed_route)
    scheduled_recovery_keys: list[str] = []

    def feed_checkpoints_after_page(page_result: PageIngestionResult) -> list[SourceCheckpoint]:
        """Inside the page transaction: the feed's own checkpoint, plus a recovery search if coverage has a gap."""
        checkpoints: list[SourceCheckpoint] = []
        cut_by_safety_limit = page_result.was_stopped_by_admission_limit
        if gap_is_too_long or cut_by_safety_limit:
            recovery_checkpoint = _new_recovery_checkpoint_if_absent(context, arxiv_category, previous_complete_poll)
            if recovery_checkpoint is not None:
                checkpoints.append(recovery_checkpoint)
                scheduled_recovery_keys.append(recovery_checkpoint.search_key)
        if cut_by_safety_limit:
            # The recovery search now owns the uncovered window; forget the ETag so the next poll re-reads the feed.
            completed_feed = replace(
                feed_checkpoint,
                cursor=None,
                coverage_status=SearchCoverageStatus.CAPPED,
                stop_reason="candidate safety limit of the run reached after part of the feed; the rest "
                "is left to the recovery search",
                last_completed_interval_end=context.started_at_timestamp,
            )
        else:
            completed_feed = replace(
                feed_checkpoint,
                cursor=response_etag,
                coverage_status=SearchCoverageStatus.EXHAUSTED,
                stop_reason=_describe_feed_poll(parsed_feed),
                last_completed_interval_end=context.started_at_timestamp,
            )
        return checkpoints + [
            replace(
                completed_feed,
                candidates_admitted=feed_checkpoint.candidates_admitted + page_result.new_papers_admitted,
            )
        ]

    page_result = ingest_records_with_checkpoints(
        context.connection,
        polled_feed.feed_records,
        admission_limit=admission_limit,
        active_seed_paper_ids=context.active_seed_paper_ids,
        admission_filter=context.admission_filter,
        max_attempts_per_job=context.max_attempts_per_job,
        checkpoints_after_page=feed_checkpoints_after_page,
    )
    if parsed_feed is not None:
        page_result.skipped_malformed_records += sum(parsed_feed.skipped_entry_counts.values())
    context.candidate_budget.record_route_admissions(feed_route, page_result.new_papers_admitted)
    context.candidate_budget.record_cut(feed_route, page_result.skipped_over_admission_limit)

    label = f"arXiv feed {arxiv_category}"
    report_line = (
        f"{label}: unchanged since the last poll (HTTP 304)"
        if parsed_feed is None
        else page_result.describe(f"{label} ({_describe_feed_poll(parsed_feed)})")
    )
    for recovery_key in scheduled_recovery_keys:
        report_line += f"\n  coverage gap recorded; recovery search {recovery_key} scheduled"
    stored_feed = load_source_checkpoint(context.connection, feed_checkpoint.search_key)
    record_route_run(
        context.connection,
        RouteRun(
            coverage_key=feed_route,
            route_family=ARXIV_FEED_ROUTE_FAMILY,
            run_started_at=context.started_at_timestamp,
            outcome=RouteRunOutcome.RAN,
            records_returned=page_result.records_received,
            new_records=page_result.new_papers_admitted,
            stop_reason=stored_feed.stop_reason if stored_feed else None,
            left_out_by_reason=page_result.left_out_by_reason,
        ),
    )
    return report_line


def _describe_feed_poll(parsed_feed: ParsedFeed | None) -> str:
    if parsed_feed is None:
        return "unchanged (HTTP 304)"
    kind_counts = parsed_feed.announcement_kind_counts
    return (
        f"announcement {parsed_feed.announcement_date or 'none'}: {kind_counts.get('new', 0)} new, "
        f"{kind_counts.get('cross_list', 0)} cross-listed, {kind_counts.get('revision', 0)} revised"
    )


def _new_recovery_checkpoint_if_absent(
    context: CollectionContext, arxiv_category: str, previous_complete_poll: str | None
) -> SourceCheckpoint | None:
    """A dated search from the submission lag before the last complete poll (or before now) up to today."""
    window_anchor = parse_utc_timestamp(previous_complete_poll) if previous_complete_poll else context.started_at
    recovery_window = PublicationWindow((window_anchor - ARXIV_SUBMISSION_LAG).date(), context.started_at.date())
    recovery_key = (
        f"{ARXIV_RECOVERY_CHECKPOINT_PREFIX}{arxiv_category}:{recovery_window.first_date.isoformat()}.."
        f"{recovery_window.last_date.isoformat()}"
    )
    if load_source_checkpoint(context.connection, recovery_key) is not None:
        return None  # the same window is already being recovered
    category_query_id = _category_query_id(context, arxiv_category)
    if category_query_id is None:
        return None
    target = SearchTarget(
        "arxiv", category_query_id, recovery_window, arxiv_recovery_route(arxiv_category), RouteKind.CURRENT_RELEASE
    )
    return SourceCheckpoint(
        search_key=recovery_key,
        source_name="arxiv",
        query_parameters=search_parameters(target, arxiv_category),
        stop_reason="scheduled after a feed coverage gap",
    )


# --------------------------------------------------------------------------------------------------------------------
# Missed-release recovery
# --------------------------------------------------------------------------------------------------------------------


def run_open_recovery_searches(context: CollectionContext) -> list[str]:
    report_lines = []
    approved_categories = set(approved_arxiv_categories(context))
    for recovery_checkpoint in load_source_checkpoints_with_prefix(
        context.connection, ARXIV_RECOVERY_CHECKPOINT_PREFIX
    ):
        arxiv_category = recovery_checkpoint.query_parameters.get(PARAMETER_PUBLIC_VALUE)
        if not isinstance(arxiv_category, str) or arxiv_category not in approved_categories:
            continue  # its category is no longer approved
        category_query_id = _category_query_id(context, arxiv_category)
        if category_query_id is None or not is_search_resumable(recovery_checkpoint):
            continue  # finished, or its category is no longer approved
        target = SearchTarget(
            "arxiv",
            category_query_id,
            window_from_parameters(recovery_checkpoint.query_parameters),
            arxiv_recovery_route(arxiv_category),
            RouteKind.CURRENT_RELEASE,
        )
        summary = run_search_pages(
            context, recovery_checkpoint, target, maximum_pages=context.collection_settings.pages_per_search_per_run
        )
        report_lines.append(f"Recovery {summary.describe()}")
    return report_lines


def _category_query_id(context: CollectionContext, arxiv_category: str | None) -> str | None:
    for query_id, public_query in build_public_query_catalog(context.topics).items():
        if public_query.query_kind == QUERY_KIND_CATEGORY and public_query.public_value == arxiv_category:
            return query_id
    return None


# --------------------------------------------------------------------------------------------------------------------
# Recent OpenAlex windows
# --------------------------------------------------------------------------------------------------------------------


def sweep_recent_openalex_windows(context: CollectionContext) -> list[str]:
    report_lines = []
    collection_settings = context.collection_settings
    window_days = timedelta(days=collection_settings.openalex_recent_window_days)
    for query_id, public_query in _openalex_phrase_queries(context):
        recent_key = f"{OPENALEX_RECENT_CHECKPOINT_PREFIX}{query_id}"
        recent_checkpoint = load_source_checkpoint(context.connection, recent_key)
        if recent_checkpoint is None or not _has_unfinished_window(recent_checkpoint):
            sweep_interval = timedelta(hours=collection_settings.openalex_recent_sweep_interval_hours)
            if recent_checkpoint is not None and _swept_within(recent_checkpoint, context.started_at, sweep_interval):
                continue
            recent_checkpoint = _start_new_window(
                context,
                recent_key,
                public_query,
                recent_checkpoint,
                lookback=window_days,
                last_date=context.started_at.date(),
            )
        summary = run_search_pages(
            context,
            recent_checkpoint,
            _openalex_window_target(query_id, recent_checkpoint),
            maximum_pages=collection_settings.pages_per_search_per_run,
        )
        report_lines.append(_describe_openalex_sweep("OpenAlex recent", public_query, summary))
    return report_lines


def sweep_late_listed_openalex_works(context: CollectionContext) -> list[str]:
    """The weekly pass over the older publication dates (module docstring), or the rest of one that was cut short."""
    report_lines = []
    collection_settings = context.collection_settings
    lookback = timedelta(days=collection_settings.openalex_late_window_days)
    recent_window = timedelta(days=collection_settings.openalex_recent_window_days)
    if lookback <= recent_window:
        return []
    for query_id, public_query in _openalex_phrase_queries(context):
        late_key = f"{OPENALEX_LATE_CHECKPOINT_PREFIX}{query_id}"
        late_checkpoint = load_source_checkpoint(context.connection, late_key)
        if late_checkpoint is None or not _has_unfinished_window(late_checkpoint):
            if late_checkpoint is not None and _swept_within(
                late_checkpoint, context.started_at, OPENALEX_LATE_SWEEP_INTERVAL
            ):
                continue
            late_checkpoint = _start_new_window(
                context,
                late_key,
                public_query,
                late_checkpoint,
                lookback=lookback,
                last_date=(context.started_at - recent_window).date(),
            )
        pages_before = late_checkpoint.query_parameters.get(PARAMETER_PAGES_FETCHED, 0)
        summary = run_search_pages(
            context,
            late_checkpoint,
            _openalex_window_target(query_id, late_checkpoint),
            maximum_pages=min(collection_settings.pages_per_search_per_run, OPENALEX_LATE_SWEEP_PAGES - pages_before),
        )
        summary.final_checkpoint = _count_late_pages(context, summary, pages_before + summary.pages_fetched)
        report_lines.append(_describe_openalex_sweep("OpenAlex late listings", public_query, summary))
    return report_lines


def _count_late_pages(context: CollectionContext, summary: SearchRunSummary, pages_of_pass: int) -> SourceCheckpoint:
    """Store how many pages the pass has read, and end it when that is all a pass reads."""
    checkpoint = summary.final_checkpoint
    checkpoint = replace(
        checkpoint, query_parameters={**checkpoint.query_parameters, PARAMETER_PAGES_FETCHED: pages_of_pass}
    )
    if pages_of_pass >= OPENALEX_LATE_SWEEP_PAGES and is_search_resumable(checkpoint):
        checkpoint = replace(
            checkpoint,
            coverage_status=SearchCoverageStatus.EXHAUSTED,
            stop_reason=f"the {pages_of_pass} most relevant pages were read",
            last_completed_interval_end=context.started_at_timestamp,
        )
    with write_transaction(context.connection):
        save_source_checkpoint(context.connection, checkpoint)
    return checkpoint


def _openalex_phrase_queries(context: CollectionContext) -> list[tuple[str, PublicQuery]]:
    return [
        (query_id, public_query)
        for query_id, public_query in build_public_query_catalog(context.topics).items()
        if public_query.provider_name == "openalex" and public_query.query_kind == QUERY_KIND_KEYWORDS
    ]


def _openalex_window_target(query_id: str, checkpoint: SourceCheckpoint) -> SearchTarget:
    """The search of the window the checkpoint holds. Both passes label their records as a recent OpenAlex search."""
    return SearchTarget(
        "openalex",
        query_id,
        window_from_parameters(checkpoint.query_parameters),
        openalex_recent_route(query_id),
        RouteKind.CURRENT_RELEASE,
    )


def _describe_openalex_sweep(label: str, public_query: PublicQuery, summary: SearchRunSummary) -> str:
    # The approved public phrase follows the search key, as in the historical search line (several lines look alike).
    search_key, _separator, counts = summary.describe().partition(": ")
    return f"{label} {search_key} ({public_query.public_value}): {counts}"


def _has_unfinished_window(checkpoint: SourceCheckpoint) -> bool:
    """A window to resume first. One that served its first page and needs a key for more counts as finished."""
    return (
        window_from_parameters(checkpoint.query_parameters) is not None
        and is_search_resumable(checkpoint)
        and not stopped_for_a_missing_credential(checkpoint)
    )


def _swept_within(checkpoint: SourceCheckpoint, now: datetime, interval: timedelta) -> bool:
    if not checkpoint.last_completed_interval_end:
        return False
    return now - parse_utc_timestamp(checkpoint.last_completed_interval_end) < interval


def _start_new_window(
    context: CollectionContext,
    search_key: str,
    public_query: PublicQuery,
    previous_checkpoint: SourceCheckpoint | None,
    *,
    lookback: timedelta,
    last_date: date,
) -> SourceCheckpoint:
    """From `lookback` before the last completed sweep (or before today) up to `last_date`."""
    anchor = (
        parse_utc_timestamp(previous_checkpoint.last_completed_interval_end)
        if previous_checkpoint and previous_checkpoint.last_completed_interval_end
        else context.started_at
    )
    target = SearchTarget(
        "openalex",
        public_query.query_id,
        PublicationWindow((anchor - lookback).date(), last_date),
        openalex_recent_route(public_query.query_id),
        RouteKind.CURRENT_RELEASE,
    )
    base_checkpoint = previous_checkpoint or SourceCheckpoint(
        search_key=search_key, source_name="openalex", topic_id=public_query.topic_id
    )
    return replace(
        base_checkpoint,
        query_parameters=search_parameters(target, public_query.public_value),
        cursor=None,
        coverage_status=SearchCoverageStatus.ACTIVE,
        stop_reason=None,
    )
