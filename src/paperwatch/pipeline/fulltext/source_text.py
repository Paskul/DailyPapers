"""Acquire full text for papers queued for review, then extract it in the sandbox ("Source text").

Shortlisted work = papers with a queued review job, i.e. those screening promoted. For each, in
queue order (priority class, then queue age), the first route that works wins:
  1. local file: a PDF/XML the user placed in the local sources folder (local_source_files.py). Free; no network.
  2. a VERSIONED arXiv PDF through arXiv's programmatic host (export.arxiv.org), for an arXiv edition.
  3. an OpenAlex content PDF (content.openalex.org), for an OpenAlex edition; needs an OpenAlex key.
Downloads (2 and 3) are limited to `collection.daily_source_text_budget` per UTC day, and go through the gateway's
fixed get_text(known_edition_id) operation, which re-checks the edition against its source records at dispatch.
A paper known by an arXiv id but catalogued only from another source (typically a cited work found through
OpenAlex) first gets its arXiv version looked up: one arXiv API call, used only when the arXiv title matches the
paper's, so its PDF can come from arXiv (free, and not limited like the OpenAlex PDF host).
When no text can come in this run (the extractor cannot run, downloads are switched off with a zero budget, or no
provider offers the paper's text) nothing is fetched for the paper and its reading is released at once, to be read
from the abstract; the run summary says why (SourceTextRunResult.released_without_text).
When no route has the text, the outcome is recorded (`unavailable`, with the reasons) and the review uses the
abstract. It is retried after RETRY_UNAVAILABLE_AFTER, at most MAXIMUM_ACQUISITION_ATTEMPTS times.

A provider pause, a used-up request budget, the day's used-up download budget, or a refusal that says "later"
(HTTP 429, 502, 503, 504, refused again on the one retry) is temporary: nothing is recorded for the paper. Any other
failure of a request sent for the paper (HTTP 500, 401, 403, a timeout, a connection error) counts as an attempt like
an unavailable text (recorded `unavailable` with the error, retried after RETRY_UNAVAILABLE_AFTER), so a paper whose
download always fails cannot pause its provider and hold up the papers behind it on every run. Providers pause briefly after rate limiting (arXiv for minutes after an HTTP 429, the OpenAlex
PDF host after a handful of downloads), and a paper skipped for that reason would otherwise be read from its abstract
minutes later although its PDF arrives in the next run. So the stage
  * waits out a short pause and tries those papers again (at most `collection.source_text_pause_wait_seconds` of
    waiting per run), and
  * returns the papers still waiting, whose readings `collect` keeps held for the next run instead of releasing them
    to the worker (paperwatch.storage.reading_queue.settle_readings_held_for_source_text; at most
    `collection.source_text_maximum_hold_hours` after they were queued, after which the abstract is read).

Extraction runs the pinned extractor in a container (paperwatch.pipeline.fulltext.sandboxed_extractor) on the CACHED
copy and stores the text next to it (state/cache/sources/<edition id>/<source hash>.txt). Without a configured image or
an installed container runtime the row says `not_configured`, and extraction happens on the first run after both
exist. When the extractor is configured but cannot run (the runtime does not start, its daemon is down, the image is
missing or its id is wrong: `ExtractorUnavailable`), that is a problem of the setup, not of the file: the row stays
waiting (`not_configured`, with the error), the stage tries no further file in this run, and the run summary says
once that the extractor is not usable and how to check it. A run first tries the extractor on the files that
already wait, before it downloads anything: when it cannot run, no PDF is downloaded in that run (the papers stay
held, like those waiting for a paused provider). The file is extracted on a later run once the extractor
runs. A failure of the extraction itself (the sandbox ran and the parser failed or timed out on this file) is
recorded as `failed` with the image that failed; such a file is tried again only when the configured image differs
from that one. After a successful extraction
the text's normalized fingerprint is stored and a promoted paper's queued reading switches to the full text (the
reading turns the text into passages); the worker never downloads anything itself.
"""

from __future__ import annotations

import hashlib
import sqlite3
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from paperwatch.config import CollectionSettings, ExtractorSettings
from paperwatch.core.clock import format_utc_timestamp, parse_utc_timestamp, utc_now
from paperwatch.core.errors import (
    ExtractionError,
    ExtractorUnavailable,
    ProviderUnavailable,
    SourceAccessDenied,
    SourceInputError,
    SourceRecordNotFound,
    SourceRequestBudgetExhausted,
)
from paperwatch.core.plurals import count_noun
from paperwatch.core.review_inputs import fingerprint_extracted_reading_text
from paperwatch.core.scholarly_identifiers import ARXIV_SCHEME, OPENALEX_SCHEME
from paperwatch.core.text_normalization import provider_title_matches_entry
from paperwatch.pipeline.collection_context import CollectionContext
from paperwatch.pipeline.fulltext.local_source_files import (
    LocalSourceFolder,
    file_stems_for_edition,
    file_stems_for_paper,
    read_local_source_bytes,
)
from paperwatch.pipeline.fulltext.sandboxed_extractor import (
    BYTES_PER_MEGABYTE,
    ExtractorReadiness,
    describe_extractor_readiness,
    extract_text_in_sandbox,
)
from paperwatch.pipeline.fulltext.source_cache_limit import prune_replaceable_downloads
from paperwatch.pipeline.page_ingestion import ingest_records_with_checkpoints
from paperwatch.providers.arxiv_atom import parse_api_search_page
from paperwatch.providers.provider_pauses import load_route_pause, nothing_was_sent
from paperwatch.providers.provider_requests import OPERATION_GET_TEXT, OPERATION_GET_WORK
from paperwatch.storage.catalog import load_paper, load_paper_aliases
from paperwatch.storage.database import write_transaction
from paperwatch.storage.fulltext_sources import (
    AcquiredSourceFile,
    EditionToAcquire,
    count_network_downloads_since,
    list_editions_in_text_preference_order,
    list_paper_ids_waiting_for_source_text,
    list_pending_extractions,
    load_unsuccessful_source_text_attempts,
    record_source_text_acquired,
    record_source_text_not_acquired,
    update_edition_extraction,
)
from paperwatch.storage.promotions import queue_new_reading_for_promoted_paper_in_transaction
from paperwatch.storage.source_cache import (
    CachedSourceFile,
    cached_edition_directory,
    store_extracted_text,
    store_source_bytes,
)

TEXT_ROUTE_LOCAL_FILE = "local_file"
TEXT_ROUTE_ARXIV_PDF = "arxiv_pdf"
TEXT_ROUTE_OPENALEX_CONTENT = "openalex_content"
ARXIV_PROVIDER_NAME = "arxiv"
NETWORK_TEXT_ROUTE_BY_SCHEME = {
    ARXIV_SCHEME: (TEXT_ROUTE_ARXIV_PDF, ARXIV_PROVIDER_NAME),
    OPENALEX_SCHEME: (TEXT_ROUTE_OPENALEX_CONTENT, "openalex"),
}
RETRY_UNAVAILABLE_AFTER = timedelta(days=1)
MAXIMUM_ACQUISITION_ATTEMPTS = 3
MAXIMUM_PAPERS_CONSIDERED_PER_RUN = 200
MAXIMUM_EXTRACTIONS_PER_RUN = 50
MAXIMUM_STORED_ERROR_CHARACTERS = 300
MAXIMUM_WAITING_ROUNDS_PER_RUN = 10  # a bound on retry rounds, whatever the providers answer
ARXIV_VERSION_LOOKUP_ROUTE_PREFIX = "arxiv-version-lookup:"  # discovery route of an arXiv version found this way


@dataclass
class SourceTextRunCounts:
    from_local_files: int = 0
    downloaded: int = 0
    unavailable: int = 0
    waiting_for_download_budget: int = 0
    waiting_for_a_provider: int = 0
    arxiv_versions_found: int = 0
    seconds_waited_for_providers: float = 0.0
    extracted: int = 0
    extraction_failed: int = 0
    extraction_not_configured: int = 0
    readings_switched_to_full_text: int = 0
    # Set when the configured extractor could not run in this run: the problem, with how to check the setup.
    extractor_unavailable: str | None = None
    extraction_waiting_for_extractor: int = 0
    # Papers whose PDF was not downloaded because a file already waiting showed that the extractor cannot run.
    downloads_skipped_for_unusable_extractor: bool = False

    def describe(self, downloads_remaining: int) -> str:
        return (
            f"Source text: {self.from_local_files} from local files, {self.downloaded} downloaded "
            f"({count_noun(downloads_remaining, 'download')} left today), {self.unavailable} unavailable (abstract only), "
            f"{self.waiting_for_download_budget} waiting for download budget, {self.waiting_for_a_provider} "
            f"waiting for a paused provider (waited {self.seconds_waited_for_providers:.0f} s), "
            f"{count_noun(self.arxiv_versions_found, 'arXiv version')} found for papers known by an arXiv id; extraction: "
            f"{self.extracted} extracted, {self.extraction_failed} failed, {self.extraction_not_configured} waiting "
            f"for the extractor image (set extractor.image); {count_noun(self.readings_switched_to_full_text, 'reading')} "
            "switched to full text"
        )

    def describe_extractor_unavailable(self) -> str | None:
        """The one line that says the configured extractor could not run, or None when it ran or was not needed."""
        if self.extractor_unavailable is None:
            return None
        no_download_note = (
            "; no PDF was downloaded in this run, because it could not be read afterwards"
            if self.downloads_skipped_for_unusable_extractor
            else ""
        )
        waiting_count = self.extraction_waiting_for_extractor
        return (
            f"Extractor: NOT usable, so {count_noun(waiting_count, 'source file')} "
            f"{'waits' if waiting_count == 1 else 'wait'} unextracted for a later run (nothing is marked failed){no_download_note}: {self.extractor_unavailable}"
        )


@dataclass(frozen=True)
class SourceTextRunResult:
    report_lines: list[str]
    # Readings no text can come for in this run, by the plain-words reason (with the setting or hint that changes
    # it): `collect` releases them at once, to be read from the abstract.
    released_without_text: dict[str, int] = field(default_factory=dict)
    # Papers whose text a provider (or the day's download budget) could not deliver in this run: `collect` keeps
    # their readings held for a later run (paperwatch.storage.reading_queue.settle_readings_held_for_source_text).
    papers_waiting_for_text: frozenset[str] = frozenset()


def wait_for_provider_pause(seconds: float) -> None:
    """Sleep through a provider's short pause (a module function, so tests can advance their clock instead)."""
    time.sleep(seconds)


@dataclass(frozen=True)
class SourceTextSettings:
    """Where source files are cached and where the user puts local ones, and the extractor's sandbox and limits."""

    source_cache_dir: Path
    local_sources_dir: Path
    extractor: ExtractorSettings


DOWNLOADS_SWITCHED_OFF_REASON = (
    "full-text downloads are switched off (collection.daily_source_text_budget = 0), and no file for it is in the "
    "local sources folder"
)


def describe_why_no_full_text_can_come(
    collection_settings: CollectionSettings, extractor_settings: ExtractorSettings
) -> str | None:
    """Why no reading can get a full text downloaded right now, with the setting or hint that changes it; None when
    downloads can happen. With downloads switched off, a file in the local sources folder is still used, and every
    other reading is released at once to be read from its abstract."""
    readiness = describe_extractor_readiness(extractor_settings)
    if not readiness.ready:
        return describe_extractor_problem(readiness)
    if collection_settings.daily_source_text_budget == 0:
        return DOWNLOADS_SWITCHED_OFF_REASON
    return None


def print_full_text_availability(
    collection_settings: CollectionSettings,
    extractor_settings: ExtractorSettings,
    local_sources_dir: Path | None = None,
) -> None:
    """For `paperwatch status`: say so in plain words when readings are read from their abstracts, and why. With the
    download budget at 0 nothing is downloaded, but files the user put in the local sources directory still are
    used, so the line says so instead of claiming that no full text can come."""
    readiness = describe_extractor_readiness(extractor_settings)
    if readiness.ready and collection_settings.daily_source_text_budget == 0:
        local_files = f" in {local_sources_dir}" if local_sources_dir is not None else ""
        print(
            "Full text: no full text is downloaded (collection.daily_source_text_budget = 0); files you put in the "
            f"local sources directory{local_files} are still used, and every other reading is made from its abstract"
        )
        return
    reason = describe_why_no_full_text_can_come(collection_settings, extractor_settings)
    if reason is not None:
        print(f"Full text: none can come, so new readings are released at once to be read from the abstract: {reason}")


def describe_extractor_problem(readiness: ExtractorReadiness) -> str:
    return f"the PDF extractor cannot run: {readiness.detail}" + (
        f" (to fix: {readiness.hint})" if readiness.hint else ""
    )


def acquire_source_texts(
    context: CollectionContext,
    source_text_settings: SourceTextSettings,
    *,
    allow_network: bool,
    report_progress: Callable[[str], None] = lambda line: None,
) -> SourceTextRunResult:
    """`report_progress` receives a line as soon as the stage starts a long wait (a paused provider)."""
    collection_settings = context.collection_settings
    extractor_readiness = describe_extractor_readiness(source_text_settings.extractor)
    source_text_run = _SourceTextRun(
        context,
        source_text_settings,
        LocalSourceFolder(source_text_settings.local_sources_dir),
        allow_network=allow_network,
        extractor_can_run=extractor_readiness.ready,
        extractor_problem=describe_extractor_problem(extractor_readiness),
        downloads_remaining=max(
            0,
            collection_settings.daily_source_text_budget - count_network_downloads_today(context.connection, context),
        ),
        report_progress=report_progress,
    )
    if extractor_readiness.ready and allow_network:
        # Files that were downloaded earlier and still wait are the cheapest test of the extractor: when it cannot
        # run, every PDF downloaded now would only join the queue.
        _extract_pending_texts(context, source_text_settings, source_text_run.counts)
        if source_text_run.counts.extractor_unavailable is not None:
            source_text_run.downloads_blocked_by_unusable_extractor = True
            source_text_run.counts.downloads_skipped_for_unusable_extractor = True
    for paper_id in list_paper_ids_waiting_for_source_text(context.connection, MAXIMUM_PAPERS_CONSIDERED_PER_RUN):
        source_text_run.acquire_text_of_paper(paper_id)
    source_text_run.wait_out_short_provider_pauses(
        timedelta(seconds=collection_settings.source_text_pause_wait_seconds)
    )
    run_counts = source_text_run.counts
    run_counts.waiting_for_a_provider = len(source_text_run.papers_waiting_for_a_provider)
    if run_counts.extractor_unavailable is None:  # otherwise it was just found unusable, and is not tried again
        _extract_pending_texts(context, source_text_settings, run_counts)
    cache_summary = prune_replaceable_downloads(
        context.connection, source_text_settings.source_cache_dir, collection_settings
    )
    released_without_text = dict(source_text_run.released_without_text)
    return SourceTextRunResult(
        [
            run_counts.describe(source_text_run.downloads_remaining),
            *filter(None, [run_counts.describe_extractor_unavailable()]),
            *describe_readings_released_without_text(released_without_text),
            cache_summary.describe(),
        ],
        released_without_text,
        frozenset(source_text_run.papers_waiting_for_a_provider + source_text_run.papers_waiting_for_budget),
    )


def describe_readings_released_without_text(released_without_text: dict[str, int]) -> list[str]:
    return [
        f"{count_noun(count, 'reading')} released to be read from the abstract: {reason}"
        for reason, count in sorted(released_without_text.items())
    ]


@dataclass
class _SourceTextRun:
    """The state of one source-text stage: the download budget left, the provider routes (provider, operation) that
    are paused or out of request budget for now, and the papers waiting for one of them."""

    context: CollectionContext
    settings: SourceTextSettings
    local_folder: LocalSourceFolder
    allow_network: bool
    extractor_can_run: bool
    extractor_problem: str
    downloads_remaining: int
    counts: SourceTextRunCounts = field(default_factory=SourceTextRunCounts)
    unavailable_routes: set[tuple[str, str]] = field(default_factory=set)  # (provider, operation)
    papers_waiting_for_a_provider: list[str] = field(default_factory=list)  # in queue order
    papers_waiting_for_budget: list[str] = field(default_factory=list)
    arxiv_versions_looked_up: set[str] = field(default_factory=set)  # one lookup per paper and run
    failed_arxiv_version_lookups: dict[str, str] = field(default_factory=dict)  # paper id -> the error, this run
    released_without_text: Counter[str] = field(default_factory=Counter)  # reason -> readings
    downloads_blocked_by_unusable_extractor: bool = False  # set once a waiting file showed the extractor cannot run
    report_progress: Callable[[str], None] = field(default=lambda line: None)  # said before a long wait

    def acquire_text_of_paper(self, paper_id: str) -> None:
        if not _is_due_for_another_attempt(self.context, paper_id):
            return
        edition_rows = list_editions_in_text_preference_order(self.context.connection, paper_id)
        if not edition_rows:
            return
        if not self.extractor_can_run:  # nothing could be extracted: no file is fetched or copied for it
            self.released_without_text[self.extractor_problem] += 1
            return
        if _try_local_file(self.context, self.settings, self.local_folder, paper_id, edition_rows):
            self.counts.from_local_files += 1
            return
        if not self.allow_network:
            return
        if self.context.collection_settings.daily_source_text_budget == 0:
            self.released_without_text[DOWNLOADS_SWITCHED_OFF_REASON] += 1
            return
        if not _has_a_network_text_route(self.context, paper_id, edition_rows):
            self.released_without_text["no provider offers its full text"] += 1
            return
        if self.downloads_blocked_by_unusable_extractor:  # held, like a paper waiting for a paused provider
            self.papers_waiting_for_budget.append(paper_id)
            return
        if self.downloads_remaining == 0:
            self.counts.waiting_for_download_budget += 1
            self.papers_waiting_for_budget.append(paper_id)
            return
        if not self._add_arxiv_version_if_known(paper_id, edition_rows):
            self.papers_waiting_for_a_provider.append(paper_id)  # arXiv is paused: its free PDF is worth the wait
            return
        edition_rows = list_editions_in_text_preference_order(self.context.connection, paper_id)
        download_outcome = _try_downloads(
            self.context,
            edition_rows,
            self.unavailable_routes,
            earlier_failures=[self.failed_arxiv_version_lookups[paper_id]]
            if paper_id in self.failed_arxiv_version_lookups
            else [],
        )
        if download_outcome == "downloaded":
            self.downloads_remaining -= 1
            self.counts.downloaded += 1
        elif download_outcome == "unavailable":
            self.counts.unavailable += 1
        else:
            self.papers_waiting_for_a_provider.append(paper_id)

    def wait_out_short_provider_pauses(self, wait_budget: timedelta) -> None:
        """While papers wait for a paused provider whose pause ends within what is left of `wait_budget`: sleep
        until then and try those papers again."""
        for _round in range(MAXIMUM_WAITING_ROUNDS_PER_RUN):
            if not self.papers_waiting_for_a_provider or self.downloads_remaining == 0:
                return
            resume_at = self._earliest_end_of_a_provider_pause()
            if resume_at is None:
                return  # out of request budget rather than paused: nothing to wait for in this run
            wait_seconds = max(0.0, (resume_at - utc_now()).total_seconds()) + 1.0
            if wait_seconds > wait_budget.total_seconds():
                return
            self.report_progress(
                f"Source text: waiting {wait_seconds:.0f} s for a paused provider to resume "
                f"({count_noun(len(self.papers_waiting_for_a_provider), 'paper')} waiting for it) ..."
            )
            wait_for_provider_pause(wait_seconds)
            wait_budget -= timedelta(seconds=wait_seconds)
            self.counts.seconds_waited_for_providers += wait_seconds
            self.unavailable_routes.clear()
            papers_to_retry, self.papers_waiting_for_a_provider = self.papers_waiting_for_a_provider, []
            for paper_id in papers_to_retry:
                self.acquire_text_of_paper(paper_id)

    def _earliest_end_of_a_provider_pause(self) -> datetime | None:
        """When the first route a waiting paper was stopped at can be asked again: the earliest end of the pauses of
        those routes (each the later of its provider's and its operation's pause). A route paused only by an operation
        no waiting paper was stopped at does not count. None when no such route is paused (out of request budget)."""
        pause_ends = [
            pause.paused_until
            for provider_name, operation in self.unavailable_routes
            if (pause := load_route_pause(self.context.connection, provider_name, operation, utc_now())) is not None
        ]
        return min(pause_ends, default=None)

    def _add_arxiv_version_if_known(self, paper_id: str, edition_rows: list[EditionToAcquire]) -> bool:
        """For a paper known by an arXiv id but without an arXiv edition, look the arXiv version up (once per run)
        and catalog it when its title matches. False only when arXiv is paused, out of budget or rate limiting right
        now; a lookup that failed otherwise is noted for the paper's record and the other routes are tried."""
        if any(row.edition_key.startswith(f"{ARXIV_SCHEME}:") for row in edition_rows):
            return True
        arxiv_ids = [
            value for scheme, value in load_paper_aliases(self.context.connection, paper_id) if scheme == ARXIV_SCHEME
        ]
        if not arxiv_ids or paper_id in self.arxiv_versions_looked_up:
            return True
        if (ARXIV_PROVIDER_NAME, OPERATION_GET_WORK) in self.unavailable_routes:
            return False
        self.arxiv_versions_looked_up.add(paper_id)
        try:
            if catalog_arxiv_version_of_paper(self.context, paper_id, arxiv_ids[0]):
                self.counts.arxiv_versions_found += 1
        except (ProviderUnavailable, SourceRequestBudgetExhausted) as provider_problem:
            self.unavailable_routes.add((ARXIV_PROVIDER_NAME, OPERATION_GET_WORK))
            if _leaves_the_paper_waiting(provider_problem):
                self.arxiv_versions_looked_up.discard(paper_id)  # try again after the pause
                return False
            self.failed_arxiv_version_lookups[paper_id] = f"arXiv version lookup: {provider_problem}"
        return True


def catalog_arxiv_version_of_paper(context: CollectionContext, paper_id: str, arxiv_id: str) -> bool:
    """Look `arxiv_id` up on arXiv and catalog the record as an edition of `paper_id` when its title matches the
    paper's (an arXiv id that another source linked to the paper may be wrong). True if an arXiv edition was added.
    Provider-wide problems (a pause, a used-up request budget) propagate."""
    try:
        provider_response = context.gateway.get_work(f"{ARXIV_SCHEME}:{arxiv_id}")
        parsed_page = parse_api_search_page(
            provider_response.body_bytes, f"{ARXIV_VERSION_LOOKUP_ROUTE_PREFIX}{paper_id}", start_offset=0
        )
    except (SourceRecordNotFound, SourceAccessDenied, SourceInputError):
        return False
    paper_title = load_paper(context.connection, paper_id).title
    matching_records = [
        record for record in parsed_page.records if provider_title_matches_entry(record.title, paper_title)
    ]
    if not matching_records:
        return False
    ingest_records_with_checkpoints(
        context.connection,
        matching_records[:1],
        admission_limit=None,
        active_seed_paper_ids=context.active_seed_paper_ids,
        admission_filter=context.admission_filter,
        max_attempts_per_job=context.max_attempts_per_job,
    )
    return any(
        row.edition_key.startswith(f"{ARXIV_SCHEME}:")
        for row in list_editions_in_text_preference_order(context.connection, paper_id)
    )


# --------------------------------------------------------------------------------------------------------------------
# Which papers, which editions, and whether it is time to try again
# --------------------------------------------------------------------------------------------------------------------


def count_network_downloads_today(connection: sqlite3.Connection, context: CollectionContext) -> int:
    day_start = format_utc_timestamp(context.started_at.replace(hour=0, minute=0, second=0, microsecond=0))
    return count_network_downloads_since(connection, day_start)


def _has_a_network_text_route(context: CollectionContext, paper_id: str, edition_rows: list[EditionToAcquire]) -> bool:
    """An edition a download route serves (with the key it needs, if any), or an arXiv id whose version can be looked
    up."""
    for row in edition_rows:
        scheme = row.edition_key.partition(":")[0]
        if scheme in NETWORK_TEXT_ROUTE_BY_SCHEME and context.gateway.can_fetch_text_from(
            NETWORK_TEXT_ROUTE_BY_SCHEME[scheme][1]
        ):
            return True
    return any(scheme == ARXIV_SCHEME for scheme, _value in load_paper_aliases(context.connection, paper_id))


def _is_due_for_another_attempt(context: CollectionContext, paper_id: str) -> bool:
    history = load_unsuccessful_source_text_attempts(context.connection, paper_id)
    if history is None:
        return True
    if history.attempts >= MAXIMUM_ACQUISITION_ATTEMPTS:
        return False
    return context.started_at - parse_utc_timestamp(history.last_attempt_at) >= RETRY_UNAVAILABLE_AFTER


# --------------------------------------------------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------------------------------------------------


def _try_local_file(
    context: CollectionContext,
    settings: SourceTextSettings,
    local_folder: LocalSourceFolder,
    paper_id: str,
    edition_rows: list[EditionToAcquire],
) -> bool:
    if local_folder.is_empty:
        return False
    candidates = [(edition_row, file_stems_for_edition(edition_row.edition_key)) for edition_row in edition_rows]
    candidates.append((edition_rows[0], file_stems_for_paper(load_paper_aliases(context.connection, paper_id))))
    maximum_bytes = settings.extractor.max_input_megabytes * BYTES_PER_MEGABYTE
    for edition_row, file_stems in candidates:
        local_source_file = local_folder.find(file_stems)
        if local_source_file is None:
            continue
        try:
            file_bytes = read_local_source_bytes(local_source_file, maximum_bytes)
        except (OSError, ValueError) as unusable_file:
            _record_not_acquired(
                context, edition_row, "failed", f"local file {local_source_file.file_path.name} {unusable_file}"
            )
            continue
        cached_file = store_source_bytes(
            settings.source_cache_dir, edition_row.edition_id, file_bytes, local_source_file.content_type
        )
        _record_acquired(context, edition_row, cached_file, TEXT_ROUTE_LOCAL_FILE, downloaded_from_network=False)
        return True
    return False


def _try_downloads(
    context: CollectionContext,
    edition_rows: list[EditionToAcquire],
    unavailable_routes: set[tuple[str, str]],
    *,
    earlier_failures: list[str],
) -> str:
    """'downloaded', 'unavailable' (every route answered no or failed; one attempt is recorded), or 'temporary' (a
    route is paused, out of budget or rate limiting: try again later, nothing is recorded).
    `earlier_failures`: requests for the paper that failed before (its arXiv version lookup), for the record."""
    reasons: list[str] = list(earlier_failures)
    had_temporary_problem = False
    for edition_row in edition_rows:
        scheme = edition_row.edition_key.partition(":")[0]
        if scheme not in NETWORK_TEXT_ROUTE_BY_SCHEME:
            continue
        text_route, provider_name = NETWORK_TEXT_ROUTE_BY_SCHEME[scheme]
        if (provider_name, OPERATION_GET_TEXT) in unavailable_routes:
            had_temporary_problem = True
            continue
        try:
            cached_file = context.gateway.get_text(edition_row.edition_id)
        except (SourceRequestBudgetExhausted, ProviderUnavailable) as provider_problem:
            unavailable_routes.add((provider_name, OPERATION_GET_TEXT))
            had_temporary_problem = had_temporary_problem or _leaves_the_paper_waiting(provider_problem)
            reasons.append(f"{text_route}: {provider_problem}")
            continue
        except (SourceRecordNotFound, SourceAccessDenied, SourceInputError) as refusal:
            reasons.append(f"{text_route}: {refusal}")
            continue
        _record_acquired(context, edition_row, cached_file, text_route, downloaded_from_network=True)
        return "downloaded"
    if had_temporary_problem:
        return "temporary"
    _record_not_acquired(
        context,
        edition_rows[0],
        "unavailable",
        "; ".join(reasons) or "no permitted text route for this paper's editions",
    )
    return "unavailable"


def _leaves_the_paper_waiting(problem: ProviderUnavailable | SourceRequestBudgetExhausted) -> bool:
    """Nothing was sent for the paper (a pause, a used-up budget), or the provider said "later" (a rate limit or a
    passing outage the one retry did not cure): the paper waits for the provider and no attempt is recorded."""
    return nothing_was_sent(problem) or (isinstance(problem, ProviderUnavailable) and problem.refusal_may_pass)


# --------------------------------------------------------------------------------------------------------------------
# Extraction in the sandbox
# --------------------------------------------------------------------------------------------------------------------


def _extract_pending_texts(
    context: CollectionContext, settings: SourceTextSettings, run_counts: SourceTextRunCounts
) -> None:
    """Extract the files waiting for it, and those that failed under another image than the configured one. The first
    `ExtractorUnavailable` ends extraction for this run: the remaining files would fail the same way."""
    extractor_settings = settings.extractor
    extractor_is_ready = describe_extractor_readiness(extractor_settings).ready
    pending_rows = list_pending_extractions(
        context.connection, MAXIMUM_EXTRACTIONS_PER_RUN, configured_image=extractor_settings.image
    )
    for row_index, text_row in enumerate(pending_rows):
        if not extractor_is_ready:
            if text_row.extraction_status != "failed":  # a failed file keeps its error until an image can run
                _update_extraction(context, text_row.edition_id, extraction_status="not_configured")
            run_counts.extraction_not_configured += 1
            continue
        source_file_path = (
            cached_edition_directory(settings.source_cache_dir, text_row.edition_id) / text_row.source_file_name
        )
        try:
            extracted = extract_text_in_sandbox(settings.source_cache_dir, source_file_path, extractor_settings)
        except ExtractorUnavailable as setup_problem:
            if text_row.extraction_status != "failed":
                _update_extraction(
                    context,
                    text_row.edition_id,
                    extraction_status="not_configured",
                    last_error=str(setup_problem)[:MAXIMUM_STORED_ERROR_CHARACTERS],
                )
            run_counts.extractor_unavailable = f"{setup_problem} (to check: {setup_problem.operator_hint})"
            run_counts.extraction_waiting_for_extractor = len(pending_rows) - row_index
            break
        except (ExtractionError, SourceAccessDenied) as extraction_problem:
            _update_extraction(
                context,
                text_row.edition_id,
                extraction_status="failed",
                last_error=str(extraction_problem)[:MAXIMUM_STORED_ERROR_CHARACTERS],
                extractor_image=extractor_settings.image,  # tried again only under another image
            )
            run_counts.extraction_failed += 1
            continue
        text_path = store_extracted_text(
            settings.source_cache_dir, text_row.edition_id, text_row.source_sha256, extracted.text
        )
        _update_extraction(
            context,
            text_row.edition_id,
            extraction_status="extracted",
            extracted_text_file_name=text_path.name,
            extracted_text_sha256=hashlib.sha256(extracted.text.encode("utf-8")).hexdigest(),
            normalized_text_sha256=fingerprint_extracted_reading_text(extracted.text),
            extracted_text_characters=len(extracted.text.strip()),
            extractor_image=extracted.extractor_image,
            last_error=None,
        )
        run_counts.extracted += 1
        if _switch_reading_to_full_text(context, text_row.paper_id):
            run_counts.readings_switched_to_full_text += 1


def _switch_reading_to_full_text(context: CollectionContext, paper_id: str) -> bool:
    """Queue the full-text reading of a promoted paper (its queued abstract reading is retired): newly
    available full text is a new input. Returns True if a job was added."""
    with write_transaction(context.connection):
        return queue_new_reading_for_promoted_paper_in_transaction(
            context.connection,
            paper_id,
            active_seed_paper_ids=context.active_seed_paper_ids,
            max_attempts=context.max_attempts_per_job,
        )


# --------------------------------------------------------------------------------------------------------------------
# Rows
# --------------------------------------------------------------------------------------------------------------------


def _record_acquired(
    context: CollectionContext,
    edition_row: EditionToAcquire,
    cached_file: CachedSourceFile,
    text_route: str,
    *,
    downloaded_from_network: bool,
) -> None:
    with write_transaction(context.connection):
        record_source_text_acquired(
            context.connection,
            AcquiredSourceFile(
                edition_id=edition_row.edition_id,
                paper_id=edition_row.paper_id,
                file_name=cached_file.file_path.name,
                content_sha256=cached_file.content_sha256,
                content_type=cached_file.content_type,
                byte_count=cached_file.byte_count,
            ),
            text_route=text_route,
            downloaded_from_network=downloaded_from_network,
            recorded_at=context.started_at_timestamp,
        )


def _record_not_acquired(
    context: CollectionContext, edition_row: EditionToAcquire, acquisition_status: str, reason: str
) -> None:
    with write_transaction(context.connection):
        record_source_text_not_acquired(
            context.connection,
            edition_row.edition_id,
            edition_row.paper_id,
            acquisition_status,
            reason[:MAXIMUM_STORED_ERROR_CHARACTERS],
            recorded_at=context.started_at_timestamp,
        )


def _update_extraction(context: CollectionContext, edition_id: str, **column_values: object) -> None:
    with write_transaction(context.connection):
        update_edition_extraction(
            context.connection, edition_id, updated_at=context.started_at_timestamp, **column_values
        )
