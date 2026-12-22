"""Collect current papers and run a finite historical search.

Check from the plan: replay a feed, a mid-page failure, a week of downtime, a late-indexed work, a revision, and a
historical search that reaches its cap. Check the recovered ids, preserved cursors, and date labels.
Also covered: every provider record becomes a candidate up to the per-run safety limit, source text from a local file
and from a capped download with sandboxed extraction, withdrawals (excluded, then corrected in the next report), and
that only approved public terms leave the machine.

No real network: arXiv and OpenAlex are tests/fake_paper_providers.py behind httpx.MockTransport, DNS is faked, and
the clock is controlled.
"""

from __future__ import annotations

import argparse
import itertools
import re
import sys
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import pytest
from conftest import RECORDED_PAPER_FIXTURE, build_in_process_app, topic_id_by_key
from fake_paper_providers import (
    PUBLIC_ADDRESS,
    FakeArxivPaper,
    FakeOpenAlexWork,
    FakePaperProviders,
    FeedItem,
    build_api_page_xml,
    openalex_work_json,
    search_windows_sent,
)

from paperwatch.app.context import AppContext, provider_gateway_settings
from paperwatch.app.worker.work_cycle import run_single_work_cycle
from paperwatch.config.sections.collection import CollectionSettings
from paperwatch.core import clock
from paperwatch.core.errors import SourceAccessDenied
from paperwatch.core.paper_records import CollectedPaperRecord
from paperwatch.core.publication_dates import ReleaseClass, classify_release, describe_date_precision
from paperwatch.interfaces.cli.commands.collect_command import run_collect_command
from paperwatch.interfaces.cli.commands.report_command import run_report_command
from paperwatch.pipeline.collection_context import CollectionContext
from paperwatch.pipeline.discovery import current_releases
from paperwatch.pipeline.discovery.historical_search import (
    historical_queries_for_topic,
    history_plan_key,
    plan_windows,
    recency_schedule_settings,
)
from paperwatch.pipeline.discovery.recency_schedule import (
    RecencyScheduleSettings,
    build_recency_weighted_windows,
    exponential_boundary_ages,
)
from paperwatch.pipeline.fulltext import source_text
from paperwatch.pipeline.page_ingestion import ingest_records_with_checkpoints
from paperwatch.providers.arxiv_atom import arxiv_id_submission_month, parse_api_search_page
from paperwatch.providers.collector_credentials import CollectorCredentials
from paperwatch.providers.openalex_works import parse_works_page
from paperwatch.providers.provider_gateway import ProviderGateway
from paperwatch.providers.provider_pauses import provider_operation_service_name
from paperwatch.providers.provider_rules import load_provider_access_rules, packaged_provider_rules_path
from paperwatch.providers.public_query_catalog import build_public_query_catalog
from paperwatch.roles.fake_answers import build_fake_model_client
from paperwatch.storage.catalog import load_discovery_routes, load_paper, record_collected_paper
from paperwatch.storage.database import write_transaction
from paperwatch.storage.dispatch_order import JobPriorityClass
from paperwatch.storage.service_health import record_service_pause_until
from paperwatch.storage.source_checkpoints import (
    load_existing_source_checkpoint,
    load_source_checkpoint,
    load_source_checkpoints_with_prefix,
    save_source_checkpoint,
)
from paperwatch.topics.research_profile import load_active_seed_library_paper_ids
from paperwatch.topics.topic_operations import TopicContent, add_operator_phrase, replace_topic, retire_phrase

pytestmark = pytest.mark.usefixtures("every_topic_in_fallback")  # one collect promotes at once

PHRASE = "runtime assurance"
PRIVATE_QUESTION = "PRIVATE-QUESTION: Can a runtime monitor reject a joint robot plan before it blocks a human exit?"
TOPICS = f"""
[[topics]]
id = "team-safety"
question = "{PRIVATE_QUESTION}"
public_queries = ["{PHRASE}"]
arxiv_categories = ["cs.RO"]
"""
SEEDS_ONLY_STYLE_TOPICS = """
[[topics]]
id = "category-watch"
arxiv_categories = ["cs.RO"]
"""
START_OF_TEST_WEEK = datetime(2026, 11, 16, 11, 0, tzinfo=UTC)  # a Monday


# --------------------------------------------------------------------------------------------------------------------
# Fixtures and helpers
# --------------------------------------------------------------------------------------------------------------------


class ControlledClock:
    def __init__(self, moment: datetime) -> None:
        self.moment = moment

    def __call__(self) -> datetime:
        return self.moment

    def advance(self, **time_delta) -> None:
        self.moment += timedelta(**time_delta)


@pytest.fixture
def test_clock(monkeypatch) -> ControlledClock:
    """Replace utc_now everywhere it was imported, so stored timestamps, windows, pauses, and budgets agree."""
    controlled_clock = ControlledClock(START_OF_TEST_WEEK)
    original_utc_now = clock.utc_now
    for module in list(sys.modules.values()):
        if (
            getattr(module, "__name__", "").startswith("paperwatch")
            and getattr(module, "utc_now", None) is original_utc_now
        ):
            monkeypatch.setattr(module, "utc_now", controlled_clock)
    return controlled_clock


@pytest.fixture
def providers(test_clock) -> FakePaperProviders:
    return FakePaperProviders(current_time=test_clock)


def open_app(tmp_path, topics_toml: str = TOPICS, *, extractor_ready: bool = False, **config_values):
    if extractor_ready:
        config_values = {**ready_extractor_settings(tmp_path), **config_values}
    replacements = {f"{key} = {default}": f"{key} = {value}" for key, (default, value) in config_values.items()}
    return build_in_process_app(tmp_path / "home", topics_toml=topics_toml, config_replacements=replacements)


@pytest.fixture
def app(tmp_path, test_clock):
    test_app = open_app(tmp_path)
    yield test_app
    test_app.close()


def ready_extractor_settings(tmp_path) -> dict[str, tuple[str, str]]:
    """A stub container runtime that 'extracts' a fixed text, and an image digest: the extractor can run."""
    stub_directory = tmp_path / "stub"
    stub_directory.mkdir(parents=True, exist_ok=True)
    stub_runtime = stub_directory / "fake-podman"
    stub_runtime.write_text("#!/bin/sh\nprintf 'extracted page one\\fpage two'\n")
    stub_runtime.chmod(0o755)
    return {"container_runtime": ('"podman"', f'"{stub_runtime}"'), "image": ('""', f'"{"ab" * 32}"')}


@pytest.fixture
def app_with_extractor(tmp_path, test_clock):
    """An app whose PDF extractor can run, so readings wait for text that is on its way."""
    test_app = open_app(tmp_path, extractor_ready=True)
    yield test_app
    test_app.close()


def make_gateway(
    app, providers: FakePaperProviders, page_size: int = 2, credentials: CollectorCredentials | None = None
) -> ProviderGateway:
    rules_text = (
        packaged_provider_rules_path().read_text().replace("search_page_size = 100", f"search_page_size = {page_size}")
    )
    return ProviderGateway(
        app.connection,
        provider_gateway_settings(app.config, app.load_active_topics()),
        credentials=credentials or CollectorCredentials(),
        http_transport=providers.transport,
        provider_rules=load_provider_access_rules(rules_text),
        address_resolver=lambda host, port: [PUBLIC_ADDRESS],
        sleep_function=lambda seconds: None,
    )


def collect(app, providers: FakePaperProviders, *, page_size: int = 2, credentials=None, **arguments) -> None:
    gateway = make_gateway(app, providers, page_size, credentials)
    namespace = argparse.Namespace(
        fixture_paths=arguments.get("fixture_paths"), skip_searches=arguments.get("skip_searches", False)
    )
    assert run_collect_command(app, namespace, build_gateway=lambda: gateway) == 0


def paper_by_arxiv_id(app, arxiv_id: str):
    alias_row = app.connection.execute(
        "SELECT paper_id FROM paper_aliases WHERE provider = 'arxiv' AND provider_paper_id = ?", (arxiv_id,)
    ).fetchone()
    return load_paper(app.connection, alias_row["paper_id"]) if alias_row else None


def discovery_row(app, paper_id: str, route: str):
    return app.connection.execute(
        "SELECT * FROM paper_discoveries WHERE paper_id = ? AND route = ?", (paper_id, route)
    ).fetchone()


def synthetic_paper(arxiv_id: str, submitted_on: date, *, phrase: bool = False, **fields) -> FakeArxivPaper:
    topic_words = f" It studies {PHRASE} for robot teams." if phrase else ""
    return FakeArxivPaper(
        arxiv_id=arxiv_id,
        title=f"Synthetic paper {arxiv_id}",
        abstract=f"SYNTHETIC abstract of {arxiv_id}.{topic_words}",
        submitted_on=submitted_on,
        **fields,
    )


# --------------------------------------------------------------------------------------------------------------------
# Replay a feed; a revision; date labels
# --------------------------------------------------------------------------------------------------------------------


def test_feed_replay_labels_new_cross_and_revised_items_and_an_unchanged_feed_costs_one_304(app, providers):
    brand_new = synthetic_paper("2611.00001", date(2026, 11, 13))
    cross_listed = synthetic_paper("2611.00002", date(2026, 11, 13), categories=("cs.SE", "cs.RO"))
    revised_old_paper = synthetic_paper("1806.01234", date(2018, 6, 15), version_number=3)
    providers.feeds["cs.RO"] = (
        date(2026, 11, 16),
        [FeedItem(brand_new, "new"), FeedItem(cross_listed, "cross"), FeedItem(revised_old_paper, "replace")],
    )
    collect(app, providers)

    feed_route = "arxiv-feed:cs.RO"
    new_row, cross_row, revised_row = (
        paper_by_arxiv_id(app, paper.arxiv_id) for paper in (brand_new, cross_listed, revised_old_paper)
    )
    assert [
        discovery_row(app, row.paper_id, feed_route)["announcement_kind"] for row in (new_row, cross_row, revised_row)
    ] == ["new", "cross_list", "revision"]
    # Date labels: precision is the date's form. A 2018 paper revised today is older literature, not a new release.
    assert (new_row.first_published_date, describe_date_precision(new_row.first_published_date)) == (
        "2026-11-16",
        "day",
    )
    assert (revised_row.first_published_date, describe_date_precision(revised_row.first_published_date)) == (
        "2018-06",
        "month",
    )
    assert revised_row.latest_revision_date == "2026-11-16" and revised_row.source_version == "v3"
    assert revised_row.discovered_at.startswith("2026-11-16")
    priority_by_paper = {
        row["paper_id"]: row["priority"]
        for row in app.connection.execute("SELECT paper_id, priority FROM jobs WHERE kind = 'review_paper'")
    }
    assert priority_by_paper[new_row.paper_id] == JobPriorityClass.NEW_RELEASE
    assert priority_by_paper[revised_row.paper_id] == JobPriorityClass.HISTORICAL_SEARCH

    feed_requests_before = len(providers.requests_to("rss.arxiv.org"))
    advance_shared_clock(providers, hours=6)
    collect(app, providers)  # the feed has not changed: one conditional request, answered 304, nothing re-stored
    assert len(providers.requests_to("rss.arxiv.org")) == feed_requests_before + 1
    assert providers.requests_to("rss.arxiv.org")[-1].headers.get("If-None-Match")
    last_feed_outcome = app.connection.execute(
        "SELECT outcome FROM outbound_requests WHERE operation = 'feed' ORDER BY started_at DESC, rowid DESC LIMIT 1"
    ).fetchone()["outcome"]
    assert last_feed_outcome == "not_modified"
    assert app.connection.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == 3


def test_a_revision_of_a_known_paper_adds_an_edition_and_keeps_the_first_publication(app, providers):
    first_version = synthetic_paper("2611.00001", date(2026, 11, 13))
    providers.feeds["cs.RO"] = (date(2026, 11, 16), [FeedItem(first_version, "new")])
    collect(app, providers)
    review_jobs_before = app.connection.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]

    advance_shared_clock(providers, days=1)
    second_version = synthetic_paper("2611.00001", date(2026, 11, 13), version_number=2)  # same abstract text
    providers.feeds["cs.RO"] = (date(2026, 11, 17), [FeedItem(second_version, "replace")])
    collect(app, providers)

    paper_row = paper_by_arxiv_id(app, "2611.00001")
    editions = app.connection.execute(
        "SELECT edition_key, announcement_kind FROM paper_editions WHERE paper_id = ? "
        "ORDER BY first_seen_at, edition_key",
        (paper_row.paper_id,),
    ).fetchall()
    assert [(row["edition_key"], row["announcement_kind"]) for row in editions] == [
        ("arxiv:2611.00001@v1", "new"),
        ("arxiv:2611.00001@v2", "revision"),
    ]
    assert paper_row.first_published_date == "2026-11-16"  # first publication is never moved by a revision
    assert paper_row.latest_revision_date == "2026-11-17" and paper_row.source_version == "v2"
    assert app.connection.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == 1
    # The revision's text is identical, so no second reading is queued.
    assert app.connection.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == review_jobs_before


def refuse_provider_gateway() -> ProviderGateway:
    """For a context that must never reach a provider."""
    raise AssertionError("this test must not reach the paper providers")


def advance_shared_clock(providers: FakePaperProviders, **time_delta) -> None:
    """Move the shared test clock (the providers hold the same clock object)."""
    shared_clock = providers.current_time
    assert isinstance(shared_clock, ControlledClock)
    shared_clock.advance(**time_delta)


# --------------------------------------------------------------------------------------------------------------------
# A week of downtime; a mid-page failure
# --------------------------------------------------------------------------------------------------------------------


def test_a_week_of_downtime_is_recovered_by_a_dated_api_search(app, providers, test_clock):
    test_clock.moment = datetime(2026, 11, 9, 11, 0, tzinfo=UTC)
    before_downtime = synthetic_paper("2611.00100", date(2026, 11, 6))
    providers.arxiv_papers.append(before_downtime)
    providers.feeds["cs.RO"] = (date(2026, 11, 9), [FeedItem(before_downtime, "new")])
    collect(app, providers)
    assert (
        load_existing_source_checkpoint(app.connection, "arxiv-feed:cs.RO").last_completed_interval_end
        == "2026-11-09T11:00:00Z"
    )

    missed_papers = [synthetic_paper(f"2611.0020{day}", date(2026, 11, 9 + day)) for day in range(5)]
    latest_paper = synthetic_paper("2611.00300", date(2026, 11, 14))
    providers.arxiv_papers += missed_papers + [latest_paper]
    providers.feeds["cs.RO"] = (date(2026, 11, 16), [FeedItem(latest_paper, "new")])  # only the latest announcement
    test_clock.moment = datetime(2026, 11, 16, 11, 0, tzinfo=UTC)  # a week later
    collect(app, providers)

    [recovery_checkpoint] = load_source_checkpoints_with_prefix(app.connection, "arxiv-recovery:")
    assert recovery_checkpoint.search_key == "arxiv-recovery:cs.RO:2026-11-05..2026-11-16"
    assert recovery_checkpoint.coverage_status == "exhausted"
    for missed_paper in missed_papers:
        paper_row = paper_by_arxiv_id(app, missed_paper.arxiv_id)
        assert paper_row is not None, f"{missed_paper.arxiv_id} was not recovered"
        assert paper_row.origin_route == "arxiv-recovery:cs.RO"
        assert paper_row.first_published_date == missed_paper.submitted_on.isoformat()  # API: submission day
    recovery_requests = [
        request
        for request in providers.requests_to("export.arxiv.org", "/api/query")
        if request.url.params["search_query"].startswith("(cat:cs.RO)")
    ]
    assert search_windows_sent(recovery_requests)[0] == "20261105..20261116"


@pytest.fixture
def app_with_more_history_pages(tmp_path, test_clock):
    test_app = open_app(tmp_path, historical_pages_per_topic_per_run=("6", "30"))
    yield test_app
    test_app.close()


def test_a_mid_page_failure_keeps_the_cursor_and_the_next_run_resumes_at_that_page(
    app_with_more_history_pages, providers, test_clock
):
    app = app_with_more_history_pages
    providers.arxiv_papers += [
        synthetic_paper(f"2611.{index:05d}", date(2026, 11, 1) + timedelta(days=index), phrase=True)
        for index in range(1, 7)
    ]
    providers.failures_remaining[("export.arxiv.org", "2")] = 2  # the second page and its one retry fail: HTTP 503
    collect(app, providers)

    band_key = _first_arxiv_band_key(app)
    blocked_checkpoint = load_existing_source_checkpoint(app.connection, band_key)
    assert blocked_checkpoint.coverage_status == "blocked" and blocked_checkpoint.cursor == "2"
    assert "503" in (blocked_checkpoint.stop_reason or "")
    assert len(_arxiv_ids_from_route(app, "history:")) == 2  # page one was stored with its cursor

    test_clock.advance(hours=1)  # past the provider's outage pause
    collect(app, providers)
    starts_for_band = [
        request.url.params["start"]
        for request in providers.requests_to("export.arxiv.org", "/api/query")
        if "runtime assurance" in request.url.params["search_query"]
        and f"[{_newest_window(app).first_date:%Y%m%d}" in request.url.params["search_query"]
    ]
    assert starts_for_band[:3] == ["0", "2", "2"]  # the failed page was retried, not skipped and not restarted
    assert _arxiv_ids_from_route(app, "history:") == {f"2611.{index:05d}" for index in range(1, 7)}
    assert load_existing_source_checkpoint(app.connection, band_key).coverage_status == "exhausted"


def _first_arxiv_band_key(app) -> str:
    query_catalog = build_public_query_catalog(app.load_active_topics())
    arxiv_query_id = next(
        query_id
        for query_id, public_query in query_catalog.items()
        if public_query.provider_name == "arxiv" and public_query.query_kind == "keywords"
    )
    return f"history:{arxiv_query_id}:{_newest_window(app).label}"


def _topic_plan(app, topic_key: str = "team-safety"):
    topic_id = topic_id_by_key(app.connection, topic_key)
    return load_source_checkpoint(
        app.connection,
        history_plan_key(
            topic_id,
            historical_queries_for_topic(topic_id, build_public_query_catalog(app.load_active_topics())),
            recency_schedule_settings(app.config.collection),
        ),
    )


def _newest_window(app):
    return plan_windows(_topic_plan(app))[0]


def _arxiv_ids_from_route(app, route_prefix: str) -> set[str]:
    return {
        row["provider_paper_id"]
        for row in app.connection.execute(
            """SELECT alias.provider_paper_id FROM paper_aliases AS alias JOIN papers ON papers.paper_id = alias.paper_id
           WHERE alias.provider = 'arxiv' AND papers.origin_route LIKE ? || '%'""",
            (route_prefix,),
        )
    }


# --------------------------------------------------------------------------------------------------------------------
# A late-indexed work
# --------------------------------------------------------------------------------------------------------------------


def test_a_late_indexed_openalex_work_is_found_by_the_overlapping_recent_window(app, providers, test_clock, capsys):
    late_work = FakeOpenAlexWork(
        "W4400000777",
        f"Synthetic journal study of {PHRASE}",
        "SYNTHETIC abstract text.",
        publication_date=date(2026, 11, 10),
        visible_from=datetime(2026, 11, 17, 0, 0, tzinfo=UTC),
        doi="10.5555/late.1",
    )
    providers.openalex_works.append(late_work)
    collect(app, providers)  # 11-16: published 11-10 but not indexed yet
    assert _openalex_paper(app, "W4400000777") is None
    assert re.search(
        rf"OpenAlex recent openalex-recent:\S+ \(.*{re.escape(PHRASE)}.*\): \d+ pages?", capsys.readouterr().out
    )

    test_clock.advance(hours=6)  # inside the 12-hour sweep interval: no new OpenAlex window
    openalex_requests_before = len(providers.requests_to("api.openalex.org"))
    collect(app, providers)
    recent_requests = [
        request
        for request in providers.requests_to("api.openalex.org")[openalex_requests_before:]
        if "to_publication_date:2026-11-16" in request.url.params.get("filter", "")
    ]
    assert recent_requests == []

    test_clock.advance(days=1)  # 11-17 17:00: the window re-checks back to 14 days before the last sweep
    collect(app, providers)
    paper_row = _openalex_paper(app, "W4400000777")
    assert paper_row is not None and paper_row.origin_route.startswith(
        f"openalex-recent:{topic_id_by_key(app.connection, 'team-safety')}:openalex:"
    )
    assert paper_row.first_published_date == "2026-11-10"
    assert (
        classify_release(paper_row.first_published_date, datetime(2026, 11, 17, tzinfo=UTC)) == ReleaseClass.NEW_RELEASE
    )
    [recent_checkpoint] = load_source_checkpoints_with_prefix(app.connection, "openalex-recent:")
    assert recent_checkpoint.query_parameters["window_first_date"] == "2026-11-02"  # 11-16 minus 14 days


def _openalex_paper(app, work_id: str):
    alias_row = app.connection.execute(
        "SELECT paper_id FROM paper_aliases WHERE provider = 'openalex' AND provider_paper_id = ?", (work_id,)
    ).fetchone()
    return load_paper(app.connection, alias_row["paper_id"]) if alias_row else None


# --------------------------------------------------------------------------------------------------------------------
# A historical search that reaches its cap; the least-served window goes next
# --------------------------------------------------------------------------------------------------------------------


def test_a_historical_search_reaches_its_cap_and_keeps_its_cursors(tmp_path, providers):
    app = open_app(
        tmp_path, historical_candidates_per_topic=("8000", "5"), historical_pages_per_topic_per_run=("6", "20")
    )
    try:
        for band_start_year in (2025, 2020, 2015):
            providers.arxiv_papers += [
                synthetic_paper(
                    f"{band_start_year % 100:02d}0{month}.{index:05d}", date(band_start_year, month, 1), phrase=True
                )
                for month in (2, 3)
                for index in (1, 2)
            ]
        collect(app, providers)

        plan_checkpoint = _topic_plan(app)
        assert plan_checkpoint.coverage_status == "capped" and plan_checkpoint.candidates_admitted == 5
        assert len(_arxiv_ids_from_route(app, "history:")) == 5  # exactly the cap, even mid-page
        # Least-served first: the newest window is asked first, and every window is visited once before any window
        # is asked again (a page cut short by its fair quota is re-fetched later for its remaining new papers).
        arxiv_windows = search_windows_sent(providers.requests_to("export.arxiv.org", "/api/query"))
        assert arxiv_windows[0].startswith(f"{_newest_window(app).first_date:%Y%m%d}")
        assert len(set(arxiv_windows[:8])) == 8
        unfinished_bands = [
            checkpoint
            for checkpoint in load_source_checkpoints_with_prefix(app.connection, "history:")
            if checkpoint.coverage_status != "exhausted"
        ]
        assert any(checkpoint.cursor for checkpoint in unfinished_bands)  # overflow cursors are persisted

        requests_before = len(providers.sent_requests)
        collect(app, providers)  # the plan is capped: no historical page is fetched again
        later_history_requests = [
            request
            for request in providers.sent_requests[requests_before:]
            if "runtime assurance" in str(request.url) or "runtime+assurance" in str(request.url)
        ]
        assert all(
            "to_publication_date:2026-11-16" in request.url.params.get("filter", "")
            for request in later_history_requests
        )  # only the recent OpenAlex window, if any
    finally:
        app.close()


def test_zero_historical_candidates_switches_the_historical_search_and_gap_searches_off(tmp_path, providers, capsys):
    from paperwatch.pipeline.discovery.historical_search import plan_budget_share
    from paperwatch.pipeline.discovery.research_branches import offer_unused_branches

    app = open_app(tmp_path, historical_candidates_per_topic=("8000", "0"))
    try:
        providers.arxiv_papers.append(synthetic_paper("2002.00001", date(2020, 2, 1), phrase=True))
        collect(app, providers)

        assert "Historical search: off (collection.historical_candidates_per_topic = 0)" in capsys.readouterr().out
        assert load_source_checkpoints_with_prefix(app.connection, "history") == []  # no plan, no window search
        assert paper_by_arxiv_id(app, "2002.00001") is None
        assert plan_budget_share(app.config.collection, plan_count=3) == 0
        topic_id = topic_id_by_key(app.connection, "team-safety")
        assert (
            offer_unused_branches(
                app.connection,
                app.load_active_topics(),
                app.config.collection,
                app.config.references,
                [topic_id],
                START_OF_TEST_WEEK,
                app.config.report_timezone,
            )
            == []
        )
    finally:
        app.close()


def test_a_seeds_only_topic_uses_category_and_year_queries_for_history(tmp_path, providers):
    app = open_app(tmp_path, topics_toml=SEEDS_ONLY_STYLE_TOPICS)
    try:
        providers.arxiv_papers.append(synthetic_paper("1703.00001", date(2017, 3, 1)))
        collect(app, providers)
        history_queries = [
            request.url.params["search_query"] for request in providers.requests_to("export.arxiv.org", "/api/query")
        ]
        assert history_queries and all(query.startswith("(cat:cs.RO) AND submittedDate:[") for query in history_queries)
        assert paper_by_arxiv_id(app, "1703.00001").origin_route.startswith(
            f"history:{topic_id_by_key(app.connection, 'category-watch')}:arxiv:category"
        )
        assert providers.requests_to("api.openalex.org") == []  # a category is not an OpenAlex search term
    finally:
        app.close()


# --------------------------------------------------------------------------------------------------------------------
# Daily budget: current releases first
# --------------------------------------------------------------------------------------------------------------------


def test_every_feed_record_becomes_a_candidate_in_the_provider_s_order(tmp_path, providers):
    """No word filter decides admission: a broad feed's papers that share no word with the topic are candidates
    too, and screening ranks them."""
    two_category_topics = TOPICS.replace('arxiv_categories = ["cs.RO"]', 'arxiv_categories = ["cs.AI", "cs.RO"]')
    app = open_app(tmp_path, topics_toml=two_category_topics)
    try:
        broad_feed = [synthetic_paper(f"2611.0400{index}", date(2026, 11, 13)) for index in range(6)]
        providers.feeds["cs.AI"] = (date(2026, 11, 16), [FeedItem(paper, "new") for paper in broad_feed])
        providers.feeds["cs.RO"] = (
            date(2026, 11, 16),
            [FeedItem(synthetic_paper("2611.04100", date(2026, 11, 13)), "new")],
        )
        collect(app, providers)
        assert len(_arxiv_ids_from_route(app, "arxiv-feed:cs.AI")) == 6
        assert _arxiv_ids_from_route(app, "arxiv-feed:cs.RO") == {"2611.04100"}
        assert load_source_checkpoints_with_prefix(app.connection, "arxiv-recovery:") == []
    finally:
        app.close()


def test_the_safety_limit_cuts_in_provider_order_says_so_and_leaves_the_rest_to_a_recovery_search(
    tmp_path, providers, capsys
):
    app = open_app(tmp_path, candidate_safety_limit_per_run=("20000", "3"))
    try:
        feed_papers = [synthetic_paper(f"2611.0100{index}", date(2026, 11, 13)) for index in range(5)]
        providers.feeds["cs.RO"] = (date(2026, 11, 16), [FeedItem(paper, "new") for paper in feed_papers])
        collect(app, providers)
        # The feed lists the papers in this order; the limit keeps the first three.
        assert _arxiv_ids_from_route(app, "arxiv-feed:") == {"2611.01000", "2611.01001", "2611.01002"}
        assert _arxiv_ids_from_route(app, "history:") == set()  # the run's limit is spent
        feed_checkpoint = load_existing_source_checkpoint(app.connection, "arxiv-feed:cs.RO")
        assert feed_checkpoint.coverage_status == "capped" and feed_checkpoint.cursor is None
        [recovery_checkpoint] = load_source_checkpoints_with_prefix(app.connection, "arxiv-recovery:")
        assert recovery_checkpoint.coverage_status in ("active", "capped")
        run_output = capsys.readouterr().out
        assert "safety limit reached: arxiv-feed:cs.RO left 2 new records unadmitted" in run_output
        assert "candidate_safety_limit_per_run = 3" in run_output

        collect(app, providers)  # a new run has a fresh limit: the recovery search admits the rest
        assert len(_arxiv_ids_from_route(app, "arxiv-")) == 5
    finally:
        app.close()


# --------------------------------------------------------------------------------------------------------------------
# Source text
# --------------------------------------------------------------------------------------------------------------------


def test_source_text_uses_a_local_file_first_then_a_capped_download_then_extracts(tmp_path, providers):
    stub_directory = tmp_path / "stub"
    stub_directory.mkdir()
    stub_runtime = stub_directory / "fake-podman"
    stub_runtime.write_text("#!/bin/sh\nprintf 'extracted page one\\fpage two'\n")
    stub_runtime.chmod(0o755)
    app = open_app(
        tmp_path,
        daily_source_text_budget=("30", "1"),
        container_runtime=('"podman"', f'"{stub_runtime}"'),
        image=('""', f'"{"ab" * 32}"'),
    )
    try:
        local_paper, downloaded_paper, waiting_paper = (
            synthetic_paper(f"2611.0300{index}", date(2026, 11, 13)) for index in range(3)
        )
        providers.feeds["cs.RO"] = (
            date(2026, 11, 16),
            [FeedItem(paper, "new") for paper in (local_paper, downloaded_paper, waiting_paper)],
        )
        (app.config.local_sources_dir / "2611.03000v1.pdf").write_bytes(b"%PDF-1.4 local synthetic copy")
        collect(app, providers)

        text_rows = {
            row["text_route"] or row["acquisition_status"]: row
            for row in app.connection.execute("SELECT * FROM edition_source_texts")
        }
        assert set(text_rows) == {"local_file", "arxiv_pdf"}
        assert text_rows["local_file"]["downloaded_from_network"] == 0
        assert text_rows["arxiv_pdf"]["downloaded_from_network"] == 1
        pdf_requests = providers.requests_to("export.arxiv.org", "/pdf/")
        assert len(pdf_requests) == 1 and pdf_requests[0].url.path in ("/pdf/2611.03001v1", "/pdf/2611.03002v1")
        for text_row in text_rows.values():
            assert text_row["extraction_status"] == "extracted"
            text_path = (
                app.config.source_cache_dir / "sources" / text_row["edition_id"] / text_row["extracted_text_file_name"]
            )
            assert text_path.read_text() == "extracted page one\fpage two"
    finally:
        app.close()


def test_without_a_container_runtime_no_file_is_fetched_and_the_reading_is_released_for_its_abstract(
    tmp_path, providers, capsys
):
    app = open_app(
        tmp_path,
        container_runtime=('"podman"', f'"{tmp_path / "no-such-runtime"}"'),
        image=('""', f'"{"ab" * 32}"'),
    )
    try:
        paper = synthetic_paper("2611.03100", date(2026, 11, 13))
        providers.feeds["cs.RO"] = (date(2026, 11, 16), [FeedItem(paper, "new")])
        (app.config.local_sources_dir / "2611.03100v1.pdf").write_bytes(b"%PDF-1.4 local synthetic copy")
        capsys.readouterr()
        collect(app, providers)
        output = capsys.readouterr().out
        [text_row] = app.connection.execute("SELECT * FROM edition_source_texts").fetchall()
        assert text_row["acquisition_status"] == "unavailable"  # the local file was not copied either
        assert providers.requests_to("export.arxiv.org", "/pdf/") == []
        assert _reading_job_of(app, "2611.03100")["due_at"] <= clock.utc_now_timestamp()
        assert (
            "1 reading released to be read from the abstract: arXiv has no usable HTML version of the paper, and the "
            "PDF extractor cannot run"
        ) in output
        assert "no container runtime" in output and "to fix: install Podman" in output
    finally:
        app.close()


def test_with_a_zero_download_budget_nothing_is_downloaded_but_a_local_file_is_still_used(tmp_path, providers, capsys):
    app = open_app(tmp_path, daily_source_text_budget=("30", "0"), extractor_ready=True)
    try:
        local_paper, other_paper = (synthetic_paper(f"2611.0320{index}", date(2026, 11, 13)) for index in range(2))
        providers.feeds["cs.RO"] = (date(2026, 11, 16), [FeedItem(local_paper, "new"), FeedItem(other_paper, "new")])
        (app.config.local_sources_dir / "2611.03200v1.pdf").write_bytes(b"%PDF-1.4 local synthetic copy")
        capsys.readouterr()
        collect(app, providers)
        output = capsys.readouterr().out
        [text_row] = app.connection.execute("SELECT * FROM edition_source_texts").fetchall()
        assert text_row["text_route"] == "local_file" and text_row["extraction_status"] == "extracted"
        assert providers.requests_to("export.arxiv.org", "/pdf/") == []
        assert _reading_job_of(app, "2611.03201")["due_at"] <= clock.utc_now_timestamp()  # not held for 400 minutes
        assert (
            "1 reading released to be read from the abstract: full-text downloads are switched off "
            "(collection.daily_source_text_budget = 0), and no file for it is in the local sources folder"
        ) in output
        assert "kept for the next run" not in output or "0 kept for the next run" in output
    finally:
        app.close()


def test_a_paper_no_provider_offers_text_for_is_released_at_once_even_when_today_s_budget_is_spent(
    tmp_path, providers, capsys
):
    app = open_app(tmp_path, daily_source_text_budget=("30", "1"), extractor_ready=True)
    try:
        arxiv_papers = [synthetic_paper(f"2611.0330{index}", date(2026, 11, 13)) for index in range(2)]
        providers.feeds["cs.RO"] = (date(2026, 11, 16), [FeedItem(paper, "new") for paper in arxiv_papers])
        providers.openalex_works.append(  # an OpenAlex-only work: without a key no provider serves its text
            FakeOpenAlexWork("W4400000901", "Synthetic guard note", f"SYNTHETIC on {PHRASE}.", date(2026, 11, 10))
        )
        capsys.readouterr()
        collect(app, providers)
        output = capsys.readouterr().out
        openalex_job = app.connection.execute(
            """SELECT jobs.due_at FROM jobs JOIN paper_aliases AS alias ON alias.paper_id = jobs.paper_id
               WHERE alias.provider = 'openalex' AND alias.provider_paper_id = 'W4400000901'
                 AND jobs.kind = 'review_paper'"""
        ).fetchone()
        assert openalex_job is not None  # promoted for a reading ...
        assert openalex_job["due_at"] <= clock.utc_now_timestamp()  # ... and released at once
        assert "1 reading released to be read from the abstract: no provider offers its full text" in output
        waiting = [_reading_job_of(app, paper.arxiv_id)["due_at"] > clock.utc_now_timestamp() for paper in arxiv_papers]
        assert waiting.count(True) == 1  # the arXiv paper over today's budget still waits for tomorrow's
    finally:
        app.close()


def _reading_job_of(app, arxiv_id: str):
    paper_id = paper_by_arxiv_id(app, arxiv_id).paper_id
    return app.connection.execute(
        "SELECT * FROM jobs WHERE paper_id = ? AND kind = 'review_paper'", (paper_id,)
    ).fetchone()


def test_a_run_whose_extractor_cannot_run_downloads_no_pdf_for_files_that_would_only_wait(
    tmp_path, providers, test_clock, capsys
):
    app = open_app(tmp_path, extractor_ready=True)
    try:
        stub_runtime = tmp_path / "stub" / "fake-podman"
        stub_runtime.write_text("#!/bin/sh\necho 'Error: image not known' >&2\nexit 125\n")
        first_paper, second_paper = (synthetic_paper(f"2611.0880{index}", date(2026, 11, 13)) for index in range(2))
        providers.feeds["cs.RO"] = (date(2026, 11, 16), [FeedItem(first_paper, "new")])
        collect(app, providers)  # nothing waits yet: the PDF is downloaded, and then cannot be extracted
        assert len(providers.requests_to("export.arxiv.org", "/pdf/")) == 1

        test_clock.advance(hours=6)
        providers.feeds["cs.RO"] = (date(2026, 11, 16), [FeedItem(first_paper, "new"), FeedItem(second_paper, "new")])
        capsys.readouterr()
        collect(app, providers)
        output = capsys.readouterr().out
        assert len(providers.requests_to("export.arxiv.org", "/pdf/")) == 1  # the second paper's PDF was not fetched
        assert "Extractor: NOT usable" in output and "no PDF was downloaded in this run" in output
    finally:
        app.close()


def test_a_paused_provider_keeps_the_reading_held_until_a_later_run_brings_the_pdf(
    app_with_extractor, providers, test_clock
):
    """Papers whose provider (arXiv, the OpenAlex PDF host) is paused for a few minutes during the source-text stage are
    read from their abstracts, and their PDFs come in the next run."""
    providers.feeds["cs.RO"] = (
        date(2026, 11, 16),
        [FeedItem(synthetic_paper("2611.06000", date(2026, 11, 13)), "new")],
    )
    providers.statuses_before_success[("export.arxiv.org", "/pdf/")] = [429, 429]  # refused, and on the retry
    collect(app_with_extractor, providers)
    held_job = _reading_job_of(app_with_extractor, "2611.06000")
    assert held_job["status"] == "queued" and held_job["due_at"] > clock.utc_now_timestamp()  # not read yet
    [text_row] = app_with_extractor.connection.execute("SELECT * FROM edition_source_texts").fetchall()
    assert (text_row["acquisition_status"], text_row["text_route"]) == ("unavailable", "arxiv_html")  # not the PDF

    test_clock.advance(hours=6)
    collect(app_with_extractor, providers)  # the next run fetches the PDF and lets the worker read the paper
    [text_row] = app_with_extractor.connection.execute("SELECT * FROM edition_source_texts").fetchall()
    assert text_row["acquisition_status"] == "acquired" and text_row["text_route"] == "arxiv_pdf"
    assert _reading_job_of(app_with_extractor, "2611.06000")["due_at"] <= clock.utc_now_timestamp()


def test_the_source_text_stage_waits_out_a_short_provider_pause(app_with_extractor, providers, test_clock, monkeypatch):
    monkeypatch.setattr(source_text, "wait_for_provider_pause", lambda seconds: test_clock.advance(seconds=seconds))
    providers.feeds["cs.RO"] = (
        date(2026, 11, 16),
        [FeedItem(synthetic_paper("2611.06100", date(2026, 11, 13)), "new")],
    )
    providers.statuses_before_success[("export.arxiv.org", "/pdf/")] = [429, 429]  # pauses arXiv's PDF downloads
    collect(app_with_extractor, providers)
    [text_row] = app_with_extractor.connection.execute("SELECT * FROM edition_source_texts").fetchall()
    assert text_row["acquisition_status"] == "acquired"  # in the same run, after the 5-minute pause
    assert _reading_job_of(app_with_extractor, "2611.06100")["due_at"] <= clock.utc_now_timestamp()


def test_the_source_text_stage_waits_for_the_pause_of_the_route_its_papers_need(
    app_with_extractor, providers, test_clock, monkeypatch
):
    """arXiv's single-work lookup is paused for hours, its PDF downloads for minutes. The papers waiting have arXiv
    editions and need only the downloads, so the stage waits out the short pause, not the long one."""
    waits: list[float] = []

    def wait(seconds: float) -> None:
        waits.append(seconds)
        test_clock.advance(seconds=seconds)

    monkeypatch.setattr(source_text, "wait_for_provider_pause", wait)
    with write_transaction(app_with_extractor.connection):
        record_service_pause_until(
            app_with_extractor.connection,
            provider_operation_service_name("arxiv", "get_work"),
            test_clock() + timedelta(hours=6),
            "synthetic: single-work lookups refused",
        )
    providers.feeds["cs.RO"] = (
        date(2026, 11, 16),
        [FeedItem(synthetic_paper("2611.06150", date(2026, 11, 13)), "new")],
    )
    providers.statuses_before_success[("export.arxiv.org", "/pdf/")] = [429, 429]  # pauses PDF downloads 5 minutes
    collect(app_with_extractor, providers)

    [text_row] = app_with_extractor.connection.execute("SELECT * FROM edition_source_texts").fetchall()
    assert text_row["acquisition_status"] == "acquired"  # in the same run
    assert len(waits) == 1 and waits[0] < 3600


def test_a_reading_waits_for_its_text_at_most_a_day(app_with_extractor, providers, test_clock):
    providers.feeds["cs.RO"] = (
        date(2026, 11, 16),
        [FeedItem(synthetic_paper("2611.06200", date(2026, 11, 13)), "new")],
    )
    providers.statuses_before_success[("export.arxiv.org", "/pdf/")] = [429] * 20
    collect(app_with_extractor, providers)
    assert _reading_job_of(app_with_extractor, "2611.06200")["due_at"] > clock.utc_now_timestamp()
    test_clock.advance(hours=25)
    collect(app_with_extractor, providers)  # the PDF host is still refusing: the abstract is read rather than nothing
    assert _reading_job_of(app_with_extractor, "2611.06200")["due_at"] <= clock.utc_now_timestamp()


def test_a_paper_whose_pdf_download_always_fails_counts_an_attempt_and_does_not_hold_up_the_others(
    app_with_extractor, providers, test_clock, monkeypatch
):
    """HTTP 500 is never retried and pauses the provider. A paper whose own download fails so is recorded
    `unavailable` (one attempt, read from its abstract) instead of waiting, so it is not asked again in the run and
    the paper waiting behind it gets its PDF once the short pause is waited out."""
    monkeypatch.setattr(source_text, "wait_for_provider_pause", lambda seconds: test_clock.advance(seconds=seconds))
    failing_paper, other_paper = (synthetic_paper(f"2611.0640{index}", date(2026, 11, 13)) for index in range(2))
    providers.feeds["cs.RO"] = (date(2026, 11, 16), [FeedItem(failing_paper, "new"), FeedItem(other_paper, "new")])
    providers.statuses_before_success[("export.arxiv.org", "/pdf/2611.06400")] = [500] * 20
    collect(app_with_extractor, providers)

    assert len(providers.requests_to("export.arxiv.org", "/pdf/2611.06400")) == 1
    failing_row = app_with_extractor.connection.execute(
        "SELECT * FROM edition_source_texts WHERE paper_id = ?",
        (paper_by_arxiv_id(app_with_extractor, "2611.06400").paper_id,),
    ).fetchone()
    assert failing_row["acquisition_status"] == "unavailable" and failing_row["attempts"] == 1
    assert "HTTP 500" in failing_row["last_error"]
    assert _reading_job_of(app_with_extractor, "2611.06400")["due_at"] <= clock.utc_now_timestamp()
    other_row = app_with_extractor.connection.execute(
        "SELECT * FROM edition_source_texts WHERE paper_id = ?",
        (paper_by_arxiv_id(app_with_extractor, "2611.06401").paper_id,),
    ).fetchone()
    assert other_row["acquisition_status"] == "acquired"


def test_a_paper_known_by_an_arxiv_id_gets_its_pdf_from_arxiv(app_with_extractor, providers):
    """A work found through OpenAlex (e.g. a cited work) with an arXiv location: its arXiv version is looked up, and
    the PDF comes from arXiv rather than from the rate-limited OpenAlex PDF host."""
    title = "Synthetic guard study"  # only the OpenAlex abstract has the topic phrase: arXiv's own search misses it
    providers.openalex_works.append(
        FakeOpenAlexWork(
            "W4400000777", title, f"SYNTHETIC abstract on {PHRASE}.", date(2026, 11, 10), arxiv_id="2611.07000"
        )
    )
    providers.arxiv_papers.append(
        FakeArxivPaper("2611.07000", title, "SYNTHETIC abstract.", date(2026, 11, 9), version_number=2)
    )
    collect(app_with_extractor, providers)
    assert [
        request.url.params["id_list"]
        for request in providers.requests_to("export.arxiv.org", "/api/query")
        if "id_list" in request.url.params
    ] == ["2611.07000"]
    [text_row] = app_with_extractor.connection.execute(
        """SELECT text.*, edition.edition_key FROM edition_source_texts AS text
           JOIN paper_editions AS edition ON edition.edition_id = text.edition_id"""
    ).fetchall()
    assert text_row["text_route"] == "arxiv_pdf" and text_row["edition_key"] == "arxiv:2611.07000@v2"
    assert [request.url.path for request in providers.requests_to("export.arxiv.org", "/pdf/")] == ["/pdf/2611.07000v2"]


def test_an_arxiv_version_with_another_title_is_not_taken_for_the_paper(app, providers):
    providers.openalex_works.append(
        FakeOpenAlexWork(
            "W4400000778", "Synthetic guard study", f"SYNTHETIC on {PHRASE}.", date(2026, 11, 10), arxiv_id="2611.07100"
        )
    )
    providers.arxiv_papers.append(FakeArxivPaper("2611.07100", "An unrelated paper", "SYNTHETIC.", date(2026, 11, 9)))
    collect(app, providers)
    edition_keys = [row[0] for row in app.connection.execute("SELECT edition_key FROM paper_editions")]
    assert not any(key.startswith("arxiv:2611.07100") for key in edition_keys)
    assert providers.requests_to("export.arxiv.org", "/pdf/") == []


def test_without_an_extractor_image_no_pdf_is_downloaded_and_the_reading_is_released_at_once(app, providers):
    providers.feeds["cs.RO"] = (
        date(2026, 11, 16),
        [FeedItem(synthetic_paper("2611.04000", date(2026, 11, 13)), "new")],
    )
    collect(app, providers)
    assert providers.requests_to("export.arxiv.org", "/pdf/") == []
    assert _reading_job_of(app, "2611.04000")["due_at"] <= clock.utc_now_timestamp()

    requests_before = len(providers.sent_requests)
    collect(app, providers, skip_searches=True)
    assert len(providers.sent_requests) == requests_before


# --------------------------------------------------------------------------------------------------------------------
# Withdrawals and retractions
# --------------------------------------------------------------------------------------------------------------------


def test_parsers_report_arxiv_withdrawals_and_openalex_retractions():
    withdrawn_paper = synthetic_paper(
        "2611.05000",
        date(2026, 11, 2),
        version_number=2,
        comment="This paper has been withdrawn by the authors due to an error.",
    )
    parsed_page = parse_api_search_page(build_api_page_xml([withdrawn_paper], 1, 0), "test:arxiv", start_offset=0)
    assert parsed_page.records[0].withdrawal_notice == "withdrawn" and parsed_page.next_cursor is None
    import json

    retracted_work = FakeOpenAlexWork(
        "W4400000888",
        "Synthetic retracted study",
        "SYNTHETIC.",
        date(2024, 5, 1),
        is_retracted=True,
        arxiv_id="2405.00001",
    )
    parsed_works = parse_works_page(
        json.dumps({"meta": {"next_cursor": None}, "results": [openalex_work_json(retracted_work)]}).encode(),
        "test:openalex",
    )
    record = parsed_works.records[0]
    assert record.withdrawal_notice == "retracted"
    assert {(link.scheme, link.value) for link in record.linked_identifiers} >= {
        ("arxiv", "https://arxiv.org/abs/2405.00001")
    }
    assert (
        arxiv_id_submission_month("hep-th/9901001") == "1999-01" and arxiv_id_submission_month("0704.0001") == "2007-04"
    )


def test_a_withdrawn_paper_is_never_recommended_and_a_reported_one_gets_a_correction(tmp_path, test_clock):
    # The fake model's ratings stay below the default floor of 65, so this test reports at floor 0.
    app = open_app(tmp_path, minimum_reading_priority=(65, 0))
    collect_fixture_and_review(app)
    test_clock.advance(hours=2)  # past the 07:00 New York cutoff of 2026-11-16
    assert run_report_command(app, argparse.Namespace(report_date="2026-11-16")) == 0
    first_report_path = app.config.daily_reports_dir / "2026-11-16.md"
    first_report_bytes = first_report_path.read_bytes()
    assert b"### 1." in first_report_bytes

    fixture_paper_row = app.connection.execute("SELECT * FROM papers").fetchone()
    ingest_records_with_checkpoints(
        app.connection,
        [
            CollectedPaperRecord(
                provider="fixture",
                provider_paper_id="synthetic-0001",
                title=fixture_paper_row["title"],
                authors=(),
                abstract=None,
                first_published_date=None,
                latest_revision_date=None,
                source_version="v1",
                discovery_route="test:provider-notice",
                withdrawal_notice="withdrawn",
                withdrawal_evidence="This paper has been withdrawn",
            )
        ],
        admission_limit=None,
        active_seed_paper_ids=frozenset(),
        max_attempts_per_job=3,
    )

    test_clock.advance(days=1)
    assert run_report_command(app, argparse.Namespace(report_date="2026-11-17")) == 0
    second_report = (app.config.daily_reports_dir / "2026-11-17.md").read_text()
    assert "## Corrections" in second_report and "recommended on 2026-11-16" in second_report
    assert "withdrawn" in second_report
    assert first_report_path.read_bytes() == first_report_bytes  # the historical file is never altered

    test_clock.advance(days=1)
    assert run_report_command(app, argparse.Namespace(report_date="2026-11-18")) == 0
    assert "## Corrections" not in (app.config.daily_reports_dir / "2026-11-18.md").read_text()  # only once
    app.close()


def test_a_paper_first_seen_with_a_withdrawal_notice_is_not_queued(app):
    page_result = ingest_records_with_checkpoints(
        app.connection,
        [
            CollectedPaperRecord(
                provider="arxiv",
                provider_paper_id="2611.06000v2",
                title="Synthetic withdrawn paper",
                authors=(),
                abstract="SYNTHETIC.",
                first_published_date="2026-11-01",
                latest_revision_date="2026-11-15",
                source_version=None,
                discovery_route="arxiv-feed:cs.RO",
                announcement_kind="revision",
                withdrawal_notice="withdrawn",
            )
        ],
        admission_limit=None,
        active_seed_paper_ids=frozenset(),
        max_attempts_per_job=3,
    )
    assert page_result.new_papers_admitted == 1 and page_result.review_jobs_queued == 0
    assert app.connection.execute("SELECT notice_kind FROM paper_withdrawals").fetchone()["notice_kind"] == "withdrawn"


def collect_fixture_and_review(app) -> None:
    assert (
        run_collect_command(
            app,
            argparse.Namespace(fixture_paths=[RECORDED_PAPER_FIXTURE], skip_searches=False),
            build_gateway=lambda: pytest.fail("a fixture replay must not build a gateway"),
        )
        == 0
    )
    run_single_work_cycle(app, probe_paused_model_now=True)
    assert app.connection.execute("SELECT COUNT(*) FROM reviews").fetchone()[0] == 1


# --------------------------------------------------------------------------------------------------------------------
# What leaves the machine; restart safety of the whole run
# --------------------------------------------------------------------------------------------------------------------


def test_only_approved_public_terms_leave_the_machine_on_every_part5_route(app, providers):
    providers.feeds["cs.RO"] = (
        date(2026, 11, 16),
        [FeedItem(synthetic_paper("2611.07000", date(2026, 11, 13)), "new")],
    )
    collect(app, providers)
    assert {request.url.host for request in providers.sent_requests} >= {
        "rss.arxiv.org",
        "export.arxiv.org",
        "api.openalex.org",
    }
    for request in providers.sent_requests:
        sent_text = str(request.url) + " ".join(f"{name}: {value}" for name, value in request.headers.items())
        assert "PRIVATE-QUESTION" not in sent_text and "exit" not in request.url.params.get("search", "")
        free_text = (
            request.url.params.get("search_query")
            or request.url.params.get("search")
            or request.url.params.get("filter", "").partition("title_and_abstract.search:")[2]
            or None
        )
        if free_text is not None:
            assert PHRASE in free_text or "cat:cs.RO" in free_text, free_text
    logged_queries = " ".join(
        row["query_json"] for row in app.connection.execute("SELECT query_json FROM outbound_requests")
    )
    assert "PRIVATE-QUESTION" not in logged_queries


def test_collect_twice_in_a_row_admits_nothing_new_and_status_shows_coverage(app, providers, capsys):
    from paperwatch.interfaces.cli.commands.status_command import run_status_command

    providers.feeds["cs.RO"] = (
        date(2026, 11, 16),
        [FeedItem(synthetic_paper("2611.08000", date(2026, 11, 13)), "new")],
    )
    providers.arxiv_papers.append(synthetic_paper("2502.08001", date(2025, 2, 1), phrase=True))
    collect(app, providers)
    papers_after_first_run = app.connection.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
    collect(app, providers)
    assert app.connection.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == papers_after_first_run
    capsys.readouterr()
    assert run_status_command(app, argparse.Namespace(show_everything=True)) == 0
    status_output = capsys.readouterr().out
    assert "arXiv feed cs.RO: last complete poll 2026-11-16T11:00:00Z" in status_output
    assert "Historical search team-safety:" in status_output and "window searches:" in status_output
    assert 'OpenAlex recent "runtime assurance" [team-safety]' in status_output
    assert 'OpenAlex late listings "runtime assurance" [team-safety]' in status_output
    assert "Source text:" in status_output and "Collection: 2 new candidates admitted today" in status_output


def test_collection_context_counts_todays_candidates_from_the_catalog(app, providers):
    providers.feeds["cs.RO"] = (
        date(2026, 11, 16),
        [FeedItem(synthetic_paper("2611.09000", date(2026, 11, 13)), "new")],
    )
    collect(app, providers, fixture_paths=None)
    context = CollectionContext.start(
        app.connection,
        app.load_active_topics(),
        app.config.collection,
        max_attempts_per_job=app.config.worker.max_attempts_per_job,
        build_gateway=refuse_provider_gateway,
        report_timezone=app.config.report_timezone,
    )
    assert context.candidate_budget.admitted_today_by_current_releases == 1


def test_without_an_openalex_key_only_first_pages_are_requested_and_nothing_is_paused(app, providers, test_clock):
    providers.openalex_works += [
        FakeOpenAlexWork(
            f"W44000010{index}",
            f"Synthetic {PHRASE} study {index}",
            "SYNTHETIC.",
            publication_date=date(2026, 11, 10 + index),
        )
        for index in range(3)
    ]  # page size 2: a second page exists
    collect(app, providers)
    collect(app, providers)
    openalex_cursors = [
        request.url.params["cursor"]
        for request in providers.requests_to("api.openalex.org")
        if "search.semantic" not in request.url.params  # a semantic search has one page and no cursor
        and request.url.params.get("select") != "id,referenced_works"  # nor has a reference-list request
    ]
    assert openalex_cursors and set(openalex_cursors) == {"*"}  # OpenAlex answers 401 to cursor pages without a key
    [recent_checkpoint] = load_source_checkpoints_with_prefix(app.connection, "openalex-recent:")
    assert recent_checkpoint.coverage_status == "capped" and (recent_checkpoint.stop_reason or "").startswith(
        "first page only"
    )
    assert recent_checkpoint.last_completed_interval_end is not None  # the window counts as swept
    assert (
        app.connection.execute(
            "SELECT COUNT(*) FROM service_state WHERE service = 'provider:openalex' AND paused_until IS NOT NULL"
        ).fetchone()[0]
        == 0
    )

    keyed_gateway = ProviderGateway(
        app.connection,
        provider_gateway_settings(app.config, app.load_active_topics()),
        credentials=CollectorCredentials(values_by_provider={"openalex": {"api_key": "SYNTHETIC-OPENALEX-KEY"}}),
        http_transport=providers.transport,
        provider_rules=load_provider_access_rules(
            packaged_provider_rules_path().read_text().replace("search_page_size = 100", "search_page_size = 2")
        ),
        address_resolver=lambda host, port: [PUBLIC_ADDRESS],
        sleep_function=lambda seconds: None,
    )
    test_clock.advance(days=1)
    assert (
        run_collect_command(
            app, argparse.Namespace(fixture_paths=None, skip_searches=False), build_gateway=lambda: keyed_gateway
        )
        == 0
    )
    assert any(request.url.params.get("cursor") == "page2" for request in providers.requests_to("api.openalex.org"))
    assert {_openalex_paper(app, f"W44000010{index}") is not None for index in range(3)} == {True}


# --------------------------------------------------------------------------------------------------------------------
# Recency-weighted historical windows (exponential toward the present, floor 1940)
# --------------------------------------------------------------------------------------------------------------------

OPENALEX_TEST_KEY = CollectorCredentials(values_by_provider={"openalex": {"api_key": "SYNTHETIC-OPENALEX-KEY"}})


def test_recency_windows_are_contiguous_equal_mass_slices_of_an_exponential():
    plan_date, settings = date(2026, 11, 16), RecencyScheduleSettings()
    windows = build_recency_weighted_windows(plan_date, settings)
    assert len(windows) == 8 and windows[0].last_date == plan_date and windows[-1].first_date == date(1940, 1, 1)
    for newer, older in itertools.pairwise(windows):
        assert older.last_date + timedelta(days=1) == newer.first_date  # no gap, no overlap
    widths = [(window.last_date - window.first_date).days + 1 for window in windows]
    assert widths == sorted(widths) and widths[-1] > 50 * widths[0]  # narrow recent windows, one wide old one
    assert sum(window.weight for window in windows) == pytest.approx(1.0)

    # Each window holds 1/8 of the area under 2^(-age/6) between the plan date and 1940 (checked in closed form).
    span_years = (plan_date - date(1940, 1, 1)).days / 365.2425
    boundary_ages = exponential_boundary_ages(span_years, 6.0, 8)

    def area_up_to(age_years: float) -> float:
        return 1.0 - 2.0 ** (-age_years / 6.0)

    for newer_age, older_age in itertools.pairwise(boundary_ages):
        assert (area_up_to(older_age) - area_up_to(newer_age)) / area_up_to(span_years) == pytest.approx(1 / 8)
    assert boundary_ages[4] == pytest.approx(6.0, abs=0.05)  # half the weight falls within one half-life
    # Old windows take their most-cited papers first; recent ones use relevance.
    assert [str(window.result_order) for window in windows] == ["relevance"] * 4 + ["most_cited"] * 4


def uniform_literature_1940_to_2026(works_per_year: int = 40, first_year: int = 1940) -> list[FakeOpenAlexWork]:
    """A synthetic literature with the SAME number of matching works in every year, so any recency skew in what is
    admitted comes from the schedule, not from the data. Citation counts vary so 'most cited' is well defined."""
    works = []
    for year in range(first_year, 2027):
        for index in range(works_per_year):
            work_number = (year - 1900) * 100 + index
            works.append(
                FakeOpenAlexWork(
                    f"W5{work_number:07d}",
                    f"Synthetic {PHRASE} work {year}-{index}",
                    "SYNTHETIC.",
                    publication_date=date(year, 1 + index % 12, 1 + index % 28),
                    cited_by_count=(work_number * 37) % 997,
                )
            )
    return works


def admitted_publication_dates_by_window(app) -> list[list[str]]:
    plan = _topic_plan(app)
    history_rows = app.connection.execute(
        "SELECT first_published_date FROM papers WHERE origin_route LIKE 'history:%'"
    ).fetchall()
    return [
        [
            row["first_published_date"]
            for row in history_rows
            if window.first_date.isoformat() <= row["first_published_date"] <= window.last_date.isoformat()
        ]
        for window in plan_windows(plan)
    ]


def test_historical_candidates_decay_exponentially_with_age_and_old_picks_are_the_most_cited(tmp_path, providers):
    app = open_app(
        tmp_path, historical_candidates_per_topic=("8000", "160"), historical_pages_per_topic_per_run=("6", "200")
    )
    try:
        providers.openalex_works += uniform_literature_1940_to_2026()
        # Pages of 50 are larger than a window's share (20): the fair quota must stop the newest windows from
        # taking the whole budget (a real page holds 100 records).
        collect(app, providers, page_size=50, credentials=OPENALEX_TEST_KEY)

        windows = plan_windows(_topic_plan(app))
        dates_by_window = admitted_publication_dates_by_window(app)
        assert sum(len(window_dates) for window_dates in dates_by_window) == 160
        assert all(19 <= len(window_dates) <= 21 for window_dates in dates_by_window), [
            len(window_dates) for window_dates in dates_by_window
        ]  # equal shares of 160
        candidates_per_year = [
            len(window_dates) / (((window.last_date - window.first_date).days + 1) / 365.2425)
            for window, window_dates in zip(windows, dates_by_window)
        ]
        assert candidates_per_year == sorted(candidates_per_year, reverse=True)  # density falls with age
        assert candidates_per_year[0] > 40 * candidates_per_year[-1]

        all_years = sorted(int(published[:4]) for window_dates in dates_by_window for published in window_dates)
        assert all_years[len(all_years) // 2] >= 2018  # half of the candidates are from the last ~8 years
        assert sum(year < 2000 for year in all_years) >= 10  # yet the old literature is still represented
        # The oldest window's share went to the most-cited works of 1940-2008, not to arbitrary ones.
        oldest_window = windows[-1]
        expected_most_cited = sorted(
            (
                work
                for work in providers.openalex_works
                if oldest_window.first_date <= work.publication_date <= oldest_window.last_date
            ),
            key=lambda work: (-work.cited_by_count, work.work_id),
        )[: len(dates_by_window[-1])]
        assert {work.publication_date.isoformat() for work in expected_most_cited} == set(dates_by_window[-1])
        old_window_requests = [
            request
            for request in providers.requests_to("api.openalex.org")
            if f"from_publication_date:{oldest_window.first_date}" in request.url.params.get("filter", "")
        ]
        assert old_window_requests and all(
            request.url.params.get("sort") == "cited_by_count:desc"
            and "search" not in request.url.params
            and f'title_and_abstract.search:"{PHRASE}"' in request.url.params.get("filter", "")
            for request in old_window_requests
        )  # the exact phrase in title/abstract, most cited first
        newest_window_requests = [
            request
            for request in providers.requests_to("api.openalex.org")
            if f"from_publication_date:{windows[0].first_date}" in request.url.params.get("filter", "")
        ]
        assert newest_window_requests and all("sort" not in request.url.params for request in newest_window_requests)
        # arXiv holds nothing before August 1991, so it is never asked about such windows (none end that early here).
        assert all(window.last_date.year >= 1991 for window in windows)
    finally:
        app.close()


def test_the_share_of_an_empty_era_flows_to_the_windows_that_still_have_papers(tmp_path, providers):
    app = open_app(
        tmp_path, historical_candidates_per_topic=("8000", "120"), historical_pages_per_topic_per_run=("6", "200")
    )
    try:
        providers.openalex_works += uniform_literature_1940_to_2026(first_year=2016)  # nothing before 2016
        collect(app, providers, page_size=50, credentials=OPENALEX_TEST_KEY)

        dates_by_window = admitted_publication_dates_by_window(app)
        assert sum(len(window_dates) for window_dates in dates_by_window) == 120  # the budget is fully used
        assert dates_by_window[-1] == [] and dates_by_window[-2] == []  # 1940-2008 and 2008-2014: no papers
        assert min(len(window_dates) for window_dates in dates_by_window[:5]) >= 120 // 8  # each got at least its share
        assert _topic_plan(app).coverage_status == "capped"
    finally:
        app.close()


def test_changing_the_recency_schedule_is_a_material_change_with_a_fresh_plan(tmp_path, providers):
    app = open_app(tmp_path)
    try:
        collect(app, providers)
        first_plan_key = _topic_plan(app).search_key
    finally:
        app.close()
    config_path = tmp_path / "home" / "config.toml"
    config_path.write_text(
        config_path.read_text().replace("historical_half_life_years = 6.0", "historical_half_life_years = 10.0")
    )
    from paperwatch.app.context import AppContext
    from paperwatch.roles.fake_answers import build_fake_model_client

    reopened_app = AppContext.load(tmp_path / "home", model_backend=build_fake_model_client())
    try:
        collect(reopened_app, providers)
        new_plan = _topic_plan(reopened_app)
        assert new_plan.search_key != first_plan_key and new_plan.query_parameters["schedule"]["half_life_years"] == 10
    finally:
        reopened_app.close()


# --------------------------------------------------------------------------------------------------------------------
# One historical plan per approved phrase
# --------------------------------------------------------------------------------------------------------------------


def _phrase_plans(app, topic_key: str = "team-safety"):
    topic_id = topic_id_by_key(app.connection, topic_key)
    plans = {}
    for checkpoint in load_source_checkpoints_with_prefix(app.connection, f"history-plan:{topic_id}:"):
        [public_value] = checkpoint.query_parameters["public_values"]
        plans[public_value] = checkpoint
    return plans


def test_each_approved_phrase_has_its_own_plan_and_a_new_phrase_restarts_no_other(app, providers, test_clock, capsys):
    collect(app, providers)
    [first_plan] = _phrase_plans(app).values()
    assert first_plan.candidate_budget == 8000

    add_operator_phrase(app.connection, "team-safety", "mobile robot verification", decided_by="test")
    test_clock.advance(hours=1)
    collect(app, providers)
    plans = _phrase_plans(app)
    assert set(plans) == {PHRASE, "mobile robot verification"}
    assert plans[PHRASE].search_key == first_plan.search_key  # the first phrase's plan continues
    assert plans[PHRASE].candidate_budget == 8000 and plans["mobile robot verification"].candidate_budget == 4000

    retire_phrase(app.connection, "team-safety", "mobile robot verification", decided_by="test")
    test_clock.advance(hours=1)
    requests_before = len(providers.requests_to("export.arxiv.org", "/api/query"))
    collect(app, providers)
    later_requests = providers.requests_to("export.arxiv.org", "/api/query")[requests_before:]
    assert later_requests and not any(
        "mobile robot verification" in request.url.params["search_query"] for request in later_requests
    )  # a retired phrase's plan stops; the others go on

    from paperwatch.interfaces.cli.commands.status_command import run_status_command

    capsys.readouterr()
    assert run_status_command(app, argparse.Namespace(show_everything=True)) == 0
    status_output = capsys.readouterr().out
    assert f'"{PHRASE}": ' in status_output and re.search(r"phrase plans? started", status_output)


def test_a_replaced_topic_s_historical_plans_stop(app, providers, test_clock):
    collect(app, providers)
    old_topic_id = topic_id_by_key(app.connection, "team-safety")
    replace_topic(
        app.connection,
        "team-safety",
        TopicContent(question="A different question about warehouse robots?", arxiv_categories=("cs.RO",)),
        created_by="test",
        public_queries=("warehouse robot fleets",),
    )
    test_clock.advance(hours=1)
    requests_before = len(providers.requests_to("export.arxiv.org", "/api/query"))
    collect(app, providers)
    later_queries = [
        request.url.params["search_query"]
        for request in providers.requests_to("export.arxiv.org", "/api/query")[requests_before:]
    ]
    assert not any(PHRASE in query for query in later_queries)
    assert any("warehouse robot fleets" in query for query in later_queries)
    assert set(_phrase_plans(app)) == {"warehouse robot fleets"}
    assert load_source_checkpoints_with_prefix(app.connection, f"history-plan:{old_topic_id}:")  # kept as history


# --------------------------------------------------------------------------------------------------------------------
# A raised historical budget, and works OpenAlex lists late
# --------------------------------------------------------------------------------------------------------------------


def _history_paper(index: int) -> FakeArxivPaper:
    return synthetic_paper(f"2503.{index:05d}", date(2025, 3, 1) + timedelta(days=index % 28), phrase=True)


def test_a_historical_plan_that_finished_under_the_old_default_goes_on_after_the_upgrade(
    tmp_path, providers, test_clock
):
    providers.arxiv_papers = [_history_paper(index) for index in range(1, 41)]
    app = open_app(
        tmp_path, historical_candidates_per_topic=("8000", "5"), historical_pages_per_topic_per_run=("6", "40")
    )
    try:
        collect(app, providers, page_size=100)
        [plan] = _phrase_plans(app).values()
        assert plan.coverage_status == "capped" and len(_arxiv_ids_from_route(app, "history:")) == 5
        with write_transaction(app.connection):  # what an earlier version stored: no record of the setting
            parameters = {k: v for k, v in plan.query_parameters.items() if k != "candidates_per_topic"}
            save_source_checkpoint(app.connection, replace(plan, query_parameters=parameters))
    finally:
        app.close()

    config_path = tmp_path / "home" / "config.toml"
    config_text = config_path.read_text()
    config_path.write_text(  # the line earlier versions wrote into every settings file
        config_text.replace("historical_candidates_per_topic = 5", "historical_candidates_per_topic = 300")
    )
    upgraded = AppContext.load(tmp_path / "home", model_backend=build_fake_model_client())
    try:
        assert upgraded.config.collection.historical_candidates_per_topic == 8000
        test_clock.advance(hours=6)
        requests_before = len(providers.requests_to("export.arxiv.org", "/api/query"))
        collect(upgraded, providers, page_size=100)
        [plan] = _phrase_plans(upgraded).values()
        assert plan.candidate_budget == 8000 and plan.candidates_admitted == 40
        assert _arxiv_ids_from_route(upgraded, "history:") == {paper.arxiv_id for paper in providers.arxiv_papers}
        pages = len(providers.requests_to("export.arxiv.org", "/api/query")) - requests_before
        assert pages <= upgraded.config.collection.historical_pages_per_topic_per_run
    finally:
        upgraded.close()


@pytest.mark.parametrize(("written", "used"), [(300, 8000), (299, 299), (0, 0), (20000, 20000)])
def test_only_the_old_default_of_the_historical_budget_is_read_as_the_new_one(written, used):
    assert CollectionSettings(historical_candidates_per_topic=written).historical_candidates_per_topic == used


def _late_pass_requests(providers) -> list:
    """OpenAlex searches whose window ends where the recent window of 14 days starts."""
    last_date = (clock.utc_now() - timedelta(days=14)).date().isoformat()
    return [
        request
        for request in providers.requests_to("api.openalex.org", "/works")
        if f"to_publication_date:{last_date}" in request.url.params.get("filter", "")
        and request.url.params.get("search") == PHRASE
    ]


def _openalex_work(number: int, published_days_ago: int) -> FakeOpenAlexWork:
    return FakeOpenAlexWork(
        work_id=f"W77{number:05d}",
        title=f"A {PHRASE} study {number}",
        abstract=f"Synthetic work {number} about {PHRASE}.",
        publication_date=(clock.utc_now() - timedelta(days=published_days_ago)).date(),
        doi=f"10.5555/late.{number}",
    )


@pytest.mark.parametrize("published_days_ago", [16, 40, 90])
def test_a_work_listed_long_after_its_publication_date_is_found_once_by_the_weekly_pass(
    tmp_path, providers, test_clock, published_days_ago
):
    app = open_app(tmp_path, historical_candidates_per_topic=("8000", "0"))
    try:
        collect(app, providers)
        assert len(_late_pass_requests(providers)) == 1
        test_clock.advance(days=3)
        providers.openalex_works.append(_openalex_work(1, published_days_ago))  # OpenAlex lists it now
        collect(app, providers)  # behind the recent window, and the weekly pass is not due
        assert not _arxiv_ids_from_route(app, "openalex-recent:") and not _late_pass_requests(providers)

        test_clock.advance(days=4)
        collect(app, providers)
        assert len(_late_pass_requests(providers)) == 1
        assert len(app.connection.execute("SELECT paper_id FROM papers WHERE title LIKE '%study 1'").fetchall()) == 1
    finally:
        app.close()


def test_the_weekly_pass_reads_a_bounded_number_of_pages_and_continues_where_it_was_cut_off(
    tmp_path, providers, test_clock, monkeypatch
):
    monkeypatch.setattr(current_releases, "OPENALEX_LATE_SWEEP_PAGES", 2)
    providers.openalex_works = [_openalex_work(number, 40) for number in range(1, 251)]
    app = open_app(tmp_path, historical_candidates_per_topic=("8000", "0"), pages_per_search_per_run=("10", "1"))
    try:
        cursors = []
        for _run in range(3):
            requests_before = len(providers.sent_requests)
            collect(app, providers, page_size=100, credentials=OPENALEX_TEST_KEY)
            last_date = (clock.utc_now() - timedelta(days=14)).date().isoformat()
            cursors += [
                request.url.params["cursor"]
                for request in providers.sent_requests[requests_before:]
                if f"to_publication_date:{last_date}" in request.url.params.get("filter", "")
            ]
            test_clock.advance(minutes=10)
        assert cursors == ["*", "page100"]  # one page per run, two in the pass, then none until next week
        [checkpoint] = load_source_checkpoints_with_prefix(app.connection, "openalex-late:")
        assert checkpoint.coverage_status == "exhausted" and checkpoint.query_parameters["pages_fetched"] == 2
    finally:
        app.close()


# --------------------------------------------------------------------------------------------------------------------
# Example papers a topic names: seeds once their text is known, private until then
# --------------------------------------------------------------------------------------------------------------------

EXAMPLE_ARXIV_ID = "2401.04242"


def _example_paper() -> FakeArxivPaper:
    return FakeArxivPaper(
        arxiv_id=EXAMPLE_ARXIV_ID,
        title="An example paper about robot plan monitors",
        abstract="SYNTHETIC abstract of the example paper about monitors for robot teams.",
        submitted_on=date(2024, 1, 10),
    )


def _profile(app, topic_key: str = "team-safety"):
    """The topic's research profile as the pipeline builds it."""
    from paperwatch.topics.research_profile import build_research_profiles

    return next(
        profile
        for profile in build_research_profiles(app.connection, app.load_active_topics())
        if profile.topic_key == topic_key
    )


def _status_output(app, capsys) -> str:
    from paperwatch.interfaces.cli.commands.status_command import run_status_command

    capsys.readouterr()
    assert run_status_command(app, argparse.Namespace(show_everything=True)) == 0
    return capsys.readouterr().out


def test_an_example_paper_is_not_looked_up_while_seed_lookups_are_off(app, providers, capsys):
    from paperwatch.topics.topic_operations import add_example_paper

    providers.arxiv_papers.append(_example_paper())
    add_example_paper(app.connection, "team-safety", f"arxiv:{EXAMPLE_ARXIV_ID}v2", added_by="test")
    gateway = make_gateway(app, providers)
    with pytest.raises(SourceAccessDenied, match="example paper of a topic"):
        gateway.get_work(f"arxiv:{EXAMPLE_ARXIV_ID}")
    collect(app, providers)
    assert not any(
        EXAMPLE_ARXIV_ID in request.url.params.get("id_list", "") + request.url.params.get("search_query", "")
        for request in providers.sent_requests
    )
    assert not _profile(app).active_seeds
    status_output = _status_output(app, capsys)
    assert "example papers: 1 named, 0 usable as seeds" in status_output
    assert "it becomes a seed when a public route finds it" in status_output
    assert EXAMPLE_ARXIV_ID not in status_output  # the identifier itself is private

    # A public route finds the paper: it becomes a seed, and stays out of the reading queue.
    record_collected_paper(
        app.connection,
        CollectedPaperRecord(
            provider="arxiv",
            provider_paper_id=EXAMPLE_ARXIV_ID,
            title=_example_paper().title,
            authors=("A. Synthetic",),
            abstract=_example_paper().abstract,
            first_published_date="2024-01-10",
            latest_revision_date=None,
            source_version="v1",
            discovery_route="test:public-route",
        ),
    )
    [seed] = _profile(app).active_seeds
    assert seed.seed_id == f"example:arxiv:{EXAMPLE_ARXIV_ID}" and seed.matching_text_kind == "title_and_abstract"
    assert "example papers: 1 named, 1 usable as seeds" in _status_output(app, capsys)
    assert seed.paper_id in load_active_seed_library_paper_ids(app.connection, app.load_active_topics())


def test_an_example_paper_is_looked_up_and_kept_private_when_seed_lookups_are_allowed(tmp_path, providers, capsys):
    from paperwatch.topics.topic_operations import add_example_paper

    lookup_app = open_app(tmp_path, allow_lookup_by_seed_identifier=("false", "true"))
    providers.arxiv_papers.append(_example_paper())
    add_example_paper(lookup_app.connection, "team-safety", f"arxiv:{EXAMPLE_ARXIV_ID}", added_by="test")
    collect(lookup_app, providers)
    lookups = [request for request in providers.sent_requests if "id_list" in request.url.params]
    assert [request.url.params["id_list"] for request in lookups] == [EXAMPLE_ARXIV_ID]
    [seed] = _profile(lookup_app).active_seeds
    assert list(load_discovery_routes(lookup_app.connection, seed.paper_id)) == [
        f"topic-example:{topic_id_by_key(lookup_app.connection, 'team-safety')}"
    ]
    assert not lookup_app.connection.execute(
        "SELECT 1 FROM jobs WHERE paper_id = ?", (seed.paper_id,)
    ).fetchone()  # a seed is never queued for reading
    collect(lookup_app, providers)
    assert len([request for request in providers.sent_requests if "id_list" in request.url.params]) == 1
    lookup_app.close()


def test_status_says_when_readings_are_read_from_their_abstracts_and_which_setting_changes_it(tmp_path, capsys):
    from paperwatch.interfaces.cli.commands.status_command import run_status_command

    switched_off = open_app(tmp_path, daily_source_text_budget=("30", "0"), extractor_ready=True)
    try:
        capsys.readouterr()
        run_status_command(switched_off, argparse.Namespace(show_everything=True))
        assert (
            "Full text: no full text is downloaded (collection.daily_source_text_budget = 0); files you put in the "
            "local sources directory"
        ) in capsys.readouterr().out
    finally:
        switched_off.close()
    working = open_app(tmp_path / "working", extractor_ready=True)
    try:
        run_status_command(working, argparse.Namespace(show_everything=True))
        assert "Full text:" not in capsys.readouterr().out
    finally:
        working.close()
    no_runtime = ('"podman"', f'"{tmp_path / "no-such-runtime"}"')  # some machines that run the tests have Podman
    without_extractor = open_app(tmp_path / "without", container_runtime=no_runtime)
    try:
        run_status_command(without_extractor, argparse.Namespace(show_everything=True))
        output = capsys.readouterr().out
        assert "Full text: only arXiv papers that have an HTML version get theirs" in output
        assert output.count("no container runtime") == 1  # the line about the extractor says it, right before this one
    finally:
        without_extractor.close()
    neither = open_app(tmp_path / "neither", container_runtime=no_runtime, daily_source_text_budget=("30", "0"))
    try:
        run_status_command(neither, argparse.Namespace(show_everything=True))
        assert "Full text: none can come, so every reading is made from the abstract" in capsys.readouterr().out
    finally:
        neither.close()
