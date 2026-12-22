"""Provider operations for wider discovery: citing works, semantic search, related works, citation counts.

Every request is built by code from a validated input (a known OpenAlex work id, an approved catalog query id) and
checked against the read-only provider rules. The tests run offline against the fake providers and against trimmed
live responses recorded in tests/fixtures/providers/.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import httpx
import pytest
from conftest import build_in_process_app, topic_id_by_key
from fake_paper_providers import PUBLIC_ADDRESS, FakeOpenAlexWork, FakePaperProviders, FakeSemanticScholarPaper

from paperwatch.app.context import provider_gateway_settings
from paperwatch.core.discovery_routes import (
    RouteKind,
    classify_discovery_route,
    openalex_citing_route,
    openalex_related_route,
    openalex_semantic_route,
    semantic_scholar_recommendation_route,
)
from paperwatch.core.errors import (
    ConfigurationError,
    ProviderUnavailable,
    SourceAccessDenied,
    SourceInputError,
    SourceRequestBudgetExhausted,
)
from paperwatch.core.paper_records import CollectedPaperRecord, RawIdentifier
from paperwatch.core.scholarly_identifiers import NormalizedIdentifier, normalize_identifier
from paperwatch.providers.citing_works_walk import CitingWorksWalk
from paperwatch.providers.collector_credentials import CollectorCredentials
from paperwatch.providers.discovery_pages import (
    fetch_citing_works_page,
    fetch_recommendations,
    fetch_related_works,
    fetch_semantic_search_results,
)
from paperwatch.providers.openalex_works import parse_works_page
from paperwatch.providers.provider_gateway import ProviderGateway
from paperwatch.providers.provider_requests import (
    SEMANTIC_SCHOLAR_SELECTED_FIELDS,
    CitingWorksWindow,
    ProviderRequest,
)
from paperwatch.providers.provider_rules import load_provider_access_rules, packaged_provider_rules_path
from paperwatch.providers.public_query_catalog import build_public_query_catalog
from paperwatch.providers.semantic_scholar_papers import parse_recommendations
from paperwatch.storage.catalog import load_citation_counts, record_collected_paper
from paperwatch.storage.outbound_ledger import summarize_provider_cost_spending_today

FIXTURE_DIRECTORY = Path(__file__).parent / "fixtures" / "providers"
PRIVATE_QUESTION = "Which hidden assumption breaks a joint robot plan near an exit?"
TOPICS = f"""
[[topics]]
id = "team-safety"
question = "{PRIVATE_QUESTION}"
public_queries = ["multi-robot runtime assurance"]
arxiv_categories = ["cs.RO"]
zotero_collections = ["ABCD2345"]
"""
KNOWN_WORK_ID = "W4400000001"
SEED_ONLY_WORK_ID = "W4400000777"


def openalex_record(work_id: str, route: str) -> CollectedPaperRecord:
    return CollectedPaperRecord(
        provider="openalex",
        provider_paper_id=work_id,
        title=f"Synthetic work {work_id}",
        authors=("C. Synthetic",),
        abstract="SYNTHETIC.",
        first_published_date="2024-01-01",
        latest_revision_date=None,
        source_version=None,
        discovery_route=route,
    )


@pytest.fixture
def app(tmp_path):
    test_app = build_in_process_app(tmp_path / "home", topics_toml=TOPICS)
    record_collected_paper(test_app.connection, openalex_record(KNOWN_WORK_ID, "test:public-route"))
    record_collected_paper(test_app.connection, openalex_record(SEED_ONLY_WORK_ID, "zotero-seed:ABCD2345"))
    yield test_app
    test_app.close()


@pytest.fixture
def providers() -> FakePaperProviders:
    return FakePaperProviders()


def make_gateway(
    app,
    providers: FakePaperProviders,
    sleeps: list[float] | None = None,
    *,
    rules_text: str | None = None,
    credentials: CollectorCredentials | None = None,
) -> ProviderGateway:
    return ProviderGateway(
        app.connection,
        provider_gateway_settings(app.config, app.load_active_topics()),
        credentials=credentials or CollectorCredentials(),
        provider_rules=load_provider_access_rules(rules_text) if rules_text else None,
        http_transport=providers.transport,
        address_resolver=lambda host, port: [PUBLIC_ADDRESS],
        sleep_function=(sleeps.append if sleeps is not None else lambda seconds: None),
    )


def citing_work(number: int, published_on: date, cited_work_id: str = KNOWN_WORK_ID) -> FakeOpenAlexWork:
    return FakeOpenAlexWork(
        work_id=f"W50{number:08d}",
        title=f"Citing work {number}",
        abstract="SYNTHETIC citing work.",
        publication_date=published_on,
        cited_by_count=number,
        referenced_work_ids=(cited_work_id,),
    )


def outbound_rows(app):
    return app.connection.execute("SELECT * FROM outbound_requests ORDER BY started_at, rowid").fetchall()


def walk_to_the_end(
    gateway, walk: CitingWorksWalk, route: str, maximum_pages: int = 50, run_day: date = date(2026, 12, 18)
):
    seen_work_ids: list[str] = []
    for _ in range(maximum_pages):
        citing_page = fetch_citing_works_page(
            gateway,
            cited_openalex_provider_id=f"openalex:{KNOWN_WORK_ID}",
            walk=walk,
            discovery_route=route,
            run_day=run_day,
        )
        seen_work_ids += [record.provider_paper_id.rsplit("/", 1)[-1] for record in citing_page.page.records]
        completed = citing_page.next_walk.completed_walks > walk.completed_walks
        walk = citing_page.next_walk
        if completed:
            return walk, seen_work_ids
    raise AssertionError("the walk did not finish")


# --------------------------------------------------------------------------------------------------------------------
# citing_works: works that cite a known work, newest first, across runs
# --------------------------------------------------------------------------------------------------------------------


def test_citing_works_request_carries_only_the_known_work_id_a_date_window_and_fixed_parameters(app, providers):
    gateway = make_gateway(app, providers)
    gateway.citing_works(
        f"openalex:{KNOWN_WORK_ID}", CitingWorksWindow(date(2020, 1, 1), date(2024, 6, 30), page_number=3)
    )
    sent_url = providers.sent_requests[0].url
    assert (sent_url.host, sent_url.path) == ("api.openalex.org", "/works")
    assert dict(sent_url.params) == {
        "filter": f"cites:{KNOWN_WORK_ID},from_publication_date:2020-01-01,to_publication_date:2024-06-30",
        "sort": "publication_date:desc",
        "per-page": "100",
        "page": "3",
        "select": sent_url.params["select"],
    }
    assert "cited_by_count" in sent_url.params["select"]
    assert outbound_rows(app)[0]["operation"] == "citing_works"


@pytest.mark.parametrize(
    "refused_id, expected_message",
    [
        ("openalex:W4499999999", "not a known source record"),  # never catalogued
        ("doi:10.1109/x", "not an OpenAlex work id"),
        (f"openalex:{SEED_ONLY_WORK_ID}", "private seed library"),  # would disclose a seed
        (PRIVATE_QUESTION, "must be 'scheme:value'|invalid provider id"),
        ("openalex:W1,from_publication_date:1900-01-01", "invalid provider id"),  # filter injection
    ],
)
def test_citing_and_related_works_refuse_ids_that_are_not_known_public_openalex_works(
    app, providers, refused_id, expected_message
):
    gateway = make_gateway(app, providers)
    with pytest.raises(SourceAccessDenied, match=expected_message):
        gateway.citing_works(refused_id, CitingWorksWindow())
    with pytest.raises(SourceAccessDenied, match=expected_message):
        gateway.related_works(refused_id)
    assert providers.sent_requests == []


def test_citing_works_window_refuses_pages_openalex_cannot_serve_and_inverted_dates():
    with pytest.raises(SourceAccessDenied):
        CitingWorksWindow(page_number=101)  # page * 100 > 10,000
    with pytest.raises(SourceAccessDenied):
        CitingWorksWindow(page_number=0)
    with pytest.raises(SourceAccessDenied):
        CitingWorksWindow(date(2024, 1, 2), date(2024, 1, 1))


def test_citing_works_walk_reads_every_page_then_rechecks_only_the_last_90_days(app, providers):
    first_day = date(2020, 1, 1)
    providers.openalex_works += [citing_work(number, first_day + timedelta(days=number)) for number in range(1, 251)]
    gateway = make_gateway(app, providers)
    route = openalex_citing_route("p_cited")

    walk, seen_work_ids = walk_to_the_end(gateway, CitingWorksWalk(), route)
    assert set(seen_work_ids) == {f"W50{number:08d}" for number in range(1, 251)}
    assert walk.is_rechecking and walk.earliest_date == first_day + timedelta(days=250)
    requests_for_first_walk = len(providers.sent_requests)
    assert requests_for_first_walk == 3  # 100 + 100 + 50 works, each page continuing from the oldest day seen

    providers.openalex_works += [citing_work(number, date(2026, 12, 1)) for number in (900, 901)]
    walk, rechecked_work_ids = walk_to_the_end(gateway, walk, route)
    recent_again = {f"W50{number:08d}" for number in range(160, 251)}  # within 90 days of the newest one seen
    assert set(rechecked_work_ids) == recent_again | {"W5000000900", "W5000000901"}
    assert len(providers.sent_requests) == requests_for_first_walk + 1
    assert "from_publication_date:2020-06-09" in providers.sent_requests[-1].url.params["filter"]
    assert walk.earliest_date == date(2026, 12, 1)


@pytest.mark.parametrize("days_before_newest", [6, 13, 37, 90])
def test_a_citing_work_listed_after_the_walk_passed_its_date_is_found_by_one_recheck_page(
    app, providers, days_before_newest
):
    newest = date(2026, 11, 2)
    providers.openalex_works += [citing_work(1, newest), citing_work(2, date(2025, 3, 3))]
    gateway = make_gateway(app, providers)
    walk, _ = walk_to_the_end(gateway, CitingWorksWalk(), "test:citing")

    providers.openalex_works.append(citing_work(3, newest - timedelta(days=days_before_newest)))  # listed late
    requests_before = len(providers.sent_requests)
    walk, rechecked_work_ids = walk_to_the_end(gateway, walk, "test:citing")

    assert rechecked_work_ids.count("W5000000003") == 1
    assert "W5000000002" not in rechecked_work_ids  # the older history is not walked again
    assert len(providers.sent_requests) == requests_before + 1
    assert walk.earliest_date == newest  # the next re-check starts from the same day, not 90 days further back


def test_citing_works_walk_pages_inside_a_day_with_more_works_than_a_page(app, providers):
    crowded_day = date(2025, 3, 3)
    providers.openalex_works += [citing_work(number, crowded_day) for number in range(1, 151)]
    providers.openalex_works += [citing_work(number, date(2024, 1, 1)) for number in range(151, 161)]
    _, seen_work_ids = walk_to_the_end(make_gateway(app, providers), CitingWorksWalk(), "test:citing")
    assert set(seen_work_ids) == {f"W50{number:08d}" for number in range(1, 161)}
    pages_requested = [request.url.params["page"] for request in providers.sent_requests]
    assert pages_requested == ["1", "2"]  # the second page of the crowded day reaches the older works


def test_a_citing_work_dated_after_the_run_day_does_not_push_the_recheck_into_the_future(app, providers):
    run_day = date(2026, 12, 18)
    providers.openalex_works += [
        citing_work(1, date(2027, 6, 1)),  # an in-press article dated months ahead
        citing_work(2, date(2026, 11, 2)),
        citing_work(3, date(2025, 3, 3)),
    ]
    gateway = make_gateway(app, providers)

    walk, _ = walk_to_the_end(gateway, CitingWorksWalk(), "test:citing", run_day=run_day)

    assert walk.is_rechecking and walk.newest_date_seen == run_day and walk.earliest_date == run_day
    providers.openalex_works.append(citing_work(4, date(2026, 12, 20)))  # published after the first walk
    _, rechecked_work_ids = walk_to_the_end(gateway, walk, "test:citing", run_day=date(2026, 12, 21))
    assert "W5000000004" in rechecked_work_ids
    assert "from_publication_date:2026-09-19" in providers.sent_requests[-1].url.params["filter"]


def test_a_damaged_walk_checkpoint_restarts_the_walk_and_never_shapes_a_request():
    walk = CitingWorksWalk(date(2020, 1, 1), date(2024, 1, 1), 3, date(2024, 5, 5), 1)
    assert CitingWorksWalk.from_checkpoint_text(walk.to_checkpoint_text()) == walk
    for damaged_text in (
        "not json",
        json.dumps({"earliest_date": "2020-01-01,cites:W1"}),
        json.dumps({**json.loads(walk.to_checkpoint_text()), "page_number": 10_000}),
        json.dumps({**json.loads(walk.to_checkpoint_text()), "latest_date": "1999"}),
        json.dumps({**json.loads(walk.to_checkpoint_text()), "earliest_date": "2030-01-01"}),
    ):
        assert CitingWorksWalk.from_checkpoint_text(damaged_text) == CitingWorksWalk()


# --------------------------------------------------------------------------------------------------------------------
# semantic_search: one approved phrase, by catalog id
# --------------------------------------------------------------------------------------------------------------------


def openalex_phrase_query_id(app) -> str:
    return next(
        query_id
        for query_id in build_public_query_catalog(app.load_active_topics())
        if query_id.startswith(f"{topic_id_by_key(app.connection, 'team-safety')}:openalex:keywords:")
    )


def test_semantic_search_sends_only_the_approved_phrase_and_keeps_each_records_rank(app, providers):
    providers.openalex_works += [
        FakeOpenAlexWork("W6000000001", "Runtime assurance for robot teams", "multi-robot runtime", date(2024, 1, 1)),
        FakeOpenAlexWork("W6000000002", "Assurance cases", "runtime checks", date(2023, 1, 1)),
    ]
    query_id = openalex_phrase_query_id(app)
    page = fetch_semantic_search_results(
        make_gateway(app, providers), query_id=query_id, discovery_route=openalex_semantic_route(query_id)
    )

    sent_url = providers.sent_requests[0].url
    assert dict(sent_url.params) == {
        "search.semantic": "multi-robot runtime assurance",
        "per-page": "50",
        "select": sent_url.params["select"],
    }
    assert [(record.provider_paper_id, record.provider_rank) for record in page.records] == [
        ("https://openalex.org/W6000000001", 1),
        ("https://openalex.org/W6000000002", 2),
    ]
    everything_sent = str(sent_url) + json.dumps([dict(row) for row in outbound_rows(app)])
    assert "hidden assumption" not in everything_sent

    outcome = record_collected_paper(app.connection, page.records[1])
    reported_rank = app.connection.execute(
        "SELECT reported_rank FROM paper_discoveries WHERE paper_id = ? AND route = ?",
        (outcome.paper_id, openalex_semantic_route(query_id)),
    ).fetchone()["reported_rank"]
    assert reported_rank == 2


def test_semantic_search_refuses_anything_but_an_approved_openalex_phrase_id(app, providers):
    gateway = make_gateway(app, providers)
    arxiv_phrase_id = openalex_phrase_query_id(app).replace(":openalex:", ":arxiv:")
    for refused_query in (
        PRIVATE_QUESTION,
        f"{topic_id_by_key(app.connection, 'team-safety')}:openalex:keywords:ffffffffff",
        arxiv_phrase_id,  # approved, but an arXiv query
        f"{topic_id_by_key(app.connection, 'team-safety')}:arxiv:category:cs.RO",  # a category is not a phrase
    ):
        with pytest.raises(SourceAccessDenied):
            gateway.semantic_search(refused_query)
    assert providers.sent_requests == []


def test_semantic_searches_are_more_than_the_providers_one_second_apart(app, providers):
    sleeps: list[float] = []
    gateway = make_gateway(app, providers, sleeps)
    gateway.semantic_search(openalex_phrase_query_id(app))
    gateway.semantic_search(openalex_phrase_query_id(app))
    assert sleeps and 1.3 < sleeps[-1] <= 1.5  # one per second allowed; the margin absorbs network jitter


# --------------------------------------------------------------------------------------------------------------------
# related_works: the related_to filter of a known work
# --------------------------------------------------------------------------------------------------------------------


def test_related_works_asks_for_the_related_to_list_of_a_known_work(app, providers):
    providers.openalex_works += [
        FakeOpenAlexWork(KNOWN_WORK_ID, "Known", "x", date(2020, 1, 1), related_work_ids=("W7000000001",)),
        FakeOpenAlexWork("W7000000001", "A related work", "y", date(2021, 1, 1), cited_by_count=12),
        FakeOpenAlexWork("W7000000002", "Unrelated", "z", date(2021, 1, 1)),
    ]
    page = fetch_related_works(
        make_gateway(app, providers),
        openalex_provider_id=f"openalex:{KNOWN_WORK_ID}",
        discovery_route=openalex_related_route("p_known"),
    )
    assert providers.sent_requests[0].url.params["filter"] == f"related_to:{KNOWN_WORK_ID}"
    assert providers.sent_requests[0].url.params["per-page"] == "10"
    assert [(record.title, record.citation_count) for record in page.records] == [("A related work", 12)]


# --------------------------------------------------------------------------------------------------------------------
# Recorded live responses, citation counts, and route names
# --------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fixture_name, expected_count",
    [
        ("openalex_citing_works.json", 5),
        ("openalex_semantic_search.json", 5),
        ("openalex_related_works.json", 6),
    ],
)
def test_recorded_openalex_responses_parse_into_bounded_records_with_citation_counts(fixture_name, expected_count):
    page = parse_works_page((FIXTURE_DIRECTORY / fixture_name).read_bytes(), "test:recorded", keep_rank=True)
    assert len(page.records) == expected_count and page.next_cursor is None
    assert all(record.citation_count is not None and record.citation_count >= 0 for record in page.records)
    assert [record.provider_rank for record in page.records] == list(range(1, expected_count + 1))
    assert all(len(record.title) <= 1000 for record in page.records)


def test_the_catalog_keeps_the_latest_citation_count_per_counting_provider(app):
    page = parse_works_page((FIXTURE_DIRECTORY / "openalex_semantic_search.json").read_bytes(), "test:recorded")
    best_match = page.records[0]
    first_count = best_match.citation_count
    assert first_count is not None
    outcome = record_collected_paper(app.connection, best_match)
    assert load_citation_counts(app.connection, outcome.paper_id) == {"openalex": first_count}

    record_collected_paper(app.connection, replace(best_match, citation_count=first_count + 7))
    assert load_citation_counts(app.connection, outcome.paper_id) == {"openalex": first_count + 7}


def test_new_routes_are_expansion_routes_and_never_seed_routes():
    for route in (
        openalex_citing_route("p_1"),
        openalex_semantic_route("t:openalex:keywords:1"),
        openalex_related_route("p_2"),
    ):
        assert classify_discovery_route(route) == RouteKind.EXPANSION


# --------------------------------------------------------------------------------------------------------------------
# Budgets kept in cost: each pool has its own share of the provider's daily allowance
# --------------------------------------------------------------------------------------------------------------------

SMALL_KEYLESS_ALLOWANCE_RULES = (
    packaged_provider_rules_path()
    .read_text()
    .replace("daily_cost_allowance_without_credential = 0.09", "daily_cost_allowance_without_credential = 0.004")
)


def cost_spent_by_pool(app) -> dict[str, float]:
    return {
        spending.cost_pool: round(spending.cost_spent, 6)
        for spending in summarize_provider_cost_spending_today(app.connection)
        if spending.provider_name == "openalex"
    }


def test_spent_searches_do_not_starve_cheap_list_pages(app, providers):
    gateway = make_gateway(app, providers, rules_text=SMALL_KEYLESS_ALLOWANCE_RULES)
    query_id = openalex_phrase_query_id(app)
    for _ in range(2):  # $0.001 each of the keyless searches share ($0.004 * 0.5 = $0.002)
        gateway.semantic_search(query_id)
    with pytest.raises(SourceRequestBudgetExhausted, match="'searches'"):
        gateway.semantic_search(query_id)
    for page_number in range(1, 6):  # list pages draw on their own share
        gateway.citing_works(f"openalex:{KNOWN_WORK_ID}", CitingWorksWindow(page_number=page_number))
    assert cost_spent_by_pool(app) == {"searches": 0.002, "lists": 0.0005}
    assert [row["outcome"] for row in outbound_rows(app)].count("budget_exhausted") == 1
    assert len(providers.sent_requests) == 7


def test_spent_list_pages_do_not_starve_searches(app, providers):
    gateway = make_gateway(app, providers, rules_text=SMALL_KEYLESS_ALLOWANCE_RULES)
    for page_number in range(1, 21):  # 20 * $0.0001 = the whole keyless lists share ($0.004 * 0.5)
        gateway.citing_works(f"openalex:{KNOWN_WORK_ID}", CitingWorksWindow(page_number=page_number))
    with pytest.raises(SourceRequestBudgetExhausted, match="'lists'"):
        gateway.related_works(f"openalex:{KNOWN_WORK_ID}")
    gateway.semantic_search(openalex_phrase_query_id(app))
    assert cost_spent_by_pool(app) == {"lists": 0.002, "searches": 0.001}


def test_the_reported_cost_replaces_the_estimate_and_both_are_logged(app):
    def free_search(request: httpx.Request) -> httpx.Response:
        document = json.dumps({"meta": {"count": 0, "cost_usd": 0}, "results": []}).encode()
        headers = {"content-type": "application/json", "X-RateLimit-Cost-USD": "0"}
        return httpx.Response(200, headers=headers, stream=httpx.ByteStream(document))

    providers = FakePaperProviders()
    providers.transport = httpx.MockTransport(free_search)
    gateway = make_gateway(app, providers)
    gateway.semantic_search(openalex_phrase_query_id(app))
    logged_row = outbound_rows(app)[-1]
    assert (logged_row["estimated_cost"], logged_row["reported_cost"]) == (0.001, 0.0)
    assert cost_spent_by_pool(app) == {"searches": 0.0}


def test_an_api_key_raises_the_allowance_and_the_operator_can_only_lower_it(tmp_path, providers):
    def searches_allowed(app, credentials=None) -> int:
        gateway = make_gateway(app, providers, credentials=credentials)
        query_id = openalex_phrase_query_id(app)
        for search_number in range(1000):
            try:
                gateway.semantic_search(query_id)
            except SourceRequestBudgetExhausted:
                return search_number
        raise AssertionError("no cost limit")

    keyless_app = build_in_process_app(tmp_path / "keyless", topics_toml=TOPICS)
    assert searches_allowed(keyless_app) == 45  # $0.09 * 0.5 / $0.001: no full-text share without a key
    keyed_app = build_in_process_app(tmp_path / "keyed", topics_toml=TOPICS)
    keyed = CollectorCredentials(values_by_provider={"openalex": {"api_key": "TEST-KEY-1"}})
    assert searches_allowed(keyed_app, keyed) == 427  # $0.95 * 0.45 / $0.001
    lowered_app = build_in_process_app(
        tmp_path / "lowered",
        topics_toml=TOPICS,
        config_replacements={"openalex_daily_cost_limit_usd = 0.0": "openalex_daily_cost_limit_usd = 0.02"},
    )
    assert searches_allowed(lowered_app, keyed) == 9  # $0.02 * 0.45 / $0.001 (keyed: full text keeps its share)
    raised_app = build_in_process_app(
        tmp_path / "raised",
        topics_toml=TOPICS,
        config_replacements={"openalex_daily_cost_limit_usd = 0.0": "openalex_daily_cost_limit_usd = 50.0"},
    )
    assert searches_allowed(raised_app) == 45  # never above the rules
    for test_app in (keyless_app, keyed_app, lowered_app, raised_app):
        test_app.close()


def test_the_remaining_allowance_header_pauses_the_provider_until_the_next_utc_day(app):
    from paperwatch.core.clock import utc_now
    from paperwatch.providers.provider_gateway import provider_service_name
    from paperwatch.storage.service_health import read_service_health_state

    def spent_allowance(request: httpx.Request) -> httpx.Response:
        document = json.dumps({"meta": {"count": 0, "cost_usd": 0.001}, "results": []}).encode()
        headers = {
            "content-type": "application/json",
            "X-RateLimit-Cost-USD": "0.001",
            "X-RateLimit-Remaining-USD": "0.0000",
        }
        return httpx.Response(200, headers=headers, stream=httpx.ByteStream(document))

    providers = FakePaperProviders()
    providers.transport = httpx.MockTransport(spent_allowance)
    gateway = make_gateway(app, providers)
    gateway.semantic_search(openalex_phrase_query_id(app))  # answered: the allowance was just enough
    health = read_service_health_state(app.connection, provider_service_name("openalex"))
    assert health.paused_until is not None and health.paused_until.hour == 0 and health.paused_until > utc_now()
    assert "daily allowance used up" in (health.last_error or "")
    with pytest.raises(ProviderUnavailable, match="paused until"):
        gateway.citing_works(f"openalex:{KNOWN_WORK_ID}", CitingWorksWindow())
    assert len(providers.sent_requests) == 0  # the MockTransport replaced the fake; nothing else was sent


@pytest.mark.parametrize(
    "old_text, new_text, expected_message",
    [
        ("full_text = 0.10 }", "full_text = 0.50 }", "add up to more than 1"),
        ('cost_pool = "full_text"', 'cost_pool = "pdfs"', "must name one of the cost pools"),
        ("cost_pool_shares = { searches = 0.45, lists = 0.45, full_text = 0.10 }", "", "exactly when"),
        ("{ searches = 0.5, lists = 0.5 }", "{ searches = 0.5, lists = 0.4, pdfs = 0.1 }", "names a pool"),
        ("{ searches = 0.5, lists = 0.5 }", "{ searches = 0.9, lists = 0.5 }", "add up to more than 1"),
    ],
)
def test_provider_rules_refuse_inconsistent_cost_pools(old_text, new_text, expected_message):
    rules_text = packaged_provider_rules_path().read_text()
    assert old_text in rules_text
    with pytest.raises(ConfigurationError, match=expected_message):
        load_provider_access_rules(rules_text.replace(old_text, new_text))


# --------------------------------------------------------------------------------------------------------------------
# Semantic Scholar recommendations: a POST whose body holds only known public identifiers
# --------------------------------------------------------------------------------------------------------------------

KNOWN_ARXIV_ID = "2411.05555"
KNOWN_DOI = "10.1109/synthetic.2024.1"
SEED_ONLY_ARXIV_ID = "2411.07777"
S2_PAPER_ID = "a" * 40


def record_example_papers(app) -> None:
    for arxiv_id, route in ((KNOWN_ARXIV_ID, "test:public-route"), (SEED_ONLY_ARXIV_ID, "zotero-seed:ABCD2345")):
        record_collected_paper(
            app.connection,
            replace(openalex_record("W4400000555", route), provider="arxiv", provider_paper_id=f"{arxiv_id}v1"),
        )
    record_collected_paper(
        app.connection,
        replace(openalex_record("W4400000556", "test:public-route"), provider="doi", provider_paper_id=KNOWN_DOI),
    )


def test_recommendations_post_only_known_example_identifiers_in_a_fixed_body(app, providers):
    record_example_papers(app)
    providers.semantic_scholar_recommendations.append(
        FakeSemanticScholarPaper(S2_PAPER_ID, "A recommended paper", arxiv_id="2412.00001", citation_count=4)
    )
    result = fetch_recommendations(
        make_gateway(app, providers),
        positive_provider_ids=[f"arxiv:{KNOWN_ARXIV_ID}v1"],
        negative_provider_ids=[f"doi:{KNOWN_DOI}"],
        discovery_route=semantic_scholar_recommendation_route(topic_id_by_key(app.connection, "team-safety")),
    )

    sent_request = providers.sent_requests[0]
    assert (sent_request.method, sent_request.url.host, sent_request.url.path) == (
        "POST",
        "api.semanticscholar.org",
        "/recommendations/v1/papers/",
    )
    assert dict(sent_request.url.params) == {"fields": SEMANTIC_SCHOLAR_SELECTED_FIELDS, "limit": "100"}
    assert json.loads(sent_request.content) == {
        "positivePaperIds": [f"ARXIV:{KNOWN_ARXIV_ID}"],
        "negativePaperIds": [f"DOI:{KNOWN_DOI}"],
    }
    assert "x-api-key" not in sent_request.headers  # no key configured: nothing is sent in its place
    logged_row = outbound_rows(app)[0]
    assert (logged_row["provider_name"], logged_row["operation"], logged_row["method"]) == (
        "semanticscholar",
        "recommendations",
        "POST",
    )
    assert json.loads(logged_row["request_body"])["negativePaperIds"] == [f"DOI:{KNOWN_DOI}"]
    assert "hidden assumption" not in sent_request.content.decode() + json.dumps(
        [dict(row) for row in outbound_rows(app)]
    )
    assert result.page is not None
    recommended = result.page.records[0]
    assert (
        recommended.provider,
        recommended.provider_paper_id,
        recommended.citation_count,
        recommended.provider_rank,
    ) == (
        "semanticscholar",
        S2_PAPER_ID,
        4,
        1,
    )


@pytest.mark.parametrize(
    "positive_ids, negative_ids, expected_message",
    [
        (["arxiv:2411.09999"], [], "not known source records"),
        ([f"arxiv:{SEED_ONLY_ARXIV_ID}"], [], "private seed library"),
        ([f"arxiv:{KNOWN_ARXIV_ID}"], [f"arxiv:{SEED_ONLY_ARXIV_ID}"], "private seed library"),
        ([f"openalex:{KNOWN_WORK_ID}"], [], "arXiv, DOI, or its own ids"),
        ([f"arxiv:{KNOWN_ARXIV_ID}"], [f"arxiv:{KNOWN_ARXIV_ID}v1"], "both a positive and a negative"),
        ([], [f"arxiv:{KNOWN_ARXIV_ID}"], "1 to 50 positive examples"),
        ([PRIVATE_QUESTION], [], "must be 'scheme:value'|invalid provider id"),
    ],
)
def test_recommendations_refuse_unknown_seed_only_or_unsupported_examples(
    app, providers, positive_ids, negative_ids, expected_message
):
    record_example_papers(app)
    with pytest.raises(SourceAccessDenied, match=expected_message):
        make_gateway(app, providers).recommendations(positive_ids, negative_ids)
    assert providers.sent_requests == []


def test_recommendations_carry_the_api_key_only_in_its_header_and_never_log_it(app, providers):
    record_example_papers(app)
    credentials = CollectorCredentials(values_by_provider={"semanticscholar": {"api_key": "S2-SECRET-KEY-42"}})
    make_gateway(app, providers, credentials=credentials).recommendations([f"arxiv:{KNOWN_ARXIV_ID}"])
    sent_request = providers.sent_requests[0]
    assert sent_request.headers["x-api-key"] == "S2-SECRET-KEY-42"
    assert "S2-SECRET-KEY-42" not in str(sent_request.url) + sent_request.content.decode()
    assert "S2-SECRET-KEY-42" not in json.dumps([dict(row) for row in outbound_rows(app)])


@pytest.mark.parametrize("status_code", [429, 503, 404])
def test_a_busy_or_unknowing_semantic_scholar_means_nothing_recommended_today(app, providers, status_code):
    record_example_papers(app)
    # a 429 or 503 is retried once, so it is answered twice; a 404 is not retried
    providers.statuses_before_success[("api.semanticscholar.org", "/recommendations")] = (
        [status_code] if status_code == 404 else [status_code, status_code]
    )
    gateway = make_gateway(app, providers)

    def fetch_once():
        return fetch_recommendations(
            gateway,
            positive_provider_ids=[f"arxiv:{KNOWN_ARXIV_ID}"],
            negative_provider_ids=[],
            discovery_route=semantic_scholar_recommendation_route(topic_id_by_key(app.connection, "team-safety")),
        )

    first_result = fetch_once()
    assert first_result.page is None and first_result.unavailable_reason
    second_result = fetch_once()
    if status_code == 404:  # the examples are unknown there, the provider itself is fine
        assert second_result.page is not None and len(providers.sent_requests) == 2
    else:  # the request and its retry were refused, then the route is paused: the second call sends nothing
        assert second_result.page is None and len(providers.sent_requests) == 2


def test_a_post_never_follows_a_redirect(app):
    record_example_papers(app)

    def redirect(request: httpx.Request) -> httpx.Response:
        return httpx.Response(307, headers={"location": "https://api.semanticscholar.org/elsewhere"})

    providers = FakePaperProviders()
    providers.transport = httpx.MockTransport(redirect)
    with pytest.raises(SourceAccessDenied, match="redirect"):
        make_gateway(app, providers).recommendations([f"arxiv:{KNOWN_ARXIV_ID}"])
    assert [row["outcome"] for row in outbound_rows(app)] == ["redirect", "blocked"]


def test_request_methods_and_body_fields_must_match_the_rules(app, providers):
    gateway = make_gateway(app, providers)
    for unsafe_request in (
        ProviderRequest("openalex", "search", "/works", json_body=(("positivePaperIds", ("x",)),)),  # POST to a GET
        ProviderRequest("semanticscholar", "recommendations", "/recommendations/v1/papers/"),  # GET to a POST
        ProviderRequest(
            "semanticscholar", "recommendations", "/recommendations/v1/papers/", json_body=(("query", ("x",)),)
        ),
        ProviderRequest(
            "semanticscholar",
            "recommendations",
            "/recommendations/v1/papers/",
            json_body=(("positivePaperIds", ("ARXIV:1\nX",)),),
        ),
    ):
        with pytest.raises(SourceAccessDenied):
            gateway._execute(unsafe_request)
    assert providers.sent_requests == []
    rules_text = packaged_provider_rules_path().read_text()
    with pytest.raises(ConfigurationError, match="json_body_fields exactly when"):
        load_provider_access_rules(
            rules_text.replace('json_body_fields = ["positivePaperIds", "negativePaperIds"]', "")
        )


def test_recorded_recommendations_parse_and_merge_on_stated_identifiers_only(app):
    page = parse_recommendations(
        (FIXTURE_DIRECTORY / "semantic_scholar_recommendations.json").read_bytes(), "test:recorded"
    )
    assert len(page.records) == 5 and [record.provider_rank for record in page.records] == [1, 2, 3, 4, 5]
    linked = {record.provider_paper_id: record.linked_identifiers for record in page.records}
    assert linked["2f400a794365efc791e297537d807d085a6f65a8"] == ()  # only a CorpusId: no merge link
    assert linked["6592c5f57632483304238d7bfb6db1e50d90b2e9"] == (RawIdentifier("arxiv", "2611.41554"),)
    assert all(record.citation_count is not None for record in page.records)

    known_arxiv_paper = record_collected_paper(  # the same preprint: the recommendation's arXiv link is corroborated
        app.connection,
        replace(
            openalex_record("W4400000999", "test:public-route"),
            provider="arxiv",
            provider_paper_id="2611.41554v1",
            title=page.records[2].title,
            authors=page.records[2].authors,
        ),
    )
    merged = record_collected_paper(app.connection, page.records[2])
    assert merged.paper_id == known_arxiv_paper.paper_id
    assert load_citation_counts(app.connection, merged.paper_id) == {"semanticscholar": 0}
    standalone = record_collected_paper(app.connection, page.records[0])
    assert standalone.was_newly_created


def test_semantic_scholar_ids_are_normalized_and_validated():
    assert normalize_identifier("semanticscholar", "A" * 40) == NormalizedIdentifier("semanticscholar", "a" * 40)
    for invalid_value in ("a" * 39, "g" * 40, "../" + "a" * 37):
        with pytest.raises(SourceInputError):
            normalize_identifier("semanticscholar", invalid_value)


def test_only_the_collect_command_may_resolve_the_semantic_scholar_host(app):
    from paperwatch.interfaces.cli.main import select_egress_policy_for_command

    collector_policy = select_egress_policy_for_command("collect", app.config)
    assert collector_policy is not None
    assert collector_policy.refusal_reason_for_host_lookup("api.semanticscholar.org") is None
    for other_command in ("work", "report"):
        other_policy = select_egress_policy_for_command(other_command, app.config)
        assert other_policy is not None
        assert other_policy.refusal_reason_for_host_lookup("api.semanticscholar.org") is not None


@pytest.mark.parametrize("lifecycle_change", ["pause", "archive", "replace"])
def test_a_paused_archived_or_replaced_topic_sends_nothing_through_the_discovery_operations(
    app, providers, lifecycle_change
):
    from paperwatch.topics.topic_operations import TopicContent, archive_topic, pause_topic, replace_topic

    old_phrase_query_id = openalex_phrase_query_id(app)
    old_topic_id = topic_id_by_key(app.connection, "team-safety")
    if lifecycle_change == "pause":
        pause_topic(app.connection, "team-safety", created_by="test")
    elif lifecycle_change == "archive":
        archive_topic(app.connection, "team-safety", created_by="test")
    else:
        replace_topic(
            app.connection,
            "team-safety",
            TopicContent(question="A different question?", arxiv_categories=("cs.RO",)),
            created_by="test",
            public_queries=("multi-robot runtime assurance",),
        )
    record_example_papers(app)
    gateway = make_gateway(app, providers)  # built from the topics active now, as every collect run does

    with pytest.raises(SourceAccessDenied):
        gateway.semantic_search(old_phrase_query_id)  # the old topic's approved phrase is no longer in the catalog
    for refused_call in (
        lambda: gateway.recommendations([f"arxiv:{SEED_ONLY_ARXIV_ID}"]),  # its seeds stay private
        lambda: gateway.related_works(f"openalex:{SEED_ONLY_WORK_ID}"),
        lambda: gateway.citing_works(f"openalex:{SEED_ONLY_WORK_ID}", CitingWorksWindow()),
    ):
        with pytest.raises(SourceAccessDenied):
            refused_call()
    assert providers.sent_requests == []
    catalog_topic_ids = {query.topic_id for query in build_public_query_catalog(app.load_active_topics()).values()}
    assert old_topic_id not in catalog_topic_ids
    if lifecycle_change == "replace":  # the successor searches the same phrase under its own id
        new_topic_id = topic_id_by_key(app.connection, "team-safety")
        assert catalog_topic_ids == {new_topic_id} and new_topic_id != old_topic_id
