"""A record whose own request always fails is given up after its attempts; a record the gateway never asked about
(a pause in force, a used-up request budget or cost allowance) keeps its attempts and is asked by the next run.

The gateway's error says which of the two happened (`nothing_was_sent`), and the stages count attempts by that, not
by the error's type: a provider-wide error raised by the record's own request (HTTP 500, a timeout) pauses the
provider just like a pause in force, but only the former is the record's fault.
"""

from __future__ import annotations

from datetime import date, timedelta

import httpx
from conftest import build_in_process_app
from fake_paper_providers import PUBLIC_ADDRESS, FakeOpenAlexWork, FakePaperProviders
from test_collect_survives_provider_outages import (
    build_gateway,
    build_home_with_a_reading_and_a_seed,
    line_starting,
    read_every_queued_paper,
    record_openalex_paper,
    run_collect,
)

from paperwatch.app.context import provider_gateway_settings
from paperwatch.core.clock import utc_now
from paperwatch.core.errors import ProviderUnavailable, SourceRequestBudgetExhausted
from paperwatch.core.paper_records import CollectedPaperRecord, RawIdentifier
from paperwatch.core.scholarly_identifiers import normalize_identifier
from paperwatch.pipeline.discovery.citation_hops import MAXIMUM_REFERENCE_FETCH_ATTEMPTS
from paperwatch.providers.collector_credentials import CollectorCredentials
from paperwatch.providers.provider_gateway import ProviderGateway, provider_service_name
from paperwatch.providers.provider_pauses import nothing_was_sent
from paperwatch.providers.provider_rules import load_provider_access_rules, packaged_provider_rules_path
from paperwatch.storage.catalog import find_paper_id_by_identifier, record_collected_paper
from paperwatch.storage.database import write_transaction
from paperwatch.storage.promotions import promote_paper_directly_and_queue_review
from paperwatch.storage.service_health import record_service_pause_until

SECOND_READING_WORK = FakeOpenAlexWork(
    "W3", "Shielding joint robot plans at run time", "SYNTHETIC.", date(2024, 4, 1), referenced_work_ids=("W4",)
)
WORK_CITED_BY_THE_SECOND_READING = FakeOpenAlexWork("W4", "Older work on plan shields", "SYNTHETIC.", date(2016, 1, 1))


def build_home_with_two_readings(tmp_path):
    """The home of build_home_with_a_reading_and_a_seed, with a second reading (W3, citing W4) behind the first."""
    app, providers = build_home_with_a_reading_and_a_seed(tmp_path)
    second_reading = record_openalex_paper(app, "W3", SECOND_READING_WORK.title)
    assert promote_paper_directly_and_queue_review(app.connection, second_reading, max_attempts=3)
    read_every_queued_paper(app)
    providers.openalex_works += [SECOND_READING_WORK, WORK_CITED_BY_THE_SECOND_READING]
    return app, providers


def answer_500_for_one_work(providers: FakePaperProviders, failing_path: str) -> list[httpx.Request]:
    """Make the fake OpenAlex answer HTTP 500 (never retried; pauses the provider) to every request for one work.
    Returns the list the requests for that work are appended to."""
    requests_for_the_failing_work: list[httpx.Request] = []
    answer_normally = providers.transport

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.openalex.org" and request.url.path == failing_path:
            requests_for_the_failing_work.append(request)
            return httpx.Response(500, headers={"content-type": "text/plain"}, stream=httpx.ByteStream(b""))
        return answer_normally.handle_request(request)

    providers.transport = httpx.MockTransport(respond)
    return requests_for_the_failing_work


def end_every_pause(app) -> None:
    """Time passes between two runs: every pause an earlier run caused has ended."""
    with write_transaction(app.connection):
        app.connection.execute("UPDATE service_state SET paused_until = NULL")


def reference_fetch_of(app, work_id: str):
    paper_id = find_paper_id_by_identifier(app.connection, normalize_identifier("openalex", work_id))
    return app.connection.execute(
        "SELECT fetch_status, attempts FROM reference_fetches WHERE citing_paper_id = ?", (paper_id,)
    ).fetchone()


def test_a_paper_whose_own_lookup_always_fails_is_given_up_and_the_papers_behind_it_are_fetched(tmp_path, capsys):
    app, providers = build_home_with_two_readings(tmp_path)
    try:
        requests_for_w1 = answer_500_for_one_work(providers, "/works/W1")
        gateway = build_gateway(app, providers)
        outputs = []
        for _run in range(6):
            end_every_pause(app)
            outputs.append(run_collect(app, gateway, capsys))

        failing_fetch = reference_fetch_of(app, "W1")
        assert failing_fetch["fetch_status"] == "blocked"
        assert failing_fetch["attempts"] == MAXIMUM_REFERENCE_FETCH_ATTEMPTS  # given up
        assert len(requests_for_w1) == MAXIMUM_REFERENCE_FETCH_ATTEMPTS  # not asked again once given up
        assert reference_fetch_of(app, "W3")["fetch_status"] == "fetched"  # the paper behind it
        assert find_paper_id_by_identifier(app.connection, normalize_identifier("openalex", "W4")) is not None
        last_run = outputs[-1]
        assert "stopped" not in line_starting(last_run, "References:")
        core_references_line = line_starting(last_run, "Core references")
        assert "stopped" not in core_references_line and "paused" not in core_references_line
        paused_until = app.connection.execute(
            "SELECT paused_until FROM service_state WHERE service = ?", (provider_service_name("openalex"),)
        ).fetchone()["paused_until"]
        assert paused_until is None  # the last run paused nothing
    finally:
        app.close()


def use_up_openalex_request_budget(app) -> None:
    with write_transaction(app.connection):
        app.connection.execute(
            """INSERT INTO provider_request_budgets (provider_name, budget_date, requests_reserved,
                   next_request_allowed_epoch) VALUES ('openalex', ?, 1000000000, 0)
               ON CONFLICT(provider_name, budget_date) DO UPDATE SET requests_reserved = 1000000000""",
            (utc_now().date().isoformat(),),
        )


def use_up_openalex_lists_cost_allowance(app) -> None:
    with write_transaction(app.connection):
        app.connection.execute(
            """INSERT INTO provider_cost_spending (provider_name, budget_date, cost_pool, cost_spent)
                   VALUES ('openalex', ?, 'lists', 1000000.0)
               ON CONFLICT(provider_name, budget_date, cost_pool) DO UPDATE SET cost_spent = 1000000.0""",
            (utc_now().date().isoformat(),),
        )


def give_the_day_its_budget_back(app) -> None:
    with write_transaction(app.connection):
        app.connection.execute("DELETE FROM provider_request_budgets WHERE provider_name = 'openalex'")
        app.connection.execute("DELETE FROM provider_cost_spending WHERE provider_name = 'openalex'")


def test_references_blocked_by_a_used_up_request_budget_keep_their_attempts_and_are_fetched_later(tmp_path, capsys):
    app, providers = build_home_with_a_reading_and_a_seed(tmp_path)
    try:
        gateway = build_gateway(app, providers)
        for _blocked_run in range(MAXIMUM_REFERENCE_FETCH_ATTEMPTS + 1):
            use_up_openalex_request_budget(app)
            references_line = line_starting(run_collect(app, gateway, capsys), "References:")
            assert "0 fetched" in references_line and "1 blocked" in references_line
            assert "daily request budget" in references_line
        assert reference_fetch_of(app, "W1")["attempts"] == 0

        give_the_day_its_budget_back(app)
        references_line = line_starting(run_collect(app, gateway, capsys), "References:")

        assert "1 fetched" in references_line and "0 blocked" in references_line
    finally:
        app.close()


def test_references_blocked_by_a_used_up_cost_allowance_keep_their_attempts_and_are_fetched_later(tmp_path, capsys):
    app, providers = build_home_with_a_reading_and_a_seed(tmp_path)
    try:
        gateway = build_gateway(app, providers)
        for _blocked_run in range(MAXIMUM_REFERENCE_FETCH_ATTEMPTS + 1):
            use_up_openalex_lists_cost_allowance(app)
            references_line = line_starting(run_collect(app, gateway, capsys), "References:")
            assert "0 fetched" in references_line and "1 blocked" in references_line
            assert "cost allowance" in references_line
        assert reference_fetch_of(app, "W1")["attempts"] == 0

        give_the_day_its_budget_back(app)
        references_line = line_starting(run_collect(app, gateway, capsys), "References:")

        assert "1 fetched" in references_line and "0 blocked" in references_line
    finally:
        app.close()


def test_an_openalex_id_lookup_that_always_fails_waits_before_it_is_sent_again(tmp_path, capsys):
    """A seed without a known OpenAlex id is looked up for the citing-works and related-works stages; when that
    lookup fails it is not repeated on the next run, so it cannot pause OpenAlex and stop both stages every run."""
    app = build_in_process_app(
        tmp_path / "home",
        topics_toml="""
[[topics]]
id = "team-safety"
question = "PRIVATE-QUESTION: which monitors keep robot teams safe?"
example_papers = ["doi:10.1234/no-openalex-id-yet"]
""",
        config_replacements={"allow_lookup_by_seed_identifier = false": "allow_lookup_by_seed_identifier = true"},
    )
    try:
        record_collected_paper(
            app.connection,
            CollectedPaperRecord(
                provider="arxiv",
                provider_paper_id="2403.00002v1",
                title="Example work without an OpenAlex id",
                authors=("C. Synthetic",),
                abstract="SYNTHETIC abstract.",
                first_published_date="2024-03-01",
                latest_revision_date=None,
                source_version="v1",
                discovery_route="test:arxiv",
                requested_identifier=RawIdentifier("doi", "10.1234/no-openalex-id-yet"),
            ),
        )
        providers = FakePaperProviders()
        requests_for_the_seed = answer_500_for_one_work(providers, "/works/doi:10.1234/no-openalex-id-yet")
        gateway = build_gateway(app, providers)
        for _run in range(3):
            end_every_pause(app)
            run_collect(app, gateway, capsys)

        assert len(requests_for_the_seed) == 1
    finally:
        app.close()


# --------------------------------------------------------------------------------------------------------------------
# The gateway says whether anything was sent
# --------------------------------------------------------------------------------------------------------------------


def build_plain_gateway(app, providers: FakePaperProviders) -> ProviderGateway:
    return ProviderGateway(
        app.connection,
        provider_gateway_settings(app.config, app.load_active_topics()),
        credentials=CollectorCredentials({}),
        http_transport=providers.transport,
        provider_rules=load_provider_access_rules(packaged_provider_rules_path().read_text()),
        address_resolver=lambda host, port: [PUBLIC_ADDRESS],
        sleep_function=lambda seconds: None,
    )


def problem_of_asking_for_w1(gateway: ProviderGateway) -> ProviderUnavailable | SourceRequestBudgetExhausted:
    try:
        gateway.get_work("openalex:W1")
    except (ProviderUnavailable, SourceRequestBudgetExhausted) as problem:
        return problem
    raise AssertionError("the request succeeded")


def test_the_gateway_says_nothing_was_sent_only_when_it_refused_the_request_before_sending_it(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    try:
        record_openalex_paper(app, "W1", "Runtime monitoring of joint robot plans")
        providers = FakePaperProviders(
            openalex_works=[FakeOpenAlexWork("W1", "Runtime monitoring of joint robot plans", "S.", date(2024, 3, 1))]
        )
        gateway = build_plain_gateway(app, providers)

        providers.statuses_before_success[("api.openalex.org", "/works/W1")] = [500]
        sent_and_failed = problem_of_asking_for_w1(gateway)  # and this pauses OpenAlex
        assert isinstance(sent_and_failed, ProviderUnavailable) and not nothing_was_sent(sent_and_failed)

        requests_before = len(providers.sent_requests)
        refused_by_the_pause = problem_of_asking_for_w1(gateway)
        assert len(providers.sent_requests) == requests_before
        assert isinstance(refused_by_the_pause, ProviderUnavailable) and nothing_was_sent(refused_by_the_pause)

        end_every_pause(app)
        providers.statuses_before_success[("api.openalex.org", "/works/W1")] = [503, 503]
        refused_twice = problem_of_asking_for_w1(gateway)  # the request and its one retry
        assert len(providers.sent_requests) == requests_before + 2
        assert not nothing_was_sent(refused_twice)

        end_every_pause(app)
        use_up_openalex_request_budget(app)
        out_of_budget = problem_of_asking_for_w1(gateway)
        assert isinstance(out_of_budget, SourceRequestBudgetExhausted) and nothing_was_sent(out_of_budget)
        assert len(providers.sent_requests) == requests_before + 2
    finally:
        app.close()


def test_a_pause_that_starts_before_the_retry_still_counts_the_sent_request(tmp_path):
    """Another process pauses the route while the gateway waits to retry: the first request was sent, so the error
    does not claim that nothing was sent."""
    app = build_in_process_app(tmp_path / "home")
    try:
        record_openalex_paper(app, "W1", "Runtime monitoring of joint robot plans")
        providers = FakePaperProviders()
        providers.statuses_before_success[("api.openalex.org", "/works/W1")] = [503]

        def pause_openalex_meanwhile(seconds: float) -> None:
            with write_transaction(app.connection):
                record_service_pause_until(
                    app.connection, provider_service_name("openalex"), utc_now() + timedelta(hours=1), "synthetic"
                )

        gateway = ProviderGateway(
            app.connection,
            provider_gateway_settings(app.config, app.load_active_topics()),
            credentials=CollectorCredentials({}),
            http_transport=providers.transport,
            provider_rules=load_provider_access_rules(packaged_provider_rules_path().read_text()),
            address_resolver=lambda host, port: [PUBLIC_ADDRESS],
            sleep_function=pause_openalex_meanwhile,
        )
        problem = problem_of_asking_for_w1(gateway)

        assert len(providers.sent_requests) == 1
        assert isinstance(problem, ProviderUnavailable) and not nothing_was_sent(problem)
    finally:
        app.close()
