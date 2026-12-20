"""How the gateway treats a provider that refuses a request: spacing that holds per operation, one patient retry,
and a pause of only what was refused.

Offline: the fake providers answer, a controlled clock replaces "now" in the gateway and the request ledger, and
the gateway's sleep function advances that clock instead of sleeping.
"""

from __future__ import annotations

import sqlite3
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from conftest import build_in_process_app, topic_id_by_key
from fake_paper_providers import PUBLIC_ADDRESS, FakePaperProviders

from paperwatch.app.context import provider_gateway_settings
from paperwatch.core import clock
from paperwatch.core.errors import ProviderUnavailable, SourceRequestBudgetExhausted
from paperwatch.core.paper_records import CollectedPaperRecord
from paperwatch.providers.collector_credentials import CollectorCredentials
from paperwatch.providers.provider_gateway import ProviderGateway
from paperwatch.providers.provider_requests import CitingWorksWindow
from paperwatch.providers.provider_rules import load_provider_access_rules, packaged_provider_rules_path
from paperwatch.providers.public_query_catalog import build_public_query_catalog
from paperwatch.storage.catalog import record_collected_paper
from paperwatch.storage.database import open_initialized_database
from paperwatch.storage.outbound_ledger import reserve_provider_request

TOPICS = """
[[topics]]
id = "team-safety"
question = "PRIVATE-QUESTION: which hidden assumption breaks a joint robot plan?"
public_queries = ["multi-robot runtime assurance"]
arxiv_categories = ["cs.RO"]
"""
KNOWN_WORK_ID = "W4400000001"
START = datetime(2026, 11, 19, 1, 54, 0, tzinfo=UTC)


@dataclass
class SteppedClock:
    """'Now' for the gateway and the ledger; sleeping advances it, and every request takes a little time."""

    moment: datetime = START
    slept: list[float] = field(default_factory=list)

    def __call__(self) -> datetime:
        return self.moment

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.moment += timedelta(seconds=seconds)

    def advance(self, **time_delta: float) -> None:
        self.moment += timedelta(**time_delta)


@pytest.fixture
def stepped_clock(monkeypatch) -> SteppedClock:
    controlled = SteppedClock()
    original_utc_now = clock.utc_now
    for module in list(sys.modules.values()):
        if getattr(module, "__name__", "").startswith("paperwatch") and getattr(module, "utc_now", None) is (
            original_utc_now
        ):
            monkeypatch.setattr(module, "utc_now", controlled)
    return controlled


@pytest.fixture
def app(tmp_path, stepped_clock):
    test_app = build_in_process_app(tmp_path / "home", topics_toml=TOPICS)
    record_collected_paper(
        test_app.connection,
        CollectedPaperRecord(
            provider="openalex",
            provider_paper_id=KNOWN_WORK_ID,
            title="Synthetic known work",
            authors=("C. Synthetic",),
            abstract="SYNTHETIC.",
            first_published_date="2024-01-01",
            latest_revision_date=None,
            source_version=None,
            discovery_route="test:public-route",
        ),
    )
    yield test_app
    test_app.close()


@dataclass
class ScriptedOpenAlex:
    """The fake providers, plus statuses answered to the next requests of one OpenAlex operation (by its marker
    parameter), and the moment each request was sent."""

    providers: FakePaperProviders
    stepped_clock: SteppedClock
    scripted: dict[str, list[httpx.Response]] = field(default_factory=dict)
    sent: list[tuple[str, datetime]] = field(default_factory=list)

    def respond(self, request: httpx.Request) -> httpx.Response:
        operation = operation_of(request)
        self.sent.append((operation, self.stepped_clock()))
        self.stepped_clock.advance(seconds=0.05)  # the request itself takes a moment
        if self.scripted.get(operation):
            self.providers.sent_requests.append(request)
            return self.scripted[operation].pop(0)
        return self.providers.transport.handle_request(request)

    def operations_sent(self) -> list[str]:
        return [operation for operation, _ in self.sent]


def operation_of(request: httpx.Request) -> str:
    if "search.semantic" in request.url.params:
        return "semantic_search"
    if "related_to" in request.url.params.get("filter", ""):
        return "related_works"
    if "cites" in request.url.params.get("filter", ""):
        return "citing_works"
    if request.url.path.startswith("/works/"):
        return "get_work"
    return "search"


def refusal(status_code: int, headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(
        status_code, headers={"content-type": "text/plain", **(headers or {})}, stream=httpx.ByteStream(b"")
    )


@pytest.fixture
def openalex(stepped_clock) -> ScriptedOpenAlex:
    return ScriptedOpenAlex(FakePaperProviders(current_time=stepped_clock), stepped_clock)


def make_gateway(app, openalex: ScriptedOpenAlex, *, rules_text: str | None = None) -> ProviderGateway:
    return ProviderGateway(
        app.connection,
        provider_gateway_settings(app.config, app.load_active_topics()),
        credentials=CollectorCredentials(),
        provider_rules=load_provider_access_rules(rules_text or packaged_provider_rules_path().read_text()),
        http_transport=httpx.MockTransport(openalex.respond),
        address_resolver=lambda host, port: [PUBLIC_ADDRESS],
        sleep_function=openalex.stepped_clock.sleep,
    )


def phrase_query_id(app) -> str:
    topic_id = topic_id_by_key(app.connection, "team-safety")
    return next(
        query_id
        for query_id in build_public_query_catalog(app.load_active_topics())
        if query_id.startswith(f"{topic_id}:openalex:keywords:")
    )


def outbound_rows(app) -> list[sqlite3.Row]:
    return app.connection.execute("SELECT * FROM outbound_requests ORDER BY started_at, rowid").fetchall()


def requests_reserved_today(app, provider_name: str = "openalex") -> int:
    row = app.connection.execute(
        "SELECT SUM(requests_reserved) FROM provider_request_budgets WHERE provider_name = ?", (provider_name,)
    ).fetchone()
    return int(row[0] or 0)


def service_row(app, service: str) -> Any:
    return app.connection.execute("SELECT * FROM service_state WHERE service = ?", (service,)).fetchone()


def is_paused(app, service: str) -> bool:
    row = service_row(app, service)
    return row is not None and row["paused_until"] is not None


# --------------------------------------------------------------------------------------------------------------------
# A refused request pauses only what was refused
# --------------------------------------------------------------------------------------------------------------------


def test_a_refused_semantic_search_leaves_the_other_openalex_operations_running(app, openalex):
    openalex.scripted["semantic_search"] = [refusal(429), refusal(429)]
    gateway = make_gateway(app, openalex)
    with pytest.raises(ProviderUnavailable):
        gateway.semantic_search(phrase_query_id(app))

    gateway.related_works(f"openalex:{KNOWN_WORK_ID}")  # another OpenAlex operation still answers

    assert openalex.operations_sent() == ["semantic_search", "semantic_search", "related_works"]
    assert not is_paused(app, "provider:openalex")


def test_a_paused_operation_is_refused_locally_and_says_what_continues(app, openalex):
    openalex.scripted["semantic_search"] = [refusal(429), refusal(429)]
    gateway = make_gateway(app, openalex)
    with pytest.raises(ProviderUnavailable):
        gateway.semantic_search(phrase_query_id(app))

    with pytest.raises(ProviderUnavailable) as local_refusal:
        gateway.semantic_search(phrase_query_id(app))

    assert openalex.operations_sent() == ["semantic_search", "semantic_search"]  # nothing more was sent
    message = str(local_refusal.value)
    assert "OpenAlex semantic search is paused until" in message
    assert "1 refusal (HTTP 429)" in message and "other OpenAlex requests continue" in message
    operation_row = service_row(app, "provider:openalex/semantic_search")
    assert operation_row is not None and operation_row["consecutive_failures"] == 1


def test_a_second_operation_refused_while_one_is_paused_pauses_the_whole_provider(app, openalex):
    openalex.scripted["semantic_search"] = [refusal(429), refusal(429)]
    openalex.scripted["related_works"] = [refusal(429), refusal(429)]
    gateway = make_gateway(app, openalex)
    with pytest.raises(ProviderUnavailable):
        gateway.semantic_search(phrase_query_id(app))
    with pytest.raises(ProviderUnavailable):
        gateway.related_works(f"openalex:{KNOWN_WORK_ID}")

    with pytest.raises(ProviderUnavailable, match="OpenAlex is paused until"):
        gateway.citing_works(f"openalex:{KNOWN_WORK_ID}", CitingWorksWindow())

    assert openalex.operations_sent().count("citing_works") == 0
    assert service_row(app, "provider:openalex")["paused_until"] is not None


def test_a_refusal_that_reports_no_allowance_left_pauses_the_provider_until_the_next_utc_day(app, openalex):
    openalex.scripted["semantic_search"] = [refusal(429, {"X-RateLimit-Remaining-USD": "0"})]
    gateway = make_gateway(app, openalex)
    with pytest.raises(ProviderUnavailable):
        gateway.semantic_search(phrase_query_id(app))

    assert openalex.operations_sent() == ["semantic_search"]  # no retry: the day's allowance is gone
    assert service_row(app, "provider:openalex")["paused_until"] == "2026-11-20T00:00:00Z"
    with pytest.raises(ProviderUnavailable):
        gateway.related_works(f"openalex:{KNOWN_WORK_ID}")


def test_a_success_of_the_operation_ends_its_pause_and_resets_its_failures(app, openalex):
    openalex.scripted["semantic_search"] = [refusal(429), refusal(429)]
    gateway = make_gateway(app, openalex)
    with pytest.raises(ProviderUnavailable):
        gateway.semantic_search(phrase_query_id(app))
    openalex.stepped_clock.advance(minutes=10)

    gateway.semantic_search(phrase_query_id(app))

    operation_row = service_row(app, "provider:openalex/semantic_search")
    assert operation_row["paused_until"] is None and operation_row["consecutive_failures"] == 0


def test_a_success_does_not_create_health_rows_for_operations_that_never_failed(app, openalex):
    make_gateway(app, openalex).related_works(f"openalex:{KNOWN_WORK_ID}")
    assert service_row(app, "provider:openalex/related_works") is None


# --------------------------------------------------------------------------------------------------------------------
# One patient retry before anything is paused
# --------------------------------------------------------------------------------------------------------------------


def test_a_refusal_followed_by_success_is_retried_once_without_a_pause(app, openalex):
    openalex.scripted["semantic_search"] = [refusal(429)]
    gateway = make_gateway(app, openalex)

    gateway.semantic_search(phrase_query_id(app))

    assert openalex.operations_sent() == ["semantic_search", "semantic_search"]
    assert [row["status_code"] for row in outbound_rows(app)] == [429, 200]  # each attempt is its own log row
    assert requests_reserved_today(app) == 2  # the retry counts against the day's budget
    assert service_row(app, "provider:openalex/semantic_search") is None
    assert not is_paused(app, "provider:openalex")
    assert openalex.sent[1][1] - openalex.sent[0][1] >= timedelta(seconds=2.0)


def test_the_retry_waits_for_a_short_retry_after(app, openalex):
    openalex.scripted["semantic_search"] = [refusal(429, {"Retry-After": "5"})]
    gateway = make_gateway(app, openalex)

    gateway.semantic_search(phrase_query_id(app))

    assert 5.0 in openalex.stepped_clock.slept
    assert openalex.sent[1][1] - openalex.sent[0][1] >= timedelta(seconds=5)


def test_a_long_retry_after_is_not_retried_and_pauses_for_that_long(app, openalex):
    openalex.scripted["semantic_search"] = [refusal(429, {"Retry-After": "600"})]
    gateway = make_gateway(app, openalex)
    with pytest.raises(ProviderUnavailable):
        gateway.semantic_search(phrase_query_id(app))

    assert openalex.operations_sent() == ["semantic_search"]
    paused_until = clock.parse_utc_timestamp(service_row(app, "provider:openalex/semantic_search")["paused_until"])
    assert paused_until - openalex.stepped_clock() >= timedelta(seconds=599)


def test_a_bad_gateway_answer_followed_by_success_is_retried_once(app, openalex):
    openalex.scripted["related_works"] = [refusal(502)]
    make_gateway(app, openalex).related_works(f"openalex:{KNOWN_WORK_ID}")
    assert openalex.operations_sent() == ["related_works", "related_works"]
    assert not is_paused(app, "provider:openalex")


def test_two_bad_gateway_answers_pause_the_whole_provider(app, openalex):
    openalex.scripted["related_works"] = [refusal(502), refusal(502)]
    gateway = make_gateway(app, openalex)
    with pytest.raises(ProviderUnavailable):
        gateway.related_works(f"openalex:{KNOWN_WORK_ID}")
    with pytest.raises(ProviderUnavailable, match="OpenAlex is paused until"):
        gateway.semantic_search(phrase_query_id(app))
    assert openalex.operations_sent() == ["related_works", "related_works"]


@pytest.mark.parametrize("status_code", [401, 403, 500])
def test_credential_problems_and_internal_errors_are_not_retried(app, openalex, status_code):
    openalex.scripted["related_works"] = [refusal(status_code)]
    gateway = make_gateway(app, openalex)
    with pytest.raises(ProviderUnavailable):
        gateway.related_works(f"openalex:{KNOWN_WORK_ID}")
    assert openalex.operations_sent() == ["related_works"]
    assert service_row(app, "provider:openalex")["paused_until"] is not None


def test_the_retry_is_bound_by_the_daily_request_budget(app, openalex):
    rules_text = (
        packaged_provider_rules_path()
        .read_text()
        .replace("daily_request_budget_without_credential = 900", "daily_request_budget_without_credential = 1")
    )
    openalex.scripted["related_works"] = [refusal(503)]
    gateway = make_gateway(app, openalex, rules_text=rules_text)
    with pytest.raises(SourceRequestBudgetExhausted):
        gateway.related_works(f"openalex:{KNOWN_WORK_ID}")
    assert openalex.operations_sent() == ["related_works"]


# --------------------------------------------------------------------------------------------------------------------
# Spacing that holds per operation
# --------------------------------------------------------------------------------------------------------------------


def test_semantic_searches_stay_their_own_spacing_apart_with_list_requests_in_between(app, openalex):
    gateway = make_gateway(app, openalex)
    gateway.semantic_search(phrase_query_id(app))
    gateway.related_works(f"openalex:{KNOWN_WORK_ID}")
    gateway.semantic_search(phrase_query_id(app))

    semantic_sends = [moment for operation, moment in openalex.sent if operation == "semantic_search"]
    assert semantic_sends[1] - semantic_sends[0] >= timedelta(seconds=1.5)
    list_send = next(moment for operation, moment in openalex.sent if operation == "related_works")
    assert list_send - semantic_sends[0] < timedelta(seconds=1.0)  # the list request did not wait for it


def test_operation_spacing_is_shared_by_two_connections_to_the_same_ledger(app, stepped_clock):
    other_connection = open_initialized_database(app.config.database_path)
    try:
        first = reserve_provider_request(
            app.connection,
            provider_name="openalex",
            operation="semantic_search",
            daily_request_budget=900,
            minimum_seconds_between_requests=0.2,
            operation_minimum_seconds_between_requests=1.5,
        )
        between = reserve_provider_request(
            other_connection,
            provider_name="openalex",
            operation="related_works",
            daily_request_budget=900,
            minimum_seconds_between_requests=0.2,
        )
        second = reserve_provider_request(
            other_connection,
            provider_name="openalex",
            operation="semantic_search",
            daily_request_budget=900,
            minimum_seconds_between_requests=0.2,
            operation_minimum_seconds_between_requests=1.5,
        )
    finally:
        other_connection.close()
    assert first.wait_seconds == 0.0
    assert between.wait_seconds == pytest.approx(0.2)
    assert second.wait_seconds == pytest.approx(1.5)


# --------------------------------------------------------------------------------------------------------------------
# What status, doctor and the daily report say about an operation pause
# --------------------------------------------------------------------------------------------------------------------


def test_status_doctor_and_the_report_name_the_paused_operation_and_what_continues(app, openalex, capsys):
    # The command functions are called in this process without `main`, which would arm the egress guard for every
    # later test in the process.
    import argparse

    from paperwatch.interfaces.cli.commands.doctor_command import run_doctor_command
    from paperwatch.interfaces.cli.commands.status_command import run_status_command
    from paperwatch.pipeline.reporting import report_snapshot

    openalex.scripted["semantic_search"] = [refusal(429), refusal(429)]
    with pytest.raises(ProviderUnavailable):
        make_gateway(app, openalex).semantic_search(phrase_query_id(app))
    [outage_line] = report_snapshot._describe_source_outages(
        app.connection, ("2026-11-18T23:59:00Z", clock.format_utc_timestamp(openalex.stepped_clock()))
    )
    capsys.readouterr()

    assert "OpenAlex semantic search only" in outage_line and "other OpenAlex requests continued" in outage_line
    assert "unavailable at the cutoff" in outage_line
    expected = (
        "OpenAlex semantic search is paused until 2026-11-19T01:59:03Z after 1 refusal (HTTP 429); other OpenAlex"
    )
    for sections in ([], ["providers"], ["collection"]):
        run_status_command(app, argparse.Namespace(sections=sections, show_everything=False))
        assert expected in capsys.readouterr().out, sections
    run_doctor_command(app, argparse.Namespace(live=False))
    assert expected in capsys.readouterr().out
