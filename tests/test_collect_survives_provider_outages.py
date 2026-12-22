"""A collect run survives every provider being down or paused: each stage that asks a provider stops its own work
for this run, says why, and leaves the rest for a later run, and every later stage still runs.

The home is set up so that every stage that can ask a provider has something to ask: a Zotero seed collection, an
example paper not yet catalogued (looked up by its identifier) and one that is (a seed to follow), a reading whose
references were not fetched yet, a requested research branch, approved phrases and a category, and a queued
reading waiting for its text. Every provider is paused, so the gateway refuses each request before sending it.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from typing import cast

from conftest import build_in_process_app, topic_id_by_key
from fake_paper_providers import PUBLIC_ADDRESS, FakeOpenAlexWork, FakePaperProviders

from paperwatch.app.context import provider_gateway_settings
from paperwatch.app.worker.work_cycle import WorkCycleOutcome, run_single_work_cycle
from paperwatch.core.clock import format_utc_timestamp, utc_now
from paperwatch.core.paper_records import CollectedPaperRecord, RawIdentifier
from paperwatch.interfaces.cli.commands.collect_command import run_collect_command
from paperwatch.providers.collector_credentials import CollectorCredentials
from paperwatch.providers.provider_gateway import ProviderGateway, provider_service_name
from paperwatch.providers.provider_rules import load_provider_access_rules, packaged_provider_rules_path
from paperwatch.providers.public_query_catalog import build_public_query_catalog
from paperwatch.storage.catalog import record_collected_paper
from paperwatch.storage.database import write_transaction
from paperwatch.storage.example_papers import ExamplePaperStatus, resolve_example_papers
from paperwatch.storage.promotions import promote_paper_directly_and_queue_review
from paperwatch.storage.service_health import record_service_pause_until, record_service_success

UNCATALOGUED_EXAMPLE = "arxiv:2401.01234"
TOPICS = f"""
[[topics]]
id = "team-safety"
question = "PRIVATE-QUESTION: which monitors keep robot teams safe?"
public_queries = ["joint robot plans"]
arxiv_categories = ["cs.RO"]
example_papers = ["{UNCATALOGUED_EXAMPLE}", "doi:10.1234/example"]
zotero_collections = ["ABCDEFGH"]
"""
PROVIDERS = ("arxiv", "openalex", "semanticscholar", "zotero")
GATEWAY_OPERATIONS = (
    "search",
    "poll_category_feed",
    "get_work",
    "get_works",
    "get_html",
    "get_text",
    "list_seed_items",
    "citing_works",
    "semantic_search",
    "related_works",
    "recommendations",
)


class OperationRecordingGateway(ProviderGateway):
    """The real gateway, noting which operation each stage asked for."""

    operations_asked: list[str]


def _recording(operation_name: str):
    def asked(self, *arguments, **keyword_arguments):
        self.operations_asked.append(operation_name)
        return getattr(ProviderGateway, operation_name)(self, *arguments, **keyword_arguments)

    return asked


for _operation_name in GATEWAY_OPERATIONS:
    setattr(OperationRecordingGateway, _operation_name, _recording(_operation_name))


def build_gateway(app, providers: FakePaperProviders) -> OperationRecordingGateway:
    gateway = OperationRecordingGateway(
        app.connection,
        provider_gateway_settings(app.config, app.load_active_topics()),
        credentials=CollectorCredentials({"zotero": {"api_key": "z" * 24, "library_id": "123456"}}),
        http_transport=providers.transport,
        provider_rules=load_provider_access_rules(packaged_provider_rules_path().read_text()),
        address_resolver=lambda host, port: [PUBLIC_ADDRESS],
        sleep_function=lambda seconds: None,
    )
    gateway.operations_asked = []
    return gateway


def record_openalex_paper(app, work_id: str, title: str, **fields) -> str:
    return record_collected_paper(
        app.connection,
        CollectedPaperRecord(
            provider="openalex",
            provider_paper_id=work_id,
            title=title,
            authors=("C. Synthetic",),
            abstract=f"SYNTHETIC abstract of {title}.",
            first_published_date="2024-03-01",
            latest_revision_date=None,
            source_version=None,
            discovery_route="test:openalex",
            **fields,
        ),
    ).paper_id


def read_every_queued_paper(app) -> None:
    for _cycle in range(20):
        if run_single_work_cycle(app, probe_paused_model_now=True).outcome == WorkCycleOutcome.NO_JOB_DUE:
            return
    raise AssertionError("the queue did not empty")


def request_a_research_branch(app) -> None:
    topic_id = topic_id_by_key(app.connection, "team-safety")
    query = next(
        query
        for query in build_public_query_catalog(app.load_active_topics()).values()
        if query.provider_name == "openalex" and query.query_kind == "keywords"
    )
    review_id = app.connection.execute("SELECT review_id FROM reviews").fetchone()[0]
    with write_transaction(app.connection):
        app.connection.execute(
            """INSERT INTO research_branches (branch_key, topic_id, query_id, window_first_date, window_last_date,
                   result_order, parent_review_id, gap_statement, branch_status, requested_at)
               VALUES (?, ?, ?, '1990-01-01', '1999-12-31', 'relevance', ?, 'Older work.', 'requested', ?)""",
            (f"{query.query_id}@1990-01-01..1999-12-31", topic_id, query.query_id, review_id, utc_now_text()),
        )


def utc_now_text() -> str:
    return format_utc_timestamp(utc_now())


def pause_every_provider(app) -> None:
    with write_transaction(app.connection):
        for provider_name in PROVIDERS:
            record_service_pause_until(
                app.connection, provider_service_name(provider_name), utc_now() + timedelta(hours=1), "synthetic outage"
            )


def test_collect_finishes_every_stage_while_every_provider_is_paused(tmp_path, capsys):
    stub_runtime = tmp_path / "fake-podman"
    stub_runtime.write_text("#!/bin/sh\nprintf 'extracted text'\n")
    stub_runtime.chmod(0o755)
    app = build_in_process_app(
        tmp_path / "home",
        topics_toml=TOPICS,
        config_replacements={
            "allow_lookup_by_seed_identifier = false": "allow_lookup_by_seed_identifier = true",
            'container_runtime = "podman"': f'container_runtime = "{stub_runtime}"',
            'image = ""': f'image = "{"ab" * 32}"',
        },
    )
    try:
        read_paper = record_openalex_paper(app, "W1", "Runtime monitoring of joint robot plans")
        assert promote_paper_directly_and_queue_review(app.connection, read_paper, max_attempts=3)
        read_every_queued_paper(app)  # a reading whose references are not fetched yet
        request_a_research_branch(app)
        record_openalex_paper(  # the catalogued example paper: a seed to follow by citations and recommendations
            app,
            "W5",
            "Example work on joint robot plans",
            requested_identifier=RawIdentifier("doi", "10.1234/example"),
        )
        waiting_for_text = record_collected_paper(
            app.connection,
            CollectedPaperRecord(
                provider="arxiv",
                provider_paper_id="2403.00001v1",
                title="Joint robot plans under a monitor",
                authors=("D. Synthetic",),
                abstract="SYNTHETIC abstract.",
                first_published_date=date(2024, 3, 1).isoformat(),
                latest_revision_date=None,
                source_version="v1",
                discovery_route="arxiv-feed:cs.RO",
            ),
        ).paper_id
        assert promote_paper_directly_and_queue_review(app.connection, waiting_for_text, max_attempts=3)
        pause_every_provider(app)
        providers = FakePaperProviders()
        gateway = build_gateway(app, providers)
        capsys.readouterr()

        namespace = argparse.Namespace(fixture_paths=None, skip_searches=False)
        assert run_collect_command(app, namespace, build_gateway=lambda: gateway) == 0

        output = capsys.readouterr().out
        assert providers.sent_requests == []  # every provider was paused: nothing left the machine
        assert set(gateway.operations_asked) >= {
            "list_seed_items",
            "get_work",
            "poll_category_feed",
            "search",
            "citing_works",
            "semantic_search",
            "related_works",
            "recommendations",
            "get_html",
            "get_text",
        }
        assert "1 still waiting: the provider is unavailable" in output
        assert "Source text:" in output and "Source cache:" in output  # the last stages ran
        [example_state] = [
            state
            for state in resolve_example_papers(app.connection, app.load_active_topics()[0])[1]
            if state.identifier == UNCATALOGUED_EXAMPLE
        ]
        assert example_state.status == ExamplePaperStatus.NOT_IN_CATALOG  # looked up again on a later run
    finally:
        app.close()


class OutOfRequestsGateway:
    def __init__(self, problem: Exception) -> None:
        self.problem = problem
        self.identifiers_asked: list[str] = []

    def get_work(self, identifier: str):
        self.identifiers_asked.append(identifier)
        raise self.problem


def test_the_first_provider_wide_problem_ends_the_example_lookups_of_this_run(tmp_path):
    from paperwatch.core.errors import ProviderUnavailable, SourceRequestBudgetExhausted
    from paperwatch.topics.seeds.example_lookup import look_up_example_papers

    app = build_in_process_app(
        tmp_path / "home", topics_toml=TOPICS.replace('"doi:10.1234/example"', '"doi:10.1234/another"')
    )
    try:
        for problem in (
            ProviderUnavailable("synthetic outage", provider_name="arxiv"),
            SourceRequestBudgetExhausted("synthetic: today's requests are used up"),
        ):
            gateway = OutOfRequestsGateway(problem)
            [line] = look_up_example_papers(
                app.connection,
                app.load_active_topics(),
                lookups_allowed=True,
                allow_network=True,
                build_gateway=lambda: cast(ProviderGateway, gateway),  # noqa: B023  # called at once, in this iteration
            )
            assert len(gateway.identifiers_asked) == 1  # not one request per waiting example
            assert "0 looked up and catalogued as seeds" in line and "2 still waiting" in line
            assert "synthetic" in line and "looked up on a later run" in line
    finally:
        app.close()


# --------------------------------------------------------------------------------------------------------------------
# One refused route costs the run only that route
# --------------------------------------------------------------------------------------------------------------------


def build_home_with_a_reading_and_a_seed(tmp_path):
    """A home whose collect run has a phrase to search semantically, a seed with related works, and a reading whose
    references are not fetched yet; the fake OpenAlex knows all of them."""
    app = build_in_process_app(
        tmp_path / "home",
        topics_toml=TOPICS,
        config_replacements={
            "allow_lookup_by_seed_identifier = false": "allow_lookup_by_seed_identifier = true",
            "minimum_parent_question_fit = 2": "minimum_parent_question_fit = 0",  # follow the synthetic reading
        },
    )
    read_paper = record_openalex_paper(app, "W1", "Runtime monitoring of joint robot plans")
    assert promote_paper_directly_and_queue_review(app.connection, read_paper, max_attempts=3)
    read_every_queued_paper(app)
    record_openalex_paper(
        app, "W5", "Example work on joint robot plans", requested_identifier=RawIdentifier("doi", "10.1234/example")
    )
    providers = FakePaperProviders(
        openalex_works=[
            FakeOpenAlexWork(
                "W1",
                "Runtime monitoring of joint robot plans",
                "SYNTHETIC.",
                date(2024, 3, 1),
                referenced_work_ids=("W2",),
            ),
            FakeOpenAlexWork("W2", "Older work on robot plan checking", "SYNTHETIC.", date(2015, 1, 1)),
            FakeOpenAlexWork(
                "W5",
                "Example work on joint robot plans",
                "SYNTHETIC.",
                date(2024, 3, 1),
                doi="10.1234/example",
                related_work_ids=("W6",),
            ),
            FakeOpenAlexWork("W6", "Related work on joint robot plans", "SYNTHETIC.", date(2023, 5, 1)),
        ]
    )
    return app, providers


def run_collect(app, gateway, capsys) -> str:
    capsys.readouterr()
    namespace = argparse.Namespace(fixture_paths=None, skip_searches=False)
    assert run_collect_command(app, namespace, build_gateway=lambda: gateway) == 0
    return capsys.readouterr().out


def line_starting(output: str, prefix: str) -> str:
    return next(line for line in output.splitlines() if line.strip().startswith(prefix))


def test_a_refused_semantic_search_does_not_stop_related_works_or_reference_following(tmp_path, capsys):
    app, providers = build_home_with_a_reading_and_a_seed(tmp_path)
    try:
        providers.semantic_search_statuses = [429, 429]  # refused, and refused again on the one retry
        output = run_collect(app, build_gateway(app, providers), capsys)

        semantic_line = line_starting(output, "Semantic search:")
        assert "0 of 1 due phrase searched" in semantic_line
        assert "OpenAlex semantic search is paused until" in semantic_line
        assert "other OpenAlex requests continue" in semantic_line
        assert "the next run after" in semantic_line and "picks up what was skipped" in semantic_line
        related_line = line_starting(output, "Related works [team-safety]:")
        assert "1 source," in related_line and "stopped" not in related_line
        references_line = line_starting(output, "References:")
        assert "1 fetched" in references_line and "stopped" not in references_line
        semantic_requests = [request for request in providers.sent_requests if "search.semantic" in request.url.params]
        assert len(semantic_requests) == 2  # the request and its one retry; the pause refused the rest locally
    finally:
        app.close()


def test_references_blocked_by_a_provider_pause_are_fetched_by_the_next_run(tmp_path, capsys):
    app, providers = build_home_with_a_reading_and_a_seed(tmp_path)
    try:
        gateway = build_gateway(app, providers)
        for _blocked_run in range(4):  # more runs than a paper's attempts: a pause does not use them up
            with write_transaction(app.connection):
                record_service_pause_until(
                    app.connection, provider_service_name("openalex"), utc_now() + timedelta(hours=1), "synthetic"
                )
            references_line = line_starting(run_collect(app, gateway, capsys), "References:")
            assert "0 fetched" in references_line and "1 blocked" in references_line
            assert "OpenAlex is paused until" in references_line and "picks up what was skipped" in references_line

        with write_transaction(app.connection):
            record_service_success(app.connection, provider_service_name("openalex"))  # the pause is over
        references_line = line_starting(run_collect(app, gateway, capsys), "References:")

        assert "1 fetched" in references_line and "0 blocked" in references_line
    finally:
        app.close()
