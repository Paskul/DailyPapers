"""The expansion routes of `collect`: citing works, semantic search, and papers similar to seeds.

Each test runs a whole `collect` against tests/fake_paper_providers.py and checks what was catalogued and, above all,
what was sent: a private seed and a paused or archived topic send nothing, and only approved phrases and public
identifiers leave the machine.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import pytest
from conftest import build_in_process_app, topic_id_by_key
from fake_paper_providers import PUBLIC_ADDRESS, FakeOpenAlexWork, FakePaperProviders, FakeSemanticScholarPaper

from paperwatch.app.context import provider_gateway_settings
from paperwatch.core import clock
from paperwatch.core.clock import format_utc_timestamp
from paperwatch.core.paper_records import CollectedPaperRecord, RawIdentifier
from paperwatch.core.scholarly_identifiers import normalize_identifier
from paperwatch.interfaces.cli.commands.collect_command import run_collect_command
from paperwatch.providers.collector_credentials import CollectorCredentials
from paperwatch.providers.provider_gateway import ProviderGateway
from paperwatch.providers.provider_rules import load_provider_access_rules, packaged_provider_rules_path
from paperwatch.storage.catalog import find_paper_id_by_identifier, load_discovery_routes, record_collected_paper
from paperwatch.storage.database import write_transaction
from paperwatch.storage.discovery_route_runs import RouteRun, load_route_run
from paperwatch.storage.expansion_sources import list_well_rated_reviewed_papers
from paperwatch.storage.source_checkpoints import load_existing_source_checkpoint
from paperwatch.topics.topic_operations import add_example_paper, pause_topic

PHRASE = "runtime assurance"
PRIVATE_QUESTION = "PRIVATE-QUESTION: which monitors keep robot teams safe near people?"
TOPICS = f"""
[[topics]]
id = "team-safety"
question = "{PRIVATE_QUESTION}"
public_queries = ["{PHRASE}"]
arxiv_categories = ["cs.RO"]
"""
TWO_TOPICS = (
    TOPICS
    + """
[[topics]]
id = "proof-tools"
question = "PRIVATE-QUESTION: which proof assistants check controllers?"
public_queries = ["proof assistant"]
arxiv_categories = ["cs.LO"]
"""
)
START = datetime(2026, 12, 14, 11, 0, tzinfo=UTC)
SEED_WORK = "W100"
SEED_DOI = "10.5555/seed.one"


class ControlledClock:
    def __init__(self, moment: datetime) -> None:
        self.moment = moment

    def __call__(self) -> datetime:
        return self.moment

    def advance(self, **time_delta) -> None:
        self.moment += timedelta(**time_delta)


@pytest.fixture
def test_clock(monkeypatch) -> ControlledClock:
    controlled_clock = ControlledClock(START)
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


# A seed is used on the expansion routes only with seed lookups allowed, whether or not a public route found it.
SEED_LOOKUPS_ON = ("false", "true")  # allow_lookup_by_seed_identifier: from the default to true


def open_app(tmp_path, topics_toml: str = TOPICS, **config_values):
    replacements = {f"{key} = {default}": f"{key} = {value}" for key, (default, value) in config_values.items()}
    return build_in_process_app(tmp_path / "home", topics_toml=topics_toml, config_replacements=replacements)


def collect(app, providers: FakePaperProviders) -> None:
    rules_text = packaged_provider_rules_path().read_text()
    gateway = ProviderGateway(
        app.connection,
        provider_gateway_settings(app.config, app.load_active_topics()),
        credentials=CollectorCredentials(),
        http_transport=providers.transport,
        provider_rules=load_provider_access_rules(rules_text),
        address_resolver=lambda host, port: [PUBLIC_ADDRESS],
        sleep_function=lambda seconds: None,
    )
    namespace = argparse.Namespace(fixture_paths=None, skip_searches=False)
    assert run_collect_command(app, namespace, build_gateway=lambda: gateway) == 0


def citing_works_of(cited_work: str, count: int, *, first_day: date = date(2026, 6, 1)) -> list[FakeOpenAlexWork]:
    return [
        FakeOpenAlexWork(
            work_id=f"W{9000 + index}{cited_work[1:]}",
            title=f"Synthetic citing work {index} of {cited_work}",
            abstract="SYNTHETIC abstract of a citing work.",
            publication_date=first_day - timedelta(days=index),
            referenced_work_ids=(cited_work,),
        )
        for index in range(count)
    ]


def catalog_public_seed(app, topic_key: str = "team-safety", *, work_id: str = SEED_WORK, doi: str = SEED_DOI) -> str:
    """An example paper of the topic that a public route (a recent OpenAlex window) also found."""
    add_example_paper(app.connection, topic_key, f"doi:{doi}", added_by="test")
    return _catalog_openalex_record(app, work_id, doi, route="openalex-recent:some-query")


def catalog_private_seed(app, topic_key: str = "team-safety", *, work_id: str = SEED_WORK, doi: str = SEED_DOI) -> str:
    """An example paper known only from the topic's own example lookup (a private seed route)."""
    add_example_paper(app.connection, topic_key, f"doi:{doi}", added_by="test")
    topic_id = topic_id_by_key(app.connection, topic_key)
    return _catalog_openalex_record(app, work_id, doi, route=f"topic-example:{topic_id}")


def _catalog_openalex_record(app, work_id: str, doi: str, *, route: str) -> str:
    return record_collected_paper(
        app.connection,
        CollectedPaperRecord(
            provider="openalex",
            provider_paper_id=work_id,
            title=f"Synthetic seed {work_id}",
            authors=("A. Synthetic",),
            abstract="SYNTHETIC abstract of a seed paper.",
            first_published_date="2020-05-01",
            latest_revision_date=None,
            source_version=None,
            discovery_route=route,
            linked_identifiers=(RawIdentifier("doi", doi),),
        ),
    ).paper_id


def route_run_of(app, coverage_key: str) -> RouteRun:
    route_run = load_route_run(app.connection, coverage_key)
    assert route_run is not None, coverage_key
    return route_run


def citing_requests(providers: FakePaperProviders) -> list:
    return [
        request
        for request in providers.requests_to("api.openalex.org", "/works")
        if request.url.params.get("filter", "").startswith("cites:")
    ]


def every_sent_text(providers: FakePaperProviders) -> str:
    return "\n".join(
        str(request.url) + request.content.decode("utf-8", "replace") for request in providers.sent_requests
    )


# --------------------------------------------------------------------------------------------------------------------
# Forward citations
# --------------------------------------------------------------------------------------------------------------------


def test_works_citing_a_public_seed_are_catalogued_newest_first_with_edges_and_a_finished_walk(
    tmp_path, providers, test_clock
):
    app = open_app(tmp_path, allow_lookup_by_seed_identifier=SEED_LOOKUPS_ON)
    try:
        seed_paper_id = catalog_public_seed(app)
        providers.openalex_works += citing_works_of(SEED_WORK, 3)
        collect(app, providers)

        [citing_request] = citing_requests(providers)
        assert citing_request.url.params["filter"].startswith(f"cites:{SEED_WORK}")
        assert citing_request.url.params["sort"] == "publication_date:desc"
        route = f"openalex-citing:{seed_paper_id}"
        citing_paper_ids = {
            row["paper_id"]
            for row in app.connection.execute("SELECT paper_id FROM paper_discoveries WHERE route = ?", (route,))
        }
        assert len(citing_paper_ids) == 3
        edges = app.connection.execute(
            "SELECT citing_paper_id, cited_paper_id, provenance FROM citation_edges WHERE cited_paper_id = ?",
            (seed_paper_id,),
        ).fetchall()
        cites_edges = [edge for edge in edges if edge["provenance"] == "openalex:cites"]
        assert {edge["citing_paper_id"] for edge in cites_edges} == citing_paper_ids
        # The citing works are also the topic's best candidates, so their stored reference lists name the seed too.
        assert {edge["provenance"] for edge in edges} <= {"openalex:cites", "openalex:referenced_works"}
        checkpoint = load_existing_source_checkpoint(app.connection, f"openalex-citing:{seed_paper_id}")
        assert checkpoint.coverage_status == "exhausted" and checkpoint.candidates_admitted == 3
        topic_id = topic_id_by_key(app.connection, "team-safety")
        route_run = route_run_of(app, f"openalex-citing@{topic_id}")
        assert (route_run.outcome, route_run.records_returned, route_run.new_records) == ("ran", 3, 3)

        test_clock.advance(hours=6)
        collect(app, providers)  # the walk is finished and the re-check is not due yet
        assert len(citing_requests(providers)) == 1
        test_clock.advance(days=7)
        collect(app, providers)  # due: only the 90 days before the newest one seen are asked for again
        assert len(citing_requests(providers)) == 2
        assert "from_publication_date:2026-03-03" in citing_requests(providers)[-1].url.params["filter"]
    finally:
        app.close()


def test_a_private_seed_sends_nothing_and_status_names_the_setting(tmp_path, providers, capsys):
    app = open_app(tmp_path)
    try:
        catalog_private_seed(app)
        providers.openalex_works += citing_works_of(SEED_WORK, 2)
        collect(app, providers)
        assert citing_requests(providers) == []
        assert SEED_WORK not in every_sent_text(providers) and SEED_DOI not in every_sent_text(providers)
        topic_id = topic_id_by_key(app.connection, "team-safety")
        route_run = route_run_of(app, f"openalex-citing@{topic_id}")
        assert route_run.outcome == "idle"
        assert "collector.allow_lookup_by_seed_identifier = true" in (route_run.stop_reason or "")
        assert "collector.allow_lookup_by_seed_identifier" in capsys.readouterr().out
    finally:
        app.close()


def test_a_private_seed_is_followed_when_seed_lookups_are_allowed(tmp_path, providers):
    app = open_app(tmp_path, allow_lookup_by_seed_identifier=("false", "true"))
    try:
        catalog_private_seed(app)
        providers.openalex_works += citing_works_of(SEED_WORK, 2)
        collect(app, providers)
        assert len(citing_requests(providers)) == 1
    finally:
        app.close()


def test_a_paused_topic_sends_nothing_for_its_seeds(tmp_path, providers):
    app = open_app(tmp_path, allow_lookup_by_seed_identifier=("false", "true"))
    try:
        catalog_public_seed(app)
        providers.openalex_works += citing_works_of(SEED_WORK, 2)
        pause_topic(app.connection, "team-safety", created_by="cli")
        collect(app, providers)
        assert providers.sent_requests == []
    finally:
        app.close()


def test_citing_pages_are_shared_between_topics_by_priority(tmp_path, providers):
    app = open_app(
        tmp_path,
        topics_toml=TWO_TOPICS.replace('id = "team-safety"', 'id = "team-safety"\npriority = 2.0'),
        citing_works_pages_per_run=("40", "3"),
        citing_works_pages_per_work_per_run=("3", "1"),
        allow_lookup_by_seed_identifier=SEED_LOOKUPS_ON,
    )
    try:
        for index in range(3):
            catalog_public_seed(app, "team-safety", work_id=f"W10{index}", doi=f"10.5555/safety.{index}")
            catalog_public_seed(app, "proof-tools", work_id=f"W20{index}", doi=f"10.5555/proof.{index}")
            providers.openalex_works += citing_works_of(f"W10{index}", 1) + citing_works_of(f"W20{index}", 1)
        collect(app, providers)
        cited = [
            request.url.params["filter"].split(",")[0].removeprefix("cites:") for request in citing_requests(providers)
        ]
        assert len(cited) == 3
        assert sum(work.startswith("W10") for work in cited) == 2  # priority 2 gets two of the three pages
        assert sum(work.startswith("W20") for work in cited) == 1
    finally:
        app.close()


def catalog_well_rated_reading(
    app, topic_key: str = "team-safety", *, work_id: str = "W300", doi: str = "10.5555/read.one", score: int = 85
) -> str:
    """A paper a public route found, which paperwatch read and the topic assessor rated `score` for the topic, and
    a second, poorly rated reading of it."""
    paper_id = _catalog_openalex_record(app, work_id, doi, route="history:q")
    topic_id = topic_id_by_key(app.connection, topic_key)
    edition_id = app.connection.execute(
        "SELECT edition_id FROM paper_editions WHERE paper_id = ?", (paper_id,)
    ).fetchone()[0]
    timestamp = format_utc_timestamp(START)
    with write_transaction(app.connection):
        for review_id, review_score in ((f"rev_a_{work_id}", score), (f"rev_b_{work_id}", 40)):
            app.connection.execute(
                """INSERT INTO reviews (review_id, paper_id, edition_id, review_input_key, source_text_sha256,
                       reading_generation, coverage, review_json, reading_record_json, role_name, prompt_version,
                       model_identity, backend_build, completed_at)
                   VALUES (?, ?, ?, ?, 'x', 'initial', 'abstract_only', '{"method": {}}', '{}', 'reviewer', 'v',
                           'm', 'b', ?)""",
                (review_id, paper_id, edition_id, review_id, timestamp),
            )
            app.connection.execute(
                """INSERT INTO review_topic_assessments (review_id, topic_id, topic_profile_sha256,
                       topic_relevance_sha256, topic_score, score_scale, assessment_json, role_name,
                       prompt_version, assessed_at) VALUES (?, ?, ?, 'r', ?, 'priority_0_to_100', '{}', 'a', 'v', ?)""",
                (review_id, topic_id, review_id, review_score, timestamp),
            )
    return paper_id


def test_a_well_rated_reading_counts_as_a_source(tmp_path, providers):
    app = open_app(tmp_path)
    try:
        paper_id = catalog_well_rated_reading(app)
        topic_id = topic_id_by_key(app.connection, "team-safety")
        assert list_well_rated_reviewed_papers(app.connection, topic_id, minimum_topic_score=70, limit=5) == [paper_id]
        assert list_well_rated_reviewed_papers(app.connection, topic_id, minimum_topic_score=90, limit=5) == []
        providers.openalex_works += citing_works_of("W300", 1)
        collect(app, providers)
        assert len(citing_requests(providers)) == 1
        assert find_paper_id_by_identifier(app.connection, normalize_identifier("openalex", "W9000300"))
    finally:
        app.close()


def test_a_reading_the_user_rated_is_no_starting_point_while_seed_lookups_are_off(tmp_path, providers):
    app = open_app(tmp_path)
    try:
        paper_id = catalog_well_rated_reading(app)
        give_verdict(app, paper_id, "team-safety", "relevant", minutes=1)
        providers.openalex_works += citing_works_of("W300", 1)
        providers.semantic_scholar_recommendations = [recommended_paper(1)]
        collect(app, providers)
        assert citing_requests(providers) == []
        assert related_requests(providers) == []
        assert recommendation_requests(providers) == []
        assert "W300" not in every_sent_text(providers) and "10.5555/read.one" not in every_sent_text(providers)
    finally:
        app.close()


def test_a_reading_the_user_rated_is_a_starting_point_with_seed_lookups_on(tmp_path, providers):
    app = open_app(tmp_path, allow_lookup_by_seed_identifier=SEED_LOOKUPS_ON)
    try:
        paper_id = catalog_well_rated_reading(app)
        give_verdict(app, paper_id, "team-safety", "relevant", minutes=1)
        providers.openalex_works += citing_works_of("W300", 1)
        collect(app, providers)
        assert len(citing_requests(providers)) == 1
    finally:
        app.close()


def test_switching_citing_works_off_sends_nothing_and_says_so(tmp_path, providers):
    app = open_app(tmp_path, citing_works_enabled=("true", "false"))
    try:
        catalog_public_seed(app)
        providers.openalex_works += citing_works_of(SEED_WORK, 2)
        collect(app, providers)
        assert citing_requests(providers) == []
        topic_id = topic_id_by_key(app.connection, "team-safety")
        assert route_run_of(app, f"openalex-citing@{topic_id}").outcome == "off"
    finally:
        app.close()


# --------------------------------------------------------------------------------------------------------------------
# Semantic search
# --------------------------------------------------------------------------------------------------------------------


def semantic_requests(providers: FakePaperProviders) -> list:
    return [
        request
        for request in providers.requests_to("api.openalex.org", "/works")
        if "search.semantic" in request.url.params
    ]


def phrase_works(count: int) -> list[FakeOpenAlexWork]:
    """Works sharing more or fewer words with the phrase: the fake ranks the first ones higher."""
    return [
        FakeOpenAlexWork(
            work_id=f"W70{index}",
            title=("Runtime assurance " if index == 0 else "") + f"for synthetic systems {index}",
            abstract="SYNTHETIC abstract about runtime checks." if index < 2 else "SYNTHETIC unrelated runtime note.",
            publication_date=date(2024, 1, 1),
        )
        for index in range(count)
    ]


def test_semantic_search_sends_only_the_approved_phrase_keeps_ranks_and_runs_once_a_day(
    tmp_path, providers, test_clock
):
    app = open_app(tmp_path)
    try:
        providers.openalex_works += phrase_works(3)
        collect(app, providers)
        [semantic_request] = semantic_requests(providers)
        assert semantic_request.url.params["search.semantic"] == PHRASE
        assert PRIVATE_QUESTION.split(":")[0] not in every_sent_text(providers)
        ranks = {
            row["provider_paper_id"]: row["reported_rank"]
            for row in app.connection.execute(
                """SELECT alias.provider_paper_id, discovery.reported_rank FROM paper_discoveries AS discovery
                   JOIN paper_aliases AS alias ON alias.paper_id = discovery.paper_id AND alias.provider = 'openalex'
                   WHERE discovery.route LIKE 'openalex-semantic:%'"""
            )
        }
        assert ranks["W700"] == 1 and sorted(ranks.values()) == [1, 2, 3]
        [query_id] = {
            row["query_id"]
            for row in app.connection.execute(
                "SELECT query_id FROM discovery_route_runs WHERE route_family = 'openalex-semantic'"
            )
        }
        route_run = route_run_of(app, f"openalex-semantic:{query_id}")
        # W700 holds the phrase itself, so the keyword searches of the same run found it first
        assert (route_run.outcome, route_run.records_returned, route_run.new_records) == ("ran", 3, 2)

        test_clock.advance(hours=6)
        collect(app, providers)
        assert len(semantic_requests(providers)) == 1  # not due again yet
        test_clock.advance(hours=19)
        collect(app, providers)
        assert len(semantic_requests(providers)) == 2
    finally:
        app.close()


def test_semantic_search_of_a_paused_topic_or_a_switched_off_route_sends_nothing(tmp_path, providers):
    app = open_app(tmp_path, topics_toml=TWO_TOPICS, semantic_search_enabled=("true", "false"))
    try:
        providers.openalex_works += phrase_works(2)
        collect(app, providers)
        assert semantic_requests(providers) == []
    finally:
        app.close()
    app = open_app(tmp_path / "second", topics_toml=TWO_TOPICS)
    try:
        pause_topic(app.connection, "team-safety", created_by="cli")
        collect(app, providers)
        assert [request.url.params["search.semantic"] for request in semantic_requests(providers)] == [
            "proof assistant"
        ]
    finally:
        app.close()


# --------------------------------------------------------------------------------------------------------------------
# Similar to seeds: recommendations and related works
# --------------------------------------------------------------------------------------------------------------------


def recommendation_requests(providers: FakePaperProviders) -> list:
    return providers.requests_to("api.semanticscholar.org", "/recommendations/v1/papers/")


def related_requests(providers: FakePaperProviders) -> list:
    return [
        request
        for request in providers.requests_to("api.openalex.org", "/works")
        if request.url.params.get("filter", "").startswith("related_to:")
    ]


def recommended_paper(index: int) -> FakeSemanticScholarPaper:
    return FakeSemanticScholarPaper(
        paper_id=f"{index:040x}", title=f"Synthetic recommended paper {index}", doi=f"10.5555/recommended.{index}"
    )


def test_recommendations_send_only_the_seeds_public_identifiers_and_a_busy_pool_is_nothing_today(
    tmp_path, providers, test_clock
):
    app = open_app(tmp_path, allow_lookup_by_seed_identifier=SEED_LOOKUPS_ON)
    try:
        catalog_public_seed(app)
        providers.semantic_scholar_recommendations = [recommended_paper(1), recommended_paper(2)]
        providers.statuses_before_success[("api.semanticscholar.org", "/recommendations")] = [429, 429]
        collect(app, providers)  # the shared pool is busy: nothing today, and the run goes on
        topic_id = topic_id_by_key(app.connection, "team-safety")
        assert route_run_of(app, f"s2-recommended:{topic_id}").outcome == "blocked"

        test_clock.advance(hours=2)  # after the provider's pause
        collect(app, providers)
        sent_body = json.loads(recommendation_requests(providers)[-1].content)
        assert sent_body == {"positivePaperIds": [f"DOI:{SEED_DOI}"], "negativePaperIds": []}
        route_run = route_run_of(app, f"s2-recommended:{topic_id}")
        assert (route_run.outcome, route_run.records_returned, route_run.new_records) == ("ran", 2, 2)
        assert find_paper_id_by_identifier(app.connection, normalize_identifier("doi", "10.5555/recommended.1"))
        test_clock.advance(hours=6)
        collect(app, providers)
        assert len(recommendation_requests(providers)) == 3  # the refused one, its retry, then once per day per topic
    finally:
        app.close()


def seed_and_related_works() -> list[FakeOpenAlexWork]:
    return [
        FakeOpenAlexWork(
            SEED_WORK,
            "Synthetic seed W100",
            "SYNTHETIC.",
            date(2020, 5, 1),
            doi=SEED_DOI,
            related_work_ids=("W801", "W802"),
        ),
        FakeOpenAlexWork("W801", "Synthetic related one", "SYNTHETIC.", date(2021, 1, 1)),
        FakeOpenAlexWork("W802", "Synthetic related two", "SYNTHETIC.", date(2022, 1, 1)),
    ]


def test_with_seed_lookups_off_no_seed_sends_anything_even_one_a_public_route_found(tmp_path, providers):
    app = open_app(tmp_path, topics_toml=TWO_TOPICS)
    try:
        catalog_public_seed(app)
        catalog_private_seed(app, "proof-tools", work_id="W555", doi="10.5555/private.seed")
        providers.openalex_works += seed_and_related_works()
        providers.semantic_scholar_recommendations = [recommended_paper(1)]
        collect(app, providers)
        assert related_requests(providers) == []
        assert recommendation_requests(providers) == []
        assert citing_requests(providers) == []
        sent = every_sent_text(providers)
        for private_value in (f"related_to:{SEED_WORK}", SEED_DOI, "W555", "10.5555/private.seed"):
            assert private_value not in sent
        for topic_key in ("team-safety", "proof-tools"):
            topic_id = topic_id_by_key(app.connection, topic_key)
            for coverage_key in (f"openalex-related@{topic_id}", f"s2-recommended:{topic_id}"):
                assert "allow_lookup_by_seed_identifier" in (route_run_of(app, coverage_key).stop_reason or "")
    finally:
        app.close()


def test_related_works_of_a_seed_are_catalogued_with_seed_lookups_on(tmp_path, providers):
    app = open_app(tmp_path, topics_toml=TWO_TOPICS, allow_lookup_by_seed_identifier=SEED_LOOKUPS_ON)
    try:
        seed_paper_id = catalog_public_seed(app)
        providers.openalex_works += seed_and_related_works()
        collect(app, providers)
        [related_request] = related_requests(providers)
        assert related_request.url.params["filter"] == f"related_to:{SEED_WORK}"
        related_route = f"openalex-related:{seed_paper_id}"
        for work_id in ("W801", "W802"):
            related_paper_id = find_paper_id_by_identifier(app.connection, normalize_identifier("openalex", work_id))
            assert related_paper_id and related_route in load_discovery_routes(app.connection, related_paper_id)
    finally:
        app.close()


def test_an_archived_topic_sends_nothing_on_any_expansion_route(tmp_path, providers):
    from paperwatch.topics.topic_operations import archive_topic

    app = open_app(tmp_path, topics_toml=TWO_TOPICS, allow_lookup_by_seed_identifier=("false", "true"))
    try:
        catalog_public_seed(app, "proof-tools")
        archive_topic(app.connection, "proof-tools", created_by="cli")
        providers.openalex_works += citing_works_of(SEED_WORK, 1)
        providers.semantic_scholar_recommendations = [recommended_paper(3)]
        collect(app, providers)
        sent = every_sent_text(providers)
        assert SEED_WORK not in sent and SEED_DOI not in sent and "proof assistant" not in sent.replace("+", " ")
        assert recommendation_requests(providers) == []
    finally:
        app.close()


# --------------------------------------------------------------------------------------------------------------------
# Coverage
# --------------------------------------------------------------------------------------------------------------------


def status_output(app, capsys) -> str:
    from paperwatch.interfaces.cli.commands.status_command import run_status_command

    capsys.readouterr()
    assert run_status_command(app, argparse.Namespace(show_everything=True)) == 0
    return capsys.readouterr().out


@pytest.mark.usefixtures("every_topic_in_fallback")
def test_coverage_reports_each_route_per_topic_with_new_records_plan_progress_and_idle_reasons(
    tmp_path, providers, capsys
):
    from paperwatch.storage.discovery_coverage import load_discovery_coverage

    app = open_app(tmp_path, topics_toml=TWO_TOPICS)
    try:
        catalog_well_rated_reading(app, "team-safety", work_id=SEED_WORK, doi=SEED_DOI)
        catalog_private_seed(app, "proof-tools", work_id="W555", doi="10.5555/private.seed")
        providers.openalex_works += citing_works_of(SEED_WORK, 2) + phrase_works(2)
        collect(app, providers)

        safety_id = topic_id_by_key(app.connection, "team-safety")
        coverage = {row.coverage_key: row for row in load_discovery_coverage(app.connection)}
        citing = coverage[f"openalex-citing@{safety_id}"]
        assert (citing.outcome, citing.records_returned, citing.new_records) == ("ran", 2, 2)
        semantic = next(
            row for row in coverage.values() if row.route_family == "openalex-semantic" and row.topic_id == safety_id
        )
        assert semantic.public_value == PHRASE and semantic.records_returned >= 1
        history = [row for row in coverage.values() if row.route_family == "history" and row.topic_id == safety_id]
        assert history and all(row.plan_progress is not None for row in history)
        assert coverage["arxiv-feed:cs.RO"].topic_id is None

        output = status_output(app, capsys)
        assert "Discovery coverage (latest run of each route):" in output
        assert "  team-safety:" in output and "  proof-tools:" in output
        assert "citing works: ran" in output and f'semantic search "{PHRASE}": ran' in output
        assert "plan " in output and ("candidate," in output or "candidates," in output)
        proof_lines = output.split("Discovery coverage (")[1].split("  proof-tools:")[1]
        assert "citing works: idle" in proof_lines
        assert "set collector.allow_lookup_by_seed_identifier = true to use them" in proof_lines
        assert PRIVATE_QUESTION not in output
    finally:
        app.close()


def test_coverage_of_a_paused_topic_is_not_shown_and_it_records_no_new_run(tmp_path, providers, capsys):
    app = open_app(tmp_path, topics_toml=TWO_TOPICS)
    try:
        collect(app, providers)
        proof_id = topic_id_by_key(app.connection, "proof-tools")
        before = app.connection.execute(
            "SELECT COUNT(*) FROM discovery_route_runs WHERE topic_id = ?", (proof_id,)
        ).fetchone()[0]
        pause_topic(app.connection, "proof-tools", created_by="cli")
        collect(app, providers)
        assert "proof-tools:" not in status_output(app, capsys)
        assert (
            app.connection.execute(
                "SELECT COUNT(*) FROM discovery_route_runs WHERE topic_id = ? AND run_started_at > ?",
                (proof_id, format_utc_timestamp(START)),
            ).fetchone()[0]
            == 0
        )
        assert before > 0
    finally:
        app.close()


# --------------------------------------------------------------------------------------------------------------------
# Admission filter: excluded work types and languages
# --------------------------------------------------------------------------------------------------------------------


def openalex_paper_id(app, work_id: str) -> str | None:
    return find_paper_id_by_identifier(app.connection, normalize_identifier("openalex", work_id))


def kinds_of(app, paper_id: str | None) -> tuple:
    assert paper_id is not None
    row = app.connection.execute(
        "SELECT work_type, work_type_provider, language, language_provider FROM papers WHERE paper_id = ?", (paper_id,)
    ).fetchone()
    return tuple(row)


def test_every_openalex_and_semantic_scholar_route_leaves_out_excluded_types_and_languages_and_counts_them(
    tmp_path, providers, capsys
):
    app = open_app(tmp_path, allow_lookup_by_seed_identifier=SEED_LOOKUPS_ON)
    try:
        catalog_public_seed(app)
        citing = citing_works_of(SEED_WORK, 4)
        citing[0] = replace(citing[0], work_type="dataset")
        citing[1] = replace(citing[1], language="sv")
        citing[2] = replace(citing[2], work_type=None, language=None)  # unknown: passes
        phrase = phrase_works(3)
        phrase[1] = replace(phrase[1], work_type="paratext")
        phrase[2] = replace(phrase[2], language="DE")  # compared case-insensitively
        phrase.append(
            FakeOpenAlexWork(
                "W799", "Runtime assurance records", "SYNTHETIC data.", date(2024, 2, 1), work_type="dataset"
            )
        )
        seed_work = FakeOpenAlexWork(
            SEED_WORK,
            "Synthetic seed W100",
            "SYNTHETIC.",
            date(2020, 5, 1),
            doi=SEED_DOI,
            related_work_ids=("W801", "W802"),
        )
        related = [
            FakeOpenAlexWork(
                "W801", "Synthetic related software", "SYNTHETIC.", date(2021, 1, 1), work_type="software"
            ),
            FakeOpenAlexWork("W802", "Synthetic related article", "SYNTHETIC.", date(2022, 1, 1)),
        ]
        providers.openalex_works += [*citing, *phrase, seed_work, *related]
        providers.semantic_scholar_recommendations = [
            replace(recommended_paper(1), publication_types=("Dataset",)),
            replace(recommended_paper(2), publication_types=("JournalArticle", "Editorial")),  # paper-like wins
            recommended_paper(3),  # no types: unknown, passes
        ]
        capsys.readouterr()
        collect(app, providers)
        output = capsys.readouterr().out

        assert openalex_paper_id(app, citing[0].work_id) is None and openalex_paper_id(app, citing[1].work_id) is None
        assert kinds_of(app, openalex_paper_id(app, citing[2].work_id)) == (None, None, None, None)
        assert kinds_of(app, openalex_paper_id(app, citing[3].work_id)) == ("article", "openalex", "en", "openalex")
        assert openalex_paper_id(app, "W701") is None and openalex_paper_id(app, "W702") is None
        assert openalex_paper_id(app, "W799") is None and openalex_paper_id(app, "W700")
        assert openalex_paper_id(app, "W801") is None and openalex_paper_id(app, "W802")
        assert not find_paper_id_by_identifier(app.connection, normalize_identifier("doi", "10.5555/recommended.1"))
        assert find_paper_id_by_identifier(app.connection, normalize_identifier("doi", "10.5555/recommended.2"))
        assert find_paper_id_by_identifier(app.connection, normalize_identifier("doi", "10.5555/recommended.3"))

        topic_id = topic_id_by_key(app.connection, "team-safety")
        assert route_run_of(app, f"openalex-citing@{topic_id}").left_out_by_reason == {"dataset": 1, "language sv": 1}
        assert route_run_of(app, f"openalex-related@{topic_id}").left_out_by_reason == {"software": 1}
        assert route_run_of(app, f"s2-recommended:{topic_id}").left_out_by_reason == {"dataset": 1}
        semantic_rows = app.connection.execute(
            "SELECT left_out_json FROM discovery_route_runs WHERE route_family = 'openalex-semantic'"
        ).fetchall()
        assert [json.loads(row[0]) for row in semantic_rows] == [{"dataset": 1, "language de": 1, "paratext": 1}]
        history_left_out = Counter[str]()
        for row in app.connection.execute(
            "SELECT left_out_json FROM discovery_route_runs WHERE route_family IN ('history', 'openalex-recent')"
        ):
            history_left_out.update(json.loads(row[0]))
        assert history_left_out["dataset"] >= 1  # the keyword searches (paged searches) leave it out too
        assert "2 left out: 1 dataset, 1 language sv" in output
        assert "1 left out: 1 dataset" in output
    finally:
        app.close()


def test_an_empty_language_list_admits_every_language_and_unknown_values_always_pass(tmp_path, providers):
    app = open_app(tmp_path, languages=('["en"]', "[]"), allow_lookup_by_seed_identifier=SEED_LOOKUPS_ON)
    try:
        catalog_public_seed(app)
        citing = citing_works_of(SEED_WORK, 2)
        citing[0] = replace(citing[0], language="sv")
        citing[1] = replace(citing[1], language="xx-unknown", work_type="Not A Type!")  # unrecognisable: unknown
        providers.openalex_works += citing
        collect(app, providers)
        assert kinds_of(app, openalex_paper_id(app, citing[0].work_id))[::2] == ("article", "sv")
        assert kinds_of(app, openalex_paper_id(app, citing[1].work_id)) == (None, None, None, None)
    finally:
        app.close()


def test_a_seed_of_an_excluded_type_is_kept_and_a_known_paper_learned_to_be_excluded_is_not_promotable(tmp_path):
    from paperwatch.storage.admission_rules import not_promotable_condition

    app = open_app(tmp_path)
    try:
        topic_id = topic_id_by_key(app.connection, "team-safety")
        add_example_paper(app.connection, "team-safety", "doi:10.5555/seed.dataset", added_by="test")
        seed_id = record_collected_paper(
            app.connection,
            replace(_seed_record("W111", "10.5555/seed.dataset", f"topic-example:{topic_id}"), work_type="dataset"),
        ).paper_id
        candidate_id = record_collected_paper(
            app.connection, _seed_record("W222", "10.5555/candidate", "openalex-recent:q")
        ).paper_id
        record_collected_paper(  # later, another sighting states the candidate is in Swedish
            app.connection, replace(_seed_record("W222", "10.5555/candidate", "openalex-citing:x"), language="sv")
        )
        condition = not_promotable_condition(("dataset",), ("en",))
        unpromotable = {
            row[0]
            for row in app.connection.execute(f"SELECT paper_id FROM papers AS paper WHERE {condition}")  # noqa: S608
        }
        assert seed_id not in unpromotable and candidate_id in unpromotable
        give_verdict(app, candidate_id, "team-safety", "relevant", minutes=1)  # the user's choice outranks it
        assert not app.connection.execute(
            f"SELECT 1 FROM papers AS paper WHERE paper.paper_id = ? AND {condition}",  # noqa: S608
            (candidate_id,),
        ).fetchone()
        assert not_promotable_condition((), ()) == "0"
    finally:
        app.close()


def _seed_record(work_id: str, doi: str, route: str) -> CollectedPaperRecord:
    return CollectedPaperRecord(
        provider="openalex",
        provider_paper_id=work_id,
        title=f"Synthetic paper {work_id}",
        authors=("A. Synthetic",),
        abstract="SYNTHETIC abstract.",
        first_published_date="2020-05-01",
        latest_revision_date=None,
        source_version=None,
        discovery_route=route,
        linked_identifiers=(RawIdentifier("doi", doi),),
    )


def test_a_more_authoritative_provider_replaces_a_stated_kind_and_a_less_authoritative_one_only_fills_gaps(tmp_path):
    app = open_app(tmp_path)
    try:

        def s2_record(work_type: str | None) -> CollectedPaperRecord:
            return CollectedPaperRecord(
                provider="semanticscholar",
                provider_paper_id="a" * 40,
                title="Synthetic paper W333",  # the title the OpenAlex record has: their shared DOI is corroborated
                authors=(),
                abstract=None,
                first_published_date=None,
                latest_revision_date=None,
                source_version=None,
                discovery_route="s2-recommended:t",
                linked_identifiers=(RawIdentifier("doi", "10.5555/precedence"),),
                work_type=work_type,
            )

        paper_id = record_collected_paper(app.connection, s2_record("article")).paper_id
        assert kinds_of(app, paper_id)[:2] == ("article", "semanticscholar")
        openalex = replace(_seed_record("W333", "10.5555/precedence", "openalex-recent:q"), work_type="review")
        record_collected_paper(app.connection, openalex)
        assert kinds_of(app, paper_id)[:2] == ("review", "openalex")
        record_collected_paper(app.connection, s2_record("dataset"))  # never overwrites a more authoritative value
        assert kinds_of(app, paper_id)[:2] == ("review", "openalex")
        record_collected_paper(app.connection, replace(openalex, language="en"))  # fills the unknown language
        assert kinds_of(app, paper_id)[2:] == ("en", "openalex")
    finally:
        app.close()


@pytest.mark.parametrize(
    "replacement, message",
    [
        (('languages = ["en"]', 'languages = "en"'), "languages"),
        (('languages = ["en"]', 'languages = ["english"]'), "ISO 639"),
        (('"dataset", "software"', '"data set", "software"'), "work type"),
        (("candidate_retention_days = 90", "candidate_retention_days = 90\nlanguage = []"), "language"),
    ],
)
def test_the_admission_settings_are_validated(tmp_path, replacement, message):
    from paperwatch.core.errors import ConfigurationError

    with pytest.raises(ConfigurationError, match=message):
        build_in_process_app(tmp_path / "home", topics_toml=TOPICS, config_replacements=dict([replacement]))


def test_hostile_type_and_language_values_are_dropped_as_unknown(tmp_path, providers):
    from paperwatch.core.work_kinds import normalize_language, normalize_work_type

    for hostile in ("../../etc/passwd", "a" * 41, "data\nset", "dataset; DROP", 7, None, ""):
        assert normalize_work_type(hostile) is None
    for hostile in ("english", "e n", "../", "\u202en", 1):
        assert normalize_language(hostile) is None
    assert (normalize_work_type(" Dataset "), normalize_language("SV")) == ("dataset", "sv")
    app = open_app(tmp_path, allow_lookup_by_seed_identifier=SEED_LOOKUPS_ON)
    try:
        catalog_public_seed(app)
        citing = citing_works_of(SEED_WORK, 1)
        citing[0] = replace(citing[0], work_type="../../x<script>", language="e\u0000n")
        providers.openalex_works += citing
        collect(app, providers)
        assert kinds_of(app, openalex_paper_id(app, citing[0].work_id)) == (None, None, None, None)
    finally:
        app.close()


# --------------------------------------------------------------------------------------------------------------------
# Negative recommendation examples from the user's verdicts
# --------------------------------------------------------------------------------------------------------------------


def give_verdict(app, paper_id: str, topic_key: str | None, verdict: str, minutes: int) -> None:
    from paperwatch.storage.paper_feedback import FeedbackVerdict, insert_feedback

    with write_transaction(app.connection):
        insert_feedback(
            app.connection,
            paper_id=paper_id,
            topic_id=topic_id_by_key(app.connection, topic_key) if topic_key else None,
            verdict=FeedbackVerdict(verdict),
            note=None,
            given_by="cli",
            given_at=format_utc_timestamp(START - timedelta(minutes=minutes)),
        )


def last_recommendation_body(providers: FakePaperProviders) -> dict:
    return json.loads(recommendation_requests(providers)[-1].content)


def test_not_relevant_papers_found_publicly_are_sent_as_negatives_and_private_or_reversed_ones_are_not(
    tmp_path, providers
):
    app = open_app(tmp_path, allow_lookup_by_seed_identifier=("false", "true"))
    try:
        catalog_public_seed(app)
        older = _catalog_openalex_record(app, "W501", "10.5555/rejected.older", route="openalex-recent:q")
        newer = _catalog_openalex_record(app, "W502", "10.5555/rejected.newer", route="history:q")
        reversed_paper = _catalog_openalex_record(app, "W503", "10.5555/rejected.reversed", route="history:q")
        private_only = _catalog_openalex_record(
            app,
            "W504",
            "10.5555/rejected.private",
            route=f"zotero-seed:{topic_id_by_key(app.connection, 'team-safety')}",
        )
        give_verdict(app, older, "team-safety", "not_relevant", minutes=50)
        give_verdict(app, newer, None, "not_relevant", minutes=10)  # for every topic
        give_verdict(app, reversed_paper, "team-safety", "not_relevant", minutes=40)
        give_verdict(app, reversed_paper, None, "relevant", minutes=30)  # changed back: the latest counts
        give_verdict(app, private_only, "team-safety", "not_relevant", minutes=20)
        providers.semantic_scholar_recommendations = [recommended_paper(1)]
        collect(app, providers)
        body = last_recommendation_body(providers)
        assert body["negativePaperIds"] == ["DOI:10.5555/rejected.newer", "DOI:10.5555/rejected.older"]
        assert body["positivePaperIds"] == [f"DOI:{SEED_DOI}"]
        assert "rejected.private" not in every_sent_text(providers)  # even with seed lookups allowed
    finally:
        app.close()


def test_a_negative_that_is_also_a_positive_or_has_no_public_identifier_is_left_out(tmp_path, providers):
    app = open_app(tmp_path, allow_lookup_by_seed_identifier=SEED_LOOKUPS_ON)
    try:
        seed_paper_id = catalog_public_seed(app)
        give_verdict(app, seed_paper_id, "team-safety", "not_relevant", minutes=5)  # also the topic's example paper
        no_identifier = record_collected_paper(
            app.connection, replace(_seed_record("W505", "10.5555/x", "history:q"), linked_identifiers=())
        ).paper_id
        give_verdict(app, no_identifier, "team-safety", "not_relevant", minutes=6)
        providers.semantic_scholar_recommendations = [recommended_paper(1)]
        collect(app, providers)
        body = last_recommendation_body(providers)
        assert body == {"positivePaperIds": [f"DOI:{SEED_DOI}"], "negativePaperIds": []}
        topic_id = topic_id_by_key(app.connection, "team-safety")
        assert route_run_of(app, f"s2-recommended:{topic_id}").outcome == "ran"
    finally:
        app.close()


def test_a_paused_topic_sends_neither_positives_nor_negatives(tmp_path, providers):
    app = open_app(tmp_path)
    try:
        catalog_public_seed(app)
        rejected = _catalog_openalex_record(app, "W506", "10.5555/rejected.paused", route="history:q")
        give_verdict(app, rejected, "team-safety", "not_relevant", minutes=5)
        pause_topic(app.connection, "team-safety", created_by="cli")
        providers.semantic_scholar_recommendations = [recommended_paper(1)]
        collect(app, providers)
        assert recommendation_requests(providers) == []
        assert "rejected.paused" not in every_sent_text(providers)
    finally:
        app.close()
