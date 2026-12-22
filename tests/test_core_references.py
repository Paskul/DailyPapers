"""The core-references route: the works a topic's best-ranked candidates cite most become candidates in the same run.

Unit tests of the selection rules and the evidence strength, the provider rule of the new request shape, and
integration runs of `collect` against the fake providers.
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, date, datetime, timedelta

import pytest
from conftest import build_in_process_app, topic_id_by_key
from fake_paper_providers import PUBLIC_ADDRESS, FakeOpenAlexWork, FakePaperProviders

from paperwatch.app.context import provider_gateway_settings
from paperwatch.core import clock
from paperwatch.core.clock import format_utc_timestamp
from paperwatch.core.errors import ConfigurationError, SourceAccessDenied, SourceRequestBudgetExhausted
from paperwatch.core.paper_records import CollectedPaperRecord, RawIdentifier
from paperwatch.core.scholarly_identifiers import normalize_identifier
from paperwatch.interfaces.cli.commands.collect_command import run_collect_command
from paperwatch.interfaces.cli.commands.explain_command import run_explain_command
from paperwatch.pipeline.discovery.core_reference_selection import (
    choose_parents,
    choose_parents_to_ask_for,
    select_works_to_look_up,
)
from paperwatch.pipeline.screening.discovery_evidence import (
    CITES_A_SEED_STRENGTH,
    DiscoverySighting,
    TopicDiscoveryLinks,
    compute_discovery_evidence,
    core_reference_strength,
)
from paperwatch.providers.collector_credentials import CollectorCredentials
from paperwatch.providers.provider_gateway import ProviderGateway
from paperwatch.providers.provider_requests import ProviderRequest
from paperwatch.providers.provider_rules import load_provider_access_rules, packaged_provider_rules_path
from paperwatch.storage.candidate_retention import delete_expired_candidates
from paperwatch.storage.catalog import find_paper_id_by_identifier, load_discovery_routes, record_collected_paper
from paperwatch.storage.core_references import (
    PARENT_KIND_CANDIDATE,
    PARENT_KIND_SEED,
    CitedWorkCount,
)
from paperwatch.storage.database import write_transaction
from paperwatch.storage.discovery_route_runs import load_route_run
from paperwatch.topics.topic_operations import add_example_paper

PHRASE = "runtime assurance"
TOPICS = f"""
[[topics]]
id = "team-safety"
question = "PRIVATE-QUESTION: which monitors keep robot teams safe near people?"
public_queries = ["{PHRASE}"]
"""
START = datetime(2026, 12, 14, 11, 0, tzinfo=UTC)
CORE_WORKS = ("W7001", "W7002")  # cited by every candidate
RARE_WORK = "W7003"  # cited by two candidates only
CANDIDATE_COUNT = 12


# --------------------------------------------------------------------------------------------------------------------
# Rules without I/O
# --------------------------------------------------------------------------------------------------------------------


def test_parents_are_the_first_askable_candidates_in_rank_order_and_seeds_only_when_allowed():
    aliases = {"p1": "W1", "p2": None, "p3": "W3", "p4": "W4", "p5": "W5", "s1": "W9", "s2": None}
    chosen = choose_parents(
        ["p1", "p2", "p3", "p4", "p5"],
        ["s1", "s2"],
        parents_per_topic=3,
        openalex_work_id_of=aliases.get,
        may_be_asked_for=lambda paper_id: paper_id != "p3",
        include_seeds=False,
    )
    assert [(choice.parent.paper_id, choice.parent.parent_rank) for choice in chosen] == [
        ("p1", 1),
        ("p4", 4),
        ("p5", 5),
    ]
    with_seeds = choose_parents(
        ["p1"],
        ["s1", "s2"],
        parents_per_topic=3,
        openalex_work_id_of=aliases.get,
        may_be_asked_for=lambda paper_id: True,
        include_seeds=True,
    )
    assert [(choice.parent.paper_id, choice.parent.parent_kind) for choice in with_seeds] == [
        ("p1", PARENT_KIND_CANDIDATE),
        ("s1", PARENT_KIND_SEED),
    ]


def test_works_are_selected_by_citing_parents_most_cited_first_within_both_caps():
    counts = [
        CitedWorkCount("W10", None, 2, 0),  # too few candidates
        CitedWorkCount("W11", None, 5, 0),
        CitedWorkCount("W12", "p_known", 9, 0),  # already in the catalog
        CitedWorkCount("W13", None, 3, 0),
        CitedWorkCount("W14", None, 0, 2),  # two seeds suffice
        CitedWorkCount("W15", None, 7, 0),  # looked up before
        CitedWorkCount("W16", None, 4, 0),  # withheld identifier
    ]

    def select(per_run_cap: int, total_left: int) -> list[str]:
        return [
            count.openalex_work_id
            for count in select_works_to_look_up(
                counts,
                minimum_citing_parents=3,
                minimum_citing_seeds=2,
                looked_up_before={"W15"},
                may_be_asked_for=lambda work_id: work_id != "W16",
                per_run_cap=per_run_cap,
                total_left=total_left,
            )
        ]

    assert select(10, 10) == ["W11", "W13", "W14"]
    assert select(2, 10) == ["W11", "W13"]
    assert select(10, 1) == ["W11"]
    assert select(10, 0) == []


def test_core_reference_strength_rises_with_the_share_and_is_capped_at_citing_a_seed():
    assert core_reference_strength(1, 100) == 0.0  # one citing paper is that paper's reference
    assert core_reference_strength(5, 9) == 0.0  # too few parents to speak of a share
    assert 0 < core_reference_strength(3, 100) < core_reference_strength(10, 100) < core_reference_strength(20, 100)
    assert core_reference_strength(25, 100) == core_reference_strength(80, 100) == CITES_A_SEED_STRENGTH
    links = TopicDiscoveryLinks("tpc", frozenset(), frozenset(), best_candidate_count=100)
    one_route = [DiscoverySighting("arxiv-feed:cs.RO")]
    assert compute_discovery_evidence(one_route, links) == 0.0
    assert compute_discovery_evidence(one_route, links, 80) == pytest.approx(CITES_A_SEED_STRENGTH)
    # Without stored parents the count says nothing.
    no_parents = TopicDiscoveryLinks("tpc", frozenset(), frozenset())
    assert compute_discovery_evidence(one_route, no_parents, 80) == 0.0


# --------------------------------------------------------------------------------------------------------------------
# The provider rule of the new request shape
# --------------------------------------------------------------------------------------------------------------------


def openalex_record(work_id: str, route: str = "openalex-recent:q") -> CollectedPaperRecord:
    return CollectedPaperRecord(
        provider="openalex",
        provider_paper_id=work_id,
        title=f"Synthetic catalogued work {work_id}",
        authors=("A. Synthetic",),
        abstract="SYNTHETIC abstract.",
        first_published_date="2026-11-01",
        latest_revision_date=None,
        source_version=None,
        discovery_route=route,
        linked_identifiers=(RawIdentifier("doi", f"10.5555/{work_id.lower()}"),),
    )


def make_gateway(app, providers, rules_text: str | None = None) -> ProviderGateway:
    return ProviderGateway(
        app.connection,
        provider_gateway_settings(app.config, app.load_active_topics()),
        credentials=CollectorCredentials(),
        http_transport=providers.transport,
        provider_rules=load_provider_access_rules(rules_text or packaged_provider_rules_path().read_text()),
        address_resolver=lambda host, port: [PUBLIC_ADDRESS],
        sleep_function=lambda seconds: None,
    )


def test_reference_lists_send_only_catalogued_aliases_with_the_fixed_select(tmp_path):
    providers = FakePaperProviders()
    app = build_in_process_app(tmp_path / "home", topics_toml=TOPICS)
    try:
        record_collected_paper(app.connection, openalex_record("W501"))
        with write_transaction(app.connection):
            app.connection.execute(  # a cited work only: known to get_works, but not a catalogued alias
                """INSERT INTO citation_edges (citing_paper_id, cited_scheme, cited_value, provenance, recorded_at)
                   SELECT paper_id, 'openalex', 'W999', 'openalex:referenced_works', 'x' FROM papers LIMIT 1"""
            )
        gateway = make_gateway(app, providers)
        with pytest.raises(SourceAccessDenied, match="not an OpenAlex alias of a catalogued paper"):
            gateway.reference_lists(["openalex:W501", "openalex:W999"])
        with pytest.raises(SourceAccessDenied):
            gateway.reference_lists(["doi:10.5555/w501"])
        assert providers.sent_requests == []

        gateway.reference_lists(["openalex:W501"])
        [request] = providers.sent_requests
        assert dict(request.url.params) == {
            "filter": "openalex:W501",
            "per-page": "1",
            "select": "id,referenced_works",
        }
        for refused in (
            (("filter", "openalex:W501"), ("per-page", "1"), ("select", "id,referenced_works,abstract_inverted_index")),
            (("filter", "openalex:W501"), ("per-page", "1"), ("select", "id,referenced_works"), ("sort", "x")),
            (("filter", "cites:W501"), ("per-page", "1"), ("select", "id,referenced_works")),
            (("filter", "openalex:W501"), ("per-page", "500"), ("select", "id,referenced_works")),
        ):
            with pytest.raises(SourceAccessDenied):
                gateway._execute(ProviderRequest("openalex", "reference_lists", "/works", refused))
        assert len(providers.sent_requests) == 1
    finally:
        app.close()


def test_reference_lists_refuse_an_example_paper_while_seed_lookups_are_off(tmp_path):
    providers = FakePaperProviders()
    app = build_in_process_app(tmp_path / "home", topics_toml=TOPICS)
    try:
        record_collected_paper(app.connection, openalex_record("W601"))
        add_example_paper(app.connection, "team-safety", "doi:10.5555/w601", added_by="test")
        gateway = make_gateway(app, providers)
        with pytest.raises(SourceAccessDenied, match="example paper of a topic"):
            gateway.reference_lists(["openalex:W601"])
        assert providers.sent_requests == []
    finally:
        app.close()


def test_a_parameter_pattern_must_name_an_allowed_parameter():
    rules_text = packaged_provider_rules_path().read_text()
    broken = rules_text.replace(
        "query_parameter_patterns = { filter =", "query_parameter_patterns = { callback = 'x', filter =", 1
    )
    assert broken != rules_text
    with pytest.raises(ConfigurationError, match="callback"):
        load_provider_access_rules(broken)


# --------------------------------------------------------------------------------------------------------------------
# collect against the fake providers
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
    controlled_clock = ControlledClock(START)
    original_utc_now = clock.utc_now
    for module in list(sys.modules.values()):
        if (
            getattr(module, "__name__", "").startswith("paperwatch")
            and getattr(module, "utc_now", None) is original_utc_now
        ):
            monkeypatch.setattr(module, "utc_now", controlled_clock)
    return controlled_clock


def topic_pool_works() -> list[FakeOpenAlexWork]:
    """Twelve recent candidates on the phrase, each citing both core works; the first two also cite a rarer work."""
    candidates = [
        FakeOpenAlexWork(
            work_id=f"W50{index:02d}",
            title=f"Synthetic {PHRASE} study {index}",
            abstract=f"SYNTHETIC abstract about {PHRASE} for robot teams, number {index}.",
            publication_date=date(2026, 12, 1) + timedelta(days=index % 10),
            referenced_work_ids=CORE_WORKS + ((RARE_WORK,) if index < 2 else ()),
        )
        for index in range(CANDIDATE_COUNT)
    ]
    older = [
        FakeOpenAlexWork(
            work_id=work_id,
            title=f"Foundational planning monitor work {work_id}",
            abstract="SYNTHETIC older abstract on checking joint plans of robots.",
            publication_date=date(2020, 3, 1),
        )
        for work_id in (*CORE_WORKS, RARE_WORK)
    ]
    return candidates + older


def open_app(tmp_path, **replacements):
    return build_in_process_app(
        tmp_path / "home",
        topics_toml=TOPICS,
        config_replacements={
            "daily_promotion_limit = 30": "daily_promotion_limit = 1",
            **replacements,
        },
    )


def collect(app, providers: FakePaperProviders, rules_text: str | None = None) -> None:
    gateway = make_gateway(app, providers, rules_text)
    namespace = argparse.Namespace(fixture_paths=None, skip_searches=False)
    assert run_collect_command(app, namespace, build_gateway=lambda: gateway) == 0


def reference_list_requests(providers: FakePaperProviders) -> list:
    return [
        request
        for request in providers.requests_to("api.openalex.org", "/works")
        if request.url.params.get("select") == "id,referenced_works"
    ]


def works_requested_by_lookup(providers: FakePaperProviders) -> list[str]:
    return [
        work_id
        for request in providers.requests_to("api.openalex.org", "/works")
        if request.url.params.get("select") != "id,referenced_works"
        and request.url.params.get("filter", "").startswith("openalex:")
        for work_id in request.url.params["filter"].removeprefix("openalex:").split("|")
    ]


def paper_of(app, work_id: str) -> str | None:
    return find_paper_id_by_identifier(app.connection, normalize_identifier("openalex", work_id))


@pytest.fixture
def providers(test_clock) -> FakePaperProviders:
    fake = FakePaperProviders(current_time=test_clock)
    fake.openalex_works += topic_pool_works()
    return fake


def test_first_run_adds_the_works_most_cited_by_the_best_candidates_and_ranks_them(tmp_path, providers, capsys):
    app = open_app(tmp_path)
    try:
        collect(app, providers)
        topic_id = topic_id_by_key(app.connection, "team-safety")
        assert len(reference_list_requests(providers)) == 1
        assert sorted(works_requested_by_lookup(providers)) == sorted(CORE_WORKS)  # the rare work stays out
        assert paper_of(app, RARE_WORK) is None
        for work_id in CORE_WORKS:
            paper_id = paper_of(app, work_id)
            assert paper_id is not None
            assert f"core-reference:{topic_id}" in load_discovery_routes(app.connection, paper_id)
        # Scored and ranked in the same run, with the count as discovery evidence.
        core_paper = paper_of(app, CORE_WORKS[0])
        evidence = app.connection.execute(
            "SELECT discovery_evidence FROM candidate_topic_scores WHERE paper_id = ? AND topic_id = ?",
            (core_paper, topic_id),
        ).fetchone()
        assert evidence is not None and evidence[0] == pytest.approx(CITES_A_SEED_STRENGTH)
        route_run = load_route_run(app.connection, f"core-references@{topic_id}")
        assert route_run is not None and (route_run.outcome, route_run.new_records) == ("ran", 2)

        capsys.readouterr()
        run_explain_command(app, argparse.Namespace(paper_reference=core_paper, topic_key=None))
        assert (
            f"referenced by {CANDIDATE_COUNT} of this topic's {CANDIDATE_COUNT} best-ranked candidates "
            "(added to the pool for that reason)" in capsys.readouterr().out
        )
    finally:
        app.close()


def test_a_later_run_fetches_only_new_parents_lists_and_never_looks_a_work_up_twice(tmp_path, providers, test_clock):
    app = open_app(tmp_path)
    try:
        collect(app, providers)
        first_parents = {
            work_id
            for request in reference_list_requests(providers)
            for work_id in request.url.params["filter"].removeprefix("openalex:").split("|")
        }
        lookups_after_first_run = works_requested_by_lookup(providers)
        test_clock.advance(days=1)
        collect(app, providers)
        later_parents = [
            work_id
            for request in reference_list_requests(providers)[1:]
            for work_id in request.url.params["filter"].removeprefix("openalex:").split("|")
        ]
        assert not first_parents & set(later_parents)  # a stored list is never asked for again
        assert works_requested_by_lookup(providers) == lookups_after_first_run
    finally:
        app.close()


def test_a_parent_that_is_later_read_reuses_its_stored_list_and_gets_its_full_treatment(tmp_path, providers):
    app = open_app(tmp_path)
    try:
        collect(app, providers)
        parent_work = "W5005"
        parent_paper = paper_of(app, parent_work)
        assert parent_paper is not None
        stored = app.connection.execute(
            "SELECT 1 FROM reference_list_fetches WHERE paper_id = ?", (parent_paper,)
        ).fetchone()
        assert stored is not None
        add_well_rated_reading(app, parent_paper)
        requests_before = len(providers.sent_requests)
        collect(app, providers)
        single_work_lookups = [
            request
            for request in providers.sent_requests[requests_before:]
            if request.url.host == "api.openalex.org" and request.url.path.startswith("/works/")
        ]
        assert single_work_lookups == []  # no second fetch of its list
        fetch = app.connection.execute(
            "SELECT fetch_status, referenced_work_count FROM reference_fetches WHERE citing_paper_id = ?",
            (parent_paper,),
        ).fetchone()
        assert tuple(fetch) == ("fetched", len(CORE_WORKS))
    finally:
        app.close()


def add_well_rated_reading(app, paper_id: str) -> None:
    topic_id = topic_id_by_key(app.connection, "team-safety")
    edition_id = app.connection.execute(
        "SELECT edition_id FROM paper_editions WHERE paper_id = ?", (paper_id,)
    ).fetchone()[0]
    timestamp = format_utc_timestamp(START)
    with write_transaction(app.connection):
        app.connection.execute(
            """INSERT INTO reviews (review_id, paper_id, edition_id, review_input_key, source_text_sha256,
                   reading_generation, coverage, review_json, reading_record_json, role_name, prompt_version,
                   model_identity, backend_build, completed_at)
               VALUES ('rev_parent', ?, ?, 'rev_parent', 'x', 'initial', 'abstract_only', '{"method": {}}', '{}',
                       'reviewer', 'v', 'm', 'b', ?)""",
            (paper_id, edition_id, timestamp),
        )
        app.connection.execute(
            """INSERT INTO review_topic_assessments (review_id, topic_id, topic_profile_sha256,
                   topic_relevance_sha256, topic_score, score_scale, assessment_json, role_name,
                   prompt_version, assessed_at)
               VALUES ('rev_parent', ?, 'rev_parent', 'r', 90, 'priority_0_to_100',
                       '{"scoring": {"applied_ratings": {"question_fit": 4}}}', 'a', 'v', ?)""",
            (topic_id, timestamp),
        )


def test_a_budget_used_up_mid_stage_stops_the_stage_cleanly_and_keeps_the_lists(tmp_path, providers):
    """The reference lists are fetched, then the daily budget runs out before the works lookup: the lists stay
    stored, nothing is remembered as looked up, the route run says why, and the next day picks up from there."""

    class BudgetUsedUpBeforeLookups(ProviderGateway):
        def get_works(self, provider_ids):
            raise SourceRequestBudgetExhausted("[openalex] the daily request budget is used up")

    app = open_app(tmp_path)
    try:
        topic_id = topic_id_by_key(app.connection, "team-safety")
        gateway = make_gateway(app, providers)
        gateway.__class__ = BudgetUsedUpBeforeLookups
        namespace = argparse.Namespace(fixture_paths=None, skip_searches=False)
        assert run_collect_command(app, namespace, build_gateway=lambda: gateway) == 0
        route_run = load_route_run(app.connection, f"core-references@{topic_id}")
        assert route_run is not None and route_run.outcome == "blocked"
        assert "budget" in (route_run.stop_reason or "")
        assert app.connection.execute("SELECT COUNT(*) FROM reference_list_fetches").fetchone()[0] > 0
        assert app.connection.execute("SELECT COUNT(*) FROM core_reference_lookups").fetchone()[0] == 0
        assert paper_of(app, CORE_WORKS[0]) is None
        lists_sent = len(reference_list_requests(providers))

        collect(app, providers)  # the next run, with budget: no list asked for twice, the works now looked up
        assert len(reference_list_requests(providers)) == lists_sent
        assert paper_of(app, CORE_WORKS[0]) is not None
    finally:
        app.close()


@pytest.mark.usefixtures("every_topic_in_fallback")
def test_a_provider_outage_skips_the_stage_and_the_run_finishes(tmp_path, providers):
    app = open_app(tmp_path)
    try:
        original_respond = providers._respond

        def outage_for_reference_lists(request):
            if request.url.params.get("select") == "id,referenced_works":
                providers.sent_requests.append(request)
                return httpx_response(503)
            return original_respond(request)

        providers.transport = httpx_mock(outage_for_reference_lists)
        collect(app, providers)
        topic_id = topic_id_by_key(app.connection, "team-safety")
        route_run = load_route_run(app.connection, f"core-references@{topic_id}")
        assert route_run is not None and route_run.outcome == "blocked"
        assert works_requested_by_lookup(providers) == []
        assert app.connection.execute("SELECT COUNT(*) FROM reference_list_fetches").fetchone()[0] == 0
        # Screening and promotion still ran.
        assert app.connection.execute("SELECT COUNT(*) FROM paper_promotions").fetchone()[0] == 1
    finally:
        app.close()


def httpx_response(status_code: int):
    import httpx

    return httpx.Response(status_code, headers={"content-type": "text/plain"}, stream=httpx.ByteStream(b"down"))


def httpx_mock(respond):
    import httpx

    return httpx.MockTransport(respond)


@pytest.mark.usefixtures("every_topic_in_fallback")
def test_a_work_removed_by_retention_is_never_looked_up_again(tmp_path, providers, test_clock):
    app = open_app(tmp_path)
    try:
        collect(app, providers)
        promoted = {row[0] for row in app.connection.execute("SELECT paper_id FROM paper_promotions")}
        [work_id] = [work_id for work_id in CORE_WORKS if paper_of(app, work_id) not in promoted]
        core_paper = paper_of(app, work_id)
        lookups = works_requested_by_lookup(providers)
        with write_transaction(app.connection):
            app.connection.execute(
                "UPDATE papers SET discovered_at = '2025-01-01T00:00:00Z' WHERE paper_id = ?", (core_paper,)
            )
            # Below every promotion floor: the floor is the promoted paper's raw score.
            app.connection.execute(
                "UPDATE candidate_topic_scores SET unnormalized_score = -1 WHERE paper_id = ?", (core_paper,)
            )
        outcome = delete_expired_candidates(app.connection, retention_days=90, moment=test_clock())
        assert outcome.papers_deleted >= 1 and paper_of(app, work_id) is None
        test_clock.advance(days=1)
        collect(app, providers)
        assert works_requested_by_lookup(providers) == lookups
        assert paper_of(app, work_id) is None
    finally:
        app.close()


def test_seeds_are_parents_only_when_seed_lookups_are_allowed(tmp_path, providers):
    seed = FakeOpenAlexWork(
        work_id="W8001",
        title="Synthetic example paper on plan checking",
        abstract="SYNTHETIC example abstract.",
        publication_date=date(2021, 5, 1),
        doi="10.5555/example.one",
        referenced_work_ids=("W7999",),
    )
    providers.openalex_works.append(seed)
    for allowed in ("false", "true"):
        app = open_app(
            tmp_path / allowed,
            **{"allow_lookup_by_seed_identifier = false": f"allow_lookup_by_seed_identifier = {allowed}"},
        )
        try:
            add_example_paper(app.connection, "team-safety", "doi:10.5555/example.one", added_by="test")
            providers.sent_requests.clear()
            collect(app, providers)
            listed = {
                work_id
                for request in reference_list_requests(providers)
                for work_id in request.url.params["filter"].removeprefix("openalex:").split("|")
            }
            if allowed == "true":
                assert "W8001" in listed
            else:
                assert "W8001" not in listed
                assert "W8001" not in "\n".join(str(request.url) for request in providers.sent_requests)
        finally:
            app.close()


def test_switching_the_route_off_sends_nothing_and_says_so(tmp_path, providers):
    app = open_app(tmp_path, **{"core_references_enabled = true": "core_references_enabled = false"})
    try:
        collect(app, providers)
        assert reference_list_requests(providers) == []
        topic_id = topic_id_by_key(app.connection, "team-safety")
        route_run = load_route_run(app.connection, f"core-references@{topic_id}")
        assert route_run is not None and route_run.outcome == "off"
    finally:
        app.close()


def answer_reference_lists_without_the_works(providers: FakePaperProviders, answers: int, *, merged_id: bool = False):
    """The next `answers` reference-list requests are answered 200 with no work they asked for: an empty `results`
    list, or (merged_id) one work under an id nobody asked for, as after a merge of works at OpenAlex."""
    import json

    original_respond = providers._respond
    remaining = [answers]

    def respond(request):
        if request.url.params.get("select") == "id,referenced_works" and remaining[0] > 0:
            remaining[0] -= 1
            providers.sent_requests.append(request)
            results = (
                [{"id": "https://openalex.org/W9999999", "referenced_works": [f"https://openalex.org/{CORE_WORKS[0]}"]}]
                if merged_id
                else []
            )
            document = {"meta": {"count": len(results), "per_page": 100}, "results": results}
            import httpx

            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                stream=httpx.ByteStream(json.dumps(document).encode()),
            )
        return original_respond(request)

    providers.transport = httpx_mock(respond)


def fetch_status_of(app, work_id: str) -> str | None:
    row = app.connection.execute(
        "SELECT fetch_status FROM reference_list_fetches WHERE paper_id = ?", (paper_of(app, work_id),)
    ).fetchone()
    return row[0] if row else None


def parents_asked_for(request) -> list[str]:
    return request.url.params["filter"].removeprefix("openalex:").split("|")


@pytest.mark.parametrize("merged_id", [False, True], ids=["empty answer", "answer under another id"])
def test_parents_missing_from_one_answer_are_asked_for_again_on_the_next_run(
    tmp_path, providers, test_clock, merged_id
):
    app = open_app(tmp_path)
    try:
        answer_reference_lists_without_the_works(providers, 1, merged_id=merged_id)
        collect(app, providers)
        [first_request] = reference_list_requests(providers)
        assert works_requested_by_lookup(providers) == []
        assert paper_of(app, "W9999999") is None  # an id nobody asked for is not taken for a parent

        test_clock.advance(days=1)
        collect(app, providers)

        [_first, second_request] = reference_list_requests(providers)
        asked_again = set(parents_asked_for(second_request))
        # The same parents (but the one the first run promoted, which left the pool) are asked for again.
        assert asked_again <= set(parents_asked_for(first_request))
        assert len(asked_again) >= len(parents_asked_for(first_request)) - 1
        assert sorted(works_requested_by_lookup(providers)) == sorted(CORE_WORKS)
        assert {fetch_status_of(app, work_id) for work_id in asked_again} == {"fetched"}
    finally:
        app.close()


def test_a_parent_missing_from_three_answers_is_stored_without_a_record_and_not_asked_again(
    tmp_path, providers, test_clock
):
    app = open_app(tmp_path)
    try:
        answer_reference_lists_without_the_works(providers, 3)
        for _run in range(4):
            collect(app, providers)
            test_clock.advance(days=1)
        requests = reference_list_requests(providers)
        assert len(requests) == 3  # one request per run while unanswered; none once given up
        assert {fetch_status_of(app, work_id) for work_id in parents_asked_for(requests[2])} == {"no_provider_record"}
        assert works_requested_by_lookup(providers) == []
    finally:
        app.close()


def test_parents_asked_for_again_take_at_most_one_request_per_run():
    never_asked = [f"new-{index}" for index in range(150)]
    left_out_before = [f"again-{index}" for index in range(250)]

    chosen = choose_parents_to_ask_for(never_asked, left_out_before, ids_per_request=100)

    assert chosen[:150] == never_asked  # new parents first, all of them, as before
    assert chosen[150:] == left_out_before[:100]  # one request's worth of parents asked for again
