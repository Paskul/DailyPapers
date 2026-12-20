"""A request that was sent and failed makes its work, phrase or batch wait; it does not stop its stage on every run.

For each of the four stages whose own request can fail (citing works, related works, semantic search, core
references) a fake OpenAlex answers HTTP 500 to exactly one work, phrase or batch. The first run pauses OpenAlex and
stops the stage; the later runs (every pause ended in between) ask the others first and come back to the failed one
only after its wait. A run stopped by a pause that was already in force sends nothing and notes nothing.
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from typing import Any

import httpx
import pytest
import test_core_references as core_references_tests
import test_discovery_stages as stage_tests
from conftest import build_in_process_app
from fake_paper_providers import FakeOpenAlexWork, FakePaperProviders
from test_collect_survives_provider_outages import (
    build_gateway,
    build_home_with_a_reading_and_a_seed,
    record_openalex_paper,
    run_collect,
)
from test_discovery_stages import PHRASE, TWO_TOPICS, ControlledClock
from test_failing_lookups_are_given_up import build_plain_gateway, problem_of_asking_for_w1, reference_fetch_of

from paperwatch.core import clock
from paperwatch.core.errors import ProviderUnavailable
from paperwatch.providers.provider_gateway import provider_service_name
from paperwatch.providers.provider_pauses import counts_against_the_record
from paperwatch.storage.database import write_transaction
from paperwatch.storage.service_health import record_service_pause_until
from paperwatch.storage.source_checkpoints import load_source_checkpoint

SECOND_SEED_WORK = "W101"
SECOND_SEED_DOI = "10.5555/seed.two"
FAILED_REQUEST_WAIT = timedelta(days=7)


@pytest.fixture
def controlled_clock(monkeypatch) -> ControlledClock:
    moment = ControlledClock(stage_tests.START)
    original_utc_now = clock.utc_now
    for module in list(sys.modules.values()):
        if (
            getattr(module, "__name__", "").startswith("paperwatch")
            and getattr(module, "utc_now", None) is original_utc_now
        ):
            monkeypatch.setattr(module, "utc_now", moment)
    return moment


@pytest.fixture
def stage_providers(controlled_clock) -> FakePaperProviders:
    return FakePaperProviders(current_time=controlled_clock)


@pytest.fixture
def core_providers(controlled_clock) -> FakePaperProviders:
    fake = FakePaperProviders(current_time=controlled_clock)
    fake.openalex_works += core_references_tests.topic_pool_works()
    return fake


def answer_500_when(
    providers: FakePaperProviders,
    is_failing,
    host: str = "api.openalex.org",
    status: int = 500,
    headers: dict[str, str] | None = None,
) -> list[httpx.Request]:
    """The fake OpenAlex answers `status` (HTTP 500 unless given) to each request `is_failing` accepts. Returns those requests."""
    failed: list[httpx.Request] = []
    answer_normally = providers.transport

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.host == host and is_failing(request):
            failed.append(request)
            providers.sent_requests.append(request)
            return httpx.Response(
                status, headers={"content-type": "text/plain", **(headers or {})}, stream=httpx.ByteStream(b"")
            )
        return answer_normally.handle_request(request)

    providers.transport = httpx.MockTransport(respond)
    return failed


def end_every_pause(app) -> None:
    with write_transaction(app.connection):
        app.connection.execute("UPDATE service_state SET paused_until = NULL")


def pause_openalex_for_an_hour(app, controlled_clock) -> None:
    with write_transaction(app.connection):
        record_service_pause_until(
            app.connection, provider_service_name("openalex"), controlled_clock.moment + timedelta(hours=1), "synthetic"
        )


def collect_after_pauses_ended(app, providers: FakePaperProviders, collect_function=stage_tests.collect) -> None:
    end_every_pause(app)
    collect_function(app, providers)


def retry_notes(app, prefix: str) -> list[str]:
    return [
        row[0]
        for row in app.connection.execute(
            "SELECT search_key FROM source_checkpoints WHERE search_key LIKE ?", (prefix + "%",)
        )
    ]


# --------------------------------------------------------------------------------------------------------------------
# Citing works
# --------------------------------------------------------------------------------------------------------------------


def catalog_two_public_seeds(app, providers: FakePaperProviders) -> tuple[str, str]:
    first = stage_tests.catalog_public_seed(app)
    second = stage_tests.catalog_public_seed(app, work_id=SECOND_SEED_WORK, doi=SECOND_SEED_DOI)
    providers.openalex_works += stage_tests.citing_works_of("W100", 2) + stage_tests.citing_works_of(
        SECOND_SEED_WORK, 2
    )
    return first, second


def test_a_work_whose_citing_works_request_always_fails_waits_and_the_other_work_is_walked(
    tmp_path, stage_providers, controlled_clock
):
    app = stage_tests.open_app(tmp_path, allow_lookup_by_seed_identifier=("false", "true"))
    try:
        failing_seed, other_seed = catalog_two_public_seeds(app, stage_providers)
        failed = answer_500_when(
            stage_providers, lambda request: request.url.params.get("filter", "").startswith("cites:W100")
        )
        stage_tests.collect(app, stage_providers)
        assert len(failed) == 1  # the failed request stopped the stage for that run
        assert retry_notes(app, "openalex-citing-retry:") == [f"openalex-citing-retry:{failing_seed}"]
        assert load_source_checkpoint(app.connection, f"openalex-citing:{failing_seed}") is None  # not given up

        collect_after_pauses_ended(app, stage_providers)
        assert len(failed) == 1  # not asked again within its wait
        walked = load_source_checkpoint(app.connection, f"openalex-citing:{other_seed}")
        assert walked is not None and walked.coverage_status == "exhausted"  # the stage made progress

        controlled_clock.advance(days=8)
        collect_after_pauses_ended(app, stage_providers)
        assert len(failed) == 2  # asked again after the wait
        assert len(stage_tests.citing_requests(stage_providers)) == 3  # W100 twice, W101 once
    finally:
        app.close()


def test_a_citing_works_run_stopped_by_a_pause_in_force_notes_no_failure(tmp_path, stage_providers, controlled_clock):
    app = stage_tests.open_app(tmp_path, allow_lookup_by_seed_identifier=("false", "true"))
    try:
        failing_seed, _other = catalog_two_public_seeds(app, stage_providers)
        pause_openalex_for_an_hour(app, controlled_clock)
        stage_tests.collect(app, stage_providers)
        assert stage_tests.citing_requests(stage_providers) == []
        assert retry_notes(app, "openalex-citing-retry:") == []

        end_every_pause(app)
        stage_tests.collect(app, stage_providers)
        assert len(stage_tests.citing_requests(stage_providers)) == 2  # asked as if nothing had happened
        assert failing_seed
    finally:
        app.close()


# --------------------------------------------------------------------------------------------------------------------
# Related works
# --------------------------------------------------------------------------------------------------------------------


def related_works_of_two_seeds() -> list[FakeOpenAlexWork]:
    return [
        FakeOpenAlexWork(
            work_id,
            f"Synthetic seed {work_id}",
            "SYNTHETIC.",
            date(2020, 5, 1),
            doi=doi,
            related_work_ids=(related_id,),
        )
        for work_id, doi, related_id in (
            ("W100", "10.5555/seed.one", "W801"),
            (SECOND_SEED_WORK, SECOND_SEED_DOI, "W802"),
        )
    ] + [
        FakeOpenAlexWork("W801", "Synthetic related one", "SYNTHETIC.", date(2021, 1, 1)),
        FakeOpenAlexWork("W802", "Synthetic related two", "SYNTHETIC.", date(2022, 1, 1)),
    ]


def test_a_source_whose_related_works_request_always_fails_waits_and_the_other_source_is_asked(
    tmp_path, stage_providers, controlled_clock
):
    app = stage_tests.open_app(tmp_path, allow_lookup_by_seed_identifier=("false", "true"))
    try:
        failing_seed = stage_tests.catalog_public_seed(app)
        other_seed = stage_tests.catalog_public_seed(app, work_id=SECOND_SEED_WORK, doi=SECOND_SEED_DOI)
        stage_providers.openalex_works += related_works_of_two_seeds()
        failed = answer_500_when(
            stage_providers, lambda request: request.url.params.get("filter", "") == "related_to:W100"
        )
        stage_tests.collect(app, stage_providers)
        assert len(failed) == 1
        assert retry_notes(app, "openalex-related-retry:") == [f"openalex-related-retry:{failing_seed}"]

        collect_after_pauses_ended(app, stage_providers)
        assert len(failed) == 1
        assert load_source_checkpoint(app.connection, f"openalex-related:{other_seed}") is not None
        assert load_source_checkpoint(app.connection, f"openalex-related:{failing_seed}") is None

        controlled_clock.advance(days=8)
        collect_after_pauses_ended(app, stage_providers)
        assert len(failed) == 2
        assert len(stage_tests.related_requests(stage_providers)) == 3
    finally:
        app.close()


def test_a_related_works_run_stopped_by_a_pause_in_force_notes_no_failure(tmp_path, stage_providers, controlled_clock):
    app = stage_tests.open_app(tmp_path, allow_lookup_by_seed_identifier=("false", "true"))
    try:
        stage_tests.catalog_public_seed(app)
        stage_providers.openalex_works += related_works_of_two_seeds()
        pause_openalex_for_an_hour(app, controlled_clock)
        stage_tests.collect(app, stage_providers)
        assert stage_tests.related_requests(stage_providers) == []
        assert retry_notes(app, "openalex-related-retry:") == []
    finally:
        app.close()


# --------------------------------------------------------------------------------------------------------------------
# Semantic search
# --------------------------------------------------------------------------------------------------------------------


def test_a_phrase_whose_semantic_search_always_fails_waits_and_the_other_phrase_is_searched(
    tmp_path, stage_providers, controlled_clock
):
    app = stage_tests.open_app(tmp_path, topics_toml=TWO_TOPICS)
    try:
        failed = answer_500_when(stage_providers, lambda request: request.url.params.get("search.semantic") == PHRASE)
        stage_tests.collect(app, stage_providers)
        assert len(failed) == 1
        [note] = retry_notes(app, "openalex-semantic-retry:")

        collect_after_pauses_ended(app, stage_providers)
        assert len(failed) == 1  # not asked again within its wait
        asked = {request.url.params["search.semantic"] for request in stage_tests.semantic_requests(stage_providers)}
        assert asked == {PHRASE, "proof assistant"}  # the other phrase was searched
        completed = [
            row[0]
            for row in app.connection.execute(
                "SELECT search_key FROM source_checkpoints WHERE search_key LIKE 'openalex-semantic:%'"
            )
        ]
        assert len(completed) == 1 and note.removeprefix("openalex-semantic-retry:") not in completed[0]

        controlled_clock.advance(days=8)
        collect_after_pauses_ended(app, stage_providers)
        assert len(failed) == 2
    finally:
        app.close()


def test_a_semantic_search_run_stopped_by_a_pause_in_force_notes_no_failure(
    tmp_path, stage_providers, controlled_clock
):
    app = stage_tests.open_app(tmp_path, topics_toml=TWO_TOPICS)
    try:
        pause_openalex_for_an_hour(app, controlled_clock)
        stage_tests.collect(app, stage_providers)
        assert stage_tests.semantic_requests(stage_providers) == []
        assert retry_notes(app, "openalex-semantic-retry:") == []
    finally:
        app.close()


# --------------------------------------------------------------------------------------------------------------------
# Core references
# --------------------------------------------------------------------------------------------------------------------

PARENTS_PER_REQUEST = 4


def parents_of(request: httpx.Request) -> set[str]:
    return set(core_references_tests.parents_asked_for(request))


def fail_the_first_batch_of_reference_lists(providers: FakePaperProviders, failed_parents: set[str]) -> list:
    """HTTP 500 for every reference-list request that holds a parent of the first one asked (the first batch)."""

    def is_failing(request: httpx.Request) -> bool:
        if request.url.params.get("select") != "id,referenced_works":
            return False
        if not failed_parents:
            failed_parents.update(parents_of(request))
        return bool(parents_of(request) & failed_parents)

    return answer_500_when(providers, is_failing)


def test_the_parents_of_a_failed_batch_wait_and_other_parents_are_asked(
    tmp_path, core_providers, controlled_clock, monkeypatch
):
    monkeypatch.setattr(
        "paperwatch.pipeline.discovery.core_references_stage.MAXIMUM_OPENALEX_IDS_PER_REQUEST", PARENTS_PER_REQUEST
    )
    app = core_references_tests.open_app(tmp_path)
    try:
        failed_parents: set[str] = set()
        failed = fail_the_first_batch_of_reference_lists(core_providers, failed_parents)
        core_references_tests.collect(app, core_providers)
        assert len(failed) == 1 and len(failed_parents) == PARENTS_PER_REQUEST
        assert len(retry_notes(app, "openalex-reference-list-retry:")) == PARENTS_PER_REQUEST

        collect_after_pauses_ended(app, core_providers, core_references_tests.collect)
        assert len(failed) == 1  # none of the failed batch's parents was asked again
        later_requests = core_references_tests.reference_list_requests(core_providers)[1:]
        assert later_requests and all(not parents_of(request) & failed_parents for request in later_requests)
        fetched = app.connection.execute("SELECT COUNT(*) FROM reference_list_fetches").fetchone()[0]
        assert fetched >= 1  # the stage made progress with other parents

        controlled_clock.advance(days=8)
        collect_after_pauses_ended(app, core_providers, core_references_tests.collect)
        assert len(failed) == 2  # the failed batch is asked again after its wait
    finally:
        app.close()


def test_a_core_references_run_stopped_by_a_pause_in_force_notes_no_failure(tmp_path, core_providers, controlled_clock):
    app = core_references_tests.open_app(tmp_path)
    try:
        pause_openalex_for_an_hour(app, controlled_clock)
        core_references_tests.collect(app, core_providers)
        assert core_references_tests.reference_list_requests(core_providers) == []
        assert retry_notes(app, "openalex-reference-list-retry:") == []
    finally:
        app.close()


def test_a_batch_of_cited_works_that_always_fails_waits_and_other_works_are_looked_up(
    tmp_path, core_providers, controlled_clock, monkeypatch
):
    monkeypatch.setattr("paperwatch.pipeline.discovery.core_references_stage.MAXIMUM_OPENALEX_IDS_PER_REQUEST", 1)
    app = core_references_tests.open_app(tmp_path)
    try:
        failing_work: list[str] = []

        def is_failing_lookup(request: httpx.Request) -> bool:
            if request.url.params.get("select") == "id,referenced_works":
                return False
            if not request.url.params.get("filter", "").startswith("openalex:"):
                return False
            if not failing_work:
                failing_work.append(request.url.params["filter"])
            return request.url.params["filter"] == failing_work[0]

        failed = answer_500_when(core_providers, is_failing_lookup)
        core_references_tests.collect(app, core_providers)
        assert len(failed) == 1
        [note] = retry_notes(app, "openalex-cited-work-retry:")
        assert app.connection.execute("SELECT COUNT(*) FROM core_reference_lookups").fetchone()[0] == 0

        collect_after_pauses_ended(app, core_providers, core_references_tests.collect)
        assert len(failed) == 1  # the failed work is not the first one asked
        looked_up = core_references_tests.works_requested_by_lookup(core_providers)
        assert set(looked_up) - {failing_work[0].removeprefix("openalex:")}  # other works were looked up
        assert app.connection.execute("SELECT COUNT(*) FROM core_reference_lookups").fetchone()[0] >= 1

        controlled_clock.advance(days=8)
        collect_after_pauses_ended(app, core_providers, core_references_tests.collect)
        assert len(failed) == 2
        assert note.endswith(failing_work[0].removeprefix("openalex:"))
    finally:
        app.close()


def test_a_run_stopped_by_a_pause_in_force_notes_no_failed_cited_works(tmp_path, core_providers, controlled_clock):
    app = core_references_tests.open_app(tmp_path)
    try:
        core_references_tests.collect(app, core_providers)  # lists fetched, works looked up
        end_every_pause(app)
        pause_openalex_for_an_hour(app, controlled_clock)
        core_references_tests.collect(app, core_providers)
        assert retry_notes(app, "openalex-cited-work-retry:") == []
    finally:
        app.close()


def test_a_topic_whose_recommendations_request_always_fails_waits_and_the_other_topic_is_asked(
    tmp_path, stage_providers, controlled_clock
):
    app = stage_tests.open_app(tmp_path, topics_toml=TWO_TOPICS, allow_lookup_by_seed_identifier=("false", "true"))
    try:
        stage_tests.catalog_public_seed(app)
        stage_tests.catalog_public_seed(app, "proof-tools", work_id="W555", doi="10.5555/seed.other")
        stage_providers.semantic_scholar_recommendations = [stage_tests.recommended_paper(1)]
        failed = answer_500_when(
            stage_providers,
            lambda request: stage_tests.SEED_DOI in request.content.decode(),
            host="api.semanticscholar.org",
        )
        stage_tests.collect(app, stage_providers)
        assert len(failed) == 1
        assert len(retry_notes(app, "s2-recommended-retry:")) == 1

        collect_after_pauses_ended(app, stage_providers)
        assert len(failed) == 1  # not asked again within its wait
        other_requests = [
            request
            for request in stage_tests.recommendation_requests(stage_providers)
            if "seed.other" in request.content.decode()
        ]
        assert other_requests  # the other topic was asked

        controlled_clock.advance(days=8)
        collect_after_pauses_ended(app, stage_providers)
        assert len(failed) == 2
    finally:
        app.close()


def test_a_run_stopped_by_a_pause_in_force_notes_no_failed_recommendations(tmp_path, stage_providers, controlled_clock):
    app = stage_tests.open_app(tmp_path, allow_lookup_by_seed_identifier=("false", "true"))
    try:
        stage_tests.catalog_public_seed(app)
        stage_providers.semantic_scholar_recommendations = [stage_tests.recommended_paper(1)]
        with write_transaction(app.connection):
            record_service_pause_until(
                app.connection,
                provider_service_name("semanticscholar"),
                controlled_clock.moment + timedelta(hours=1),
                "synthetic",
            )
        stage_tests.collect(app, stage_providers)
        assert stage_tests.recommendation_requests(stage_providers) == []
        assert retry_notes(app, "s2-recommended-retry:") == []
    finally:
        app.close()


# --------------------------------------------------------------------------------------------------------------------
# A rate limit (HTTP 429) says something about the caller, never about the record asked for
# --------------------------------------------------------------------------------------------------------------------

SPENT_ALLOWANCE = {"X-RateLimit-Remaining-USD": "0"}
RATE_LIMITS = [
    pytest.param(429, {}, id="429 refused again after the retry"),
    pytest.param(429, SPENT_ALLOWANCE, id="429 with the day's allowance reported spent"),
]


@pytest.mark.parametrize(("status", "headers"), RATE_LIMITS)
@pytest.mark.parametrize(
    ("is_refused", "retry_prefix"),
    [
        pytest.param(
            lambda request: request.url.params.get("filter", "").startswith("cites:"),
            "openalex-citing-retry:",
            id="citing",
        ),
        pytest.param(
            lambda request: request.url.params.get("filter", "").startswith("related_to:"),
            "openalex-related-retry:",
            id="related",
        ),
        pytest.param(
            lambda request: "search.semantic" in request.url.params, "openalex-semantic-retry:", id="semantic"
        ),
    ],
)
def test_a_rate_limit_notes_no_wait_for_citing_related_and_semantic_requests(
    tmp_path, stage_providers, status, headers, is_refused, retry_prefix
):
    app = stage_tests.open_app(tmp_path, topics_toml=TWO_TOPICS, allow_lookup_by_seed_identifier=("false", "true"))
    try:
        stage_tests.catalog_public_seed(app)
        stage_providers.openalex_works += related_works_of_two_seeds() + stage_tests.citing_works_of("W100", 2)
        refused = answer_500_when(stage_providers, is_refused, status=status, headers=headers)
        stage_tests.collect(app, stage_providers)
        assert refused  # the request was sent and refused
        assert retry_notes(app, retry_prefix) == []
    finally:
        app.close()


def test_a_rate_limit_notes_no_wait_for_recommendations(tmp_path, stage_providers):
    app = stage_tests.open_app(tmp_path, allow_lookup_by_seed_identifier=("false", "true"))
    try:
        stage_tests.catalog_public_seed(app)
        refused = answer_500_when(stage_providers, lambda request: True, host="api.semanticscholar.org", status=429)
        stage_tests.collect(app, stage_providers)
        assert refused
        assert retry_notes(app, "s2-recommended-retry:") == []
    finally:
        app.close()


@pytest.mark.parametrize(("status", "headers"), RATE_LIMITS)
def test_a_rate_limit_notes_no_wait_for_reference_lists_and_cited_works(
    tmp_path, core_providers, monkeypatch, status, headers
):
    monkeypatch.setattr("paperwatch.pipeline.discovery.core_references_stage.MAXIMUM_OPENALEX_IDS_PER_REQUEST", 2)
    app = core_references_tests.open_app(tmp_path)
    try:
        refused = answer_500_when(
            core_providers,
            lambda request: request.url.params.get("select") == "id,referenced_works",
            status=status,
            headers=headers,
        )
        core_references_tests.collect(app, core_providers)
        assert refused
        assert retry_notes(app, "openalex-reference-list-retry:") == []

        core_providers.transport = httpx.MockTransport(FakePaperProviders._respond.__get__(core_providers))
        end_every_pause(app)
        core_references_tests.collect(app, core_providers)  # the lists are fetched now
        answer_500_when(
            core_providers,
            lambda request: (
                request.url.params.get("filter", "").startswith("openalex:")
                and request.url.params.get("select") != "id,referenced_works"
            ),
            status=status,
            headers=headers,
        )
        end_every_pause(app)
        core_references_tests.collect(app, core_providers)
        assert retry_notes(app, "openalex-cited-work-retry:") == []
    finally:
        app.close()


@pytest.mark.parametrize(("status", "headers", "attempts"), [(429, {}, 0), (429, SPENT_ALLOWANCE, 0), (500, {}, 1)])
def test_a_rate_limit_uses_up_no_reference_attempt_but_a_500_does(tmp_path, capsys, status, headers, attempts):
    app, providers = build_home_with_a_reading_and_a_seed(tmp_path)
    try:
        answer_500_when(providers, lambda request: request.url.path == "/works/W1", status=status, headers=headers)
        run_collect(app, build_gateway(app, providers), capsys)
        assert reference_fetch_of(app, "W1")["attempts"] == attempts
    finally:
        app.close()


def test_the_gateway_marks_a_429_as_rate_limited_and_a_503_as_not(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    try:
        record_openalex_paper(app, "W1", "Runtime monitoring of joint robot plans")
        providers = FakePaperProviders(
            openalex_works=[FakeOpenAlexWork("W1", "Runtime monitoring of joint robot plans", "S.", date(2024, 3, 1))]
        )
        answer: dict[str, Any] = {"status": 503, "headers": {}}
        providers.transport = httpx.MockTransport(
            lambda request: httpx.Response(
                answer["status"],
                headers={"content-type": "text/plain", **answer["headers"]},
                stream=httpx.ByteStream(b""),
            )
        )
        gateway = build_plain_gateway(app, providers)
        outcomes = []
        for status, headers in ((503, {}), (429, {}), (429, SPENT_ALLOWANCE)):
            end_every_pause(app)
            answer.update(status=status, headers=headers)
            problem = problem_of_asking_for_w1(gateway)
            assert isinstance(problem, ProviderUnavailable)
            outcomes.append((problem.rate_limited, counts_against_the_record(problem)))
        assert outcomes == [(False, True), (True, False), (True, False)]
    finally:
        app.close()
