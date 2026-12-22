"""Paper identity, editions, and the reading key.

One canonical paper per work (merged only on identifier links), similar titles flagged but never merged, editions
kept apart, and a reading repeated only for changed text or an explicit operator reread.
"""

from __future__ import annotations

import functools
import json
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import EXAMPLE_TOPIC_TOML, apply_test_topics, topic_id_by_key

from paperwatch.app.context import AppContext
from paperwatch.app.worker.work_cycle import WorkCycleOutcome, run_single_work_cycle
from paperwatch.core.errors import SourceInputError
from paperwatch.core.paper_records import CollectedPaperRecord, RawIdentifier
from paperwatch.core.scholarly_identifiers import NormalizedIdentifier, normalize_identifier
from paperwatch.interfaces.cli.commands.init_command import run_init_command
from paperwatch.models.fake_client import FakeModelClient
from paperwatch.roles.fake_answers import build_fake_model_client
from paperwatch.storage.catalog import record_collected_paper
from paperwatch.storage.promotions import promote_paper_directly_and_queue_review
from paperwatch.storage.research_graph import (
    build_comparison_key,
    record_citation_edge,
    record_comparison,
    resolve_citation_edges,
)
from paperwatch.storage.source_checkpoints import (
    SearchCoverageStatus,
    SourceCheckpoint,
    load_source_checkpoint,
    save_source_checkpoint,
)
from paperwatch.topics.research_profile import compute_assessment_profile_sha256

BASE_RECORD = CollectedPaperRecord(
    provider="arxiv",
    provider_paper_id="2411.05555v1",
    title="Checking Joint Robot Plans Against Human Exits (synthetic)",
    authors=("C. Synthetic", "D. Fixture"),
    abstract="SYNTHETIC. A monitor rejects joint robot plans that would block a marked human exit.",
    first_published_date="2026-11-01",
    latest_revision_date=None,
    source_version=None,
    discovery_route="test:arxiv-feed",
)


# --------------------------------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------------------------------


def load_test_app(home_dir: Path, model_client: FakeModelClient | None = None) -> AppContext:
    run_init_command(home_dir, None)
    app = AppContext.load(home_dir, model_backend=model_client or build_fake_model_client())
    apply_test_topics(app.connection, EXAMPLE_TOPIC_TOML)
    return app


def collect(app: AppContext, collected_record: CollectedPaperRecord) -> tuple[str, bool]:
    """Catalog the record and queue a reading if needed, exactly like `paperwatch collect`."""
    paper_id = record_collected_paper(app.connection, collected_record).paper_id
    return paper_id, promote_paper_directly_and_queue_review(app.connection, paper_id, max_attempts=3)


def drain_queue(app: AppContext) -> list[WorkCycleOutcome]:
    outcomes: list[WorkCycleOutcome] = []
    while (outcome := run_single_work_cycle(app, probe_paused_model_now=False).outcome) != WorkCycleOutcome.NO_JOB_DUE:
        outcomes.append(outcome)
    return outcomes


def count_rows(connection: sqlite3.Connection, table_name: str) -> int:
    return connection.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]  # noqa: S608  # table names come from COUNTED_TABLES


# --------------------------------------------------------------------------------------------------------------------
# Identifier normalization
# --------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "scheme, raw_value, expected",
    [
        ("doi", "https://doi.org/10.1109/LRA.2026.0001", NormalizedIdentifier("doi", "10.1109/lra.2026.0001")),
        ("DOI", "doi:10.1109/LRA.2026.0001", NormalizedIdentifier("doi", "10.1109/lra.2026.0001")),
        ("doi", "http://dx.doi.org/10.1000%2Fabc", NormalizedIdentifier("doi", "10.1000/abc")),
        ("arxiv", "arXiv:2411.01234v3", NormalizedIdentifier("arxiv", "2411.01234", 3)),
        ("arxiv", "https://arxiv.org/pdf/2411.01234v2.pdf", NormalizedIdentifier("arxiv", "2411.01234", 2)),
        ("arxiv", "2411.01234", NormalizedIdentifier("arxiv", "2411.01234", None)),
        ("arxiv", "math.gt/0309136v1", NormalizedIdentifier("arxiv", "math.GT/0309136", 1)),
        ("arxiv", "hep-th/9901001", NormalizedIdentifier("arxiv", "hep-th/9901001", None)),
        ("openalex", "https://openalex.org/w4400000001", NormalizedIdentifier("openalex", "W4400000001")),
        ("fixture", "  demo-0001 ", NormalizedIdentifier("fixture", "demo-0001")),
    ],
)
def test_identifiers_are_normalized(scheme, raw_value, expected):
    assert normalize_identifier(scheme, raw_value) == expected


@pytest.mark.parametrize(
    "scheme, raw_value",
    [
        ("doi", "not-a-doi"),
        ("arxiv", "2411.1"),
        ("openalex", "A123"),
        ("bad scheme", "x"),
        ("fixture", "  "),
    ],
)
def test_malformed_identifiers_are_rejected(scheme, raw_value):
    with pytest.raises(SourceInputError):
        normalize_identifier(scheme, raw_value)


# --------------------------------------------------------------------------------------------------------------------
# Identity: two routes, linked identifiers, possible matches
# --------------------------------------------------------------------------------------------------------------------


def test_same_work_by_two_routes_is_one_paper_with_two_editions(tmp_path):
    app = load_test_app(tmp_path)
    arxiv_paper_id, _ = collect(app, BASE_RECORD)
    openalex_sighting = replace(
        BASE_RECORD,
        provider="openalex",
        provider_paper_id="W4400000009",
        discovery_route="test:openalex-search",
        title=BASE_RECORD.title.upper(),  # a different title must not matter
        linked_identifiers=(
            RawIdentifier("doi", "10.48550/arXiv.2411.05555"),
            RawIdentifier("doi", "10.1109/LRA.2026.5555"),
        ),
    )
    openalex_outcome = record_collected_paper(app.connection, openalex_sighting)

    assert openalex_outcome.paper_id == arxiv_paper_id and not openalex_outcome.was_newly_created
    assert count_rows(app.connection, "papers") == 1
    assert sorted(
        tuple(row) for row in app.connection.execute("SELECT provider, provider_paper_id FROM paper_aliases")
    ) == [
        ("arxiv", "2411.05555"),
        ("doi", "10.1109/lra.2026.5555"),
        ("doi", "10.48550/arxiv.2411.05555"),
        ("openalex", "W4400000009"),
    ]
    assert sorted(row[0] for row in app.connection.execute("SELECT edition_key FROM paper_editions")) == [
        "arxiv:2411.05555@v1",
        "openalex:W4400000009",
    ]
    assert sorted(row[0] for row in app.connection.execute("SELECT route FROM paper_discoveries")) == [
        "test:arxiv-feed",
        "test:openalex-search",
    ]
    paper_row = app.connection.execute("SELECT title, origin_route FROM papers").fetchone()
    assert (paper_row["title"], paper_row["origin_route"]) == (BASE_RECORD.title, "test:arxiv-feed")

    # A later sighting of the publisher DOI alone (another route) still finds the same paper.
    journal_sighting = replace(
        BASE_RECORD,
        provider="doi",
        provider_paper_id="https://doi.org/10.1109/LRA.2026.5555",
        discovery_route="test:journal-toc",
    )
    assert record_collected_paper(app.connection, journal_sighting).paper_id == arxiv_paper_id


def test_similar_title_without_identifier_link_is_flagged_not_merged(tmp_path):
    app = load_test_app(tmp_path)
    first_paper_id, _ = collect(app, BASE_RECORD)
    look_alike = replace(
        BASE_RECORD,
        provider="openalex",
        provider_paper_id="W1",
        title=BASE_RECORD.title + "  ",
        authors=("D. Fixture",),
        discovery_route="test:openalex-search",
    )
    look_alike_outcome = record_collected_paper(app.connection, look_alike)

    assert look_alike_outcome.was_newly_created and look_alike_outcome.paper_id != first_paper_id
    assert look_alike_outcome.possible_match_paper_ids == (first_paper_id,)
    [match_row] = app.connection.execute("SELECT * FROM paper_possible_matches").fetchall()
    # One family name in common, and not the first author: suspected only (an author list is public, so one shared
    # name is no agreement).
    assert match_row["match_reason"] == "same_title" and match_row["resolution"] == "unresolved"
    assert json.loads(match_row["evidence_json"])["shared_family_names"] == ["fixture"]


def test_record_linking_two_existing_papers_is_flagged_not_merged(tmp_path):
    app = load_test_app(tmp_path)
    arxiv_paper_id, _ = collect(app, BASE_RECORD)
    journal_paper_id, _ = collect(
        app,
        replace(
            BASE_RECORD,
            provider="doi",
            provider_paper_id="10.1109/x.1",
            title="A Journal Paper That Looks Different",
            abstract="Other text.",
        ),
    )
    bridging_record = replace(
        BASE_RECORD,
        provider="openalex",
        provider_paper_id="W77",
        linked_identifiers=(RawIdentifier("arxiv", "2411.05555"), RawIdentifier("doi", "10.1109/X.1")),
    )
    bridging_outcome = record_collected_paper(app.connection, bridging_record)

    # Its claims point at two papers: they contradict each other, so it joins neither and nothing is merged.
    assert bridging_outcome.was_newly_created
    assert set(bridging_outcome.possible_match_paper_ids) == {arxiv_paper_id, journal_paper_id}
    assert count_rows(app.connection, "papers") == 3
    match_reasons = {
        row["second_paper_id"] if row["first_paper_id"] == bridging_outcome.paper_id else row["first_paper_id"]: row[
            "match_reason"
        ]
        for row in app.connection.execute("SELECT * FROM paper_possible_matches")
    }
    assert match_reasons == {
        arxiv_paper_id: "same_title_shared_author",  # the first reason found is kept
        journal_paper_id: "linked_identifier_uncorroborated",
    }
    doi_owner = app.connection.execute(
        "SELECT paper_id FROM paper_aliases WHERE provider = 'doi' AND provider_paper_id = '10.1109/x.1'"
    ).fetchone()
    assert doi_owner["paper_id"] == journal_paper_id  # the alias was not stolen


# --------------------------------------------------------------------------------------------------------------------
# Reading identity: what does and does not cause another reading
# --------------------------------------------------------------------------------------------------------------------


def test_title_route_topic_and_model_changes_never_trigger_another_reading(tmp_path):
    fake_model = build_fake_model_client()
    app = load_test_app(tmp_path, fake_model)
    paper_id, was_queued = collect(app, BASE_RECORD)
    assert was_queued and drain_queue(app) == [WorkCycleOutcome.JOB_COMPLETED]

    # A new revision whose only change is the title, the same version seen by another route, and a restart.
    assert not collect(app, replace(BASE_RECORD, provider_paper_id="2411.05555v2", title="Renamed (synthetic)"))[1]
    assert not collect(app, replace(BASE_RECORD, discovery_route="test:openalex-search"))[1]
    app.close()

    # A topic change and a model upgrade (new identity) on restart.
    upgraded_model = build_fake_model_client()
    app = AppContext.load(tmp_path, model_backend=upgraded_model)
    apply_test_topics(app.connection, EXAMPLE_TOPIC_TOML.replace("Can a runtime monitor", "Could a monitor"))
    assert not collect(app, BASE_RECORD)[1]
    assert drain_queue(app) == []  # empty queue: no inference call
    # One reading = one reviewer call + one topic-assessment call; nothing after the model upgrade.
    assert [request.role_name for request in fake_model.received_requests] == ["reviewer", "topic_assessor"]
    assert upgraded_model.received_requests == []
    assert count_rows(app.connection, "reviews") == 1 and count_rows(app.connection, "jobs") == 1
    assert (
        app.connection.execute("SELECT status FROM papers WHERE paper_id = ?", (paper_id,)).fetchone()[0] == "complete"
    )


def test_changed_text_gets_a_new_reading_and_identical_text_does_not(tmp_path):
    app = load_test_app(tmp_path)
    collect(app, BASE_RECORD)
    drain_queue(app)
    whitespace_only_change = replace(
        BASE_RECORD, provider_paper_id="2411.05555v2", abstract=str(BASE_RECORD.abstract).replace(" ", "   ")
    )
    assert not collect(app, whitespace_only_change)[1]

    revised_text = replace(
        BASE_RECORD,
        provider_paper_id="2411.05555v3",
        latest_revision_date="2026-11-15",
        abstract=f"{BASE_RECORD.abstract} Version 3 adds a hardware experiment.",
    )
    assert collect(app, revised_text)[1]
    assert drain_queue(app) == [WorkCycleOutcome.JOB_COMPLETED]
    review_rows = app.connection.execute(
        """SELECT edition.edition_key FROM reviews JOIN paper_editions AS edition USING (edition_id)
           ORDER BY reviews.completed_at, edition.edition_key"""
    ).fetchall()
    assert [row[0] for row in review_rows] == ["arxiv:2411.05555@v1", "arxiv:2411.05555@v3"]
    paper_row = app.connection.execute("SELECT source_version, latest_revision_date FROM papers").fetchone()
    assert (paper_row["source_version"], paper_row["latest_revision_date"]) == ("v3", "2026-11-15")


def test_a_title_only_record_is_never_queued_and_its_arriving_abstract_queues_the_one_reading(tmp_path):
    fake_model = build_fake_model_client()
    app = load_test_app(tmp_path, fake_model)
    _paper_id, was_queued = collect(app, replace(BASE_RECORD, abstract=None))
    assert not was_queued  # its only text is the title: a reading of a bare title is never queued
    assert count_rows(app.connection, "jobs") == 0
    assert collect(app, BASE_RECORD)[1]  # same edition, now with its abstract: newly available text

    outcomes = drain_queue(app)
    assert outcomes == [WorkCycleOutcome.JOB_COMPLETED]
    assert len(fake_model.requests_for_role("reviewer")) == 1
    [review_row] = app.connection.execute("SELECT source_text_sha256, review_input_key FROM reviews").fetchall()
    assert review_row["review_input_key"].startswith("abstract_only:sha256:")
    assert app.connection.execute("SELECT status FROM papers").fetchone()[0] == "complete"
    assert app.connection.execute("SELECT abstract FROM papers").fetchone()[0] == BASE_RECORD.abstract


def test_operator_reread_gets_its_own_generation_and_review(initialized_home):
    initialized_home.use_fake_model()
    initialized_home.add_example_topic()
    from conftest import RECORDED_PAPER_FIXTURE

    initialized_home.run_cli("collect", "--fixture", str(RECORDED_PAPER_FIXTURE))
    assert initialized_home.rate_and_promote().exit_code == 0
    assert initialized_home.run_cli("work", "--once").exit_code == 0
    [paper_row] = initialized_home.query("SELECT paper_id FROM papers")

    reread_result = initialized_home.run_cli("reread", paper_row["paper_id"], "--reason", "check new prompt")
    assert reread_result.exit_code == 0, reread_result.stderr
    assert "generation g_" in reread_result.stdout
    assert initialized_home.run_cli("work", "--once").exit_code == 0

    review_rows = initialized_home.query("SELECT reading_generation, review_input_key FROM reviews ORDER BY rowid")
    assert review_rows[0]["reading_generation"] == "initial"
    assert review_rows[1]["reading_generation"].startswith("g_")
    assert review_rows[1]["review_input_key"].endswith(f":generation:{review_rows[1]['reading_generation']}")
    [reread_job] = initialized_home.query("SELECT priority, input_json FROM jobs WHERE priority = 0")
    assert json.loads(reread_job["input_json"])["operator_reason"] == "check new prompt"

    # The ordinary collector still sees the original reading and queues nothing.
    recollect_result = initialized_home.run_cli("collect", "--fixture", str(RECORDED_PAPER_FIXTURE))
    assert "0 new readings of promoted papers queued" in recollect_result.stdout
    assert "Promotion: 0 papers queued for review now" in recollect_result.stdout
    assert initialized_home.run_cli("reread", "p_0000000000000000").exit_code == 2


def test_topic_assessments_are_stored_apart_from_the_reading(tmp_path):
    """The topic assessor proposes ratings; the host caps evidence for an abstract-only reading and
    computes the 0-100 reading priority. No anchors exist, so relative_value is omitted."""
    app = load_test_app(tmp_path)
    team_safety_id = topic_id_by_key(app.connection, "team-safety")
    assessor_answer = {
        "topic_assessments": [
            {
                "topic_id": team_safety_id,
                "rationale": "fits",
                "ratings": {
                    "question_fit": {"rating": 4, "explanation": "direct"},
                    "method_fit": {"rating": 3, "explanation": "close"},
                    "evidence_strength": {"rating": 2, "explanation": "partial"},
                },
                "matched_seed_ids": [],
                "compared_review_ids": [],
            }
        ]
    }
    app.model_backend = build_fake_model_client({"topic_assessor": json.dumps(assessor_answer)})
    collect(app, BASE_RECORD)
    drain_queue(app)
    [assessment_row] = app.connection.execute("SELECT * FROM review_topic_assessments").fetchall()
    # round(100 * (40*4 + 25*3 + 20*1) / (4 * 85)) = 75: evidence capped from 2 to 1 (abstract only).
    assert (assessment_row["topic_id"], assessment_row["topic_score"], assessment_row["score_scale"]) == (
        team_safety_id,
        75,
        "priority_0_to_100",
    )
    scoring = json.loads(assessment_row["assessment_json"])["scoring"]
    assert scoring["proposed_ratings"]["evidence_strength"] == 2 and scoring["applied_ratings"] == {
        "question_fit": 4,
        "method_fit": 3,
        "evidence_strength": 1,
    }
    assert scoring["comparison_available"] is False
    assert assessment_row["topic_profile_sha256"] == compute_assessment_profile_sha256(app.load_active_topics()[0])


# --------------------------------------------------------------------------------------------------------------------
# Records used by later parts: citation edges, comparisons, checkpoints
# --------------------------------------------------------------------------------------------------------------------


def test_citation_edges_and_comparisons_are_unique(tmp_path):
    app = load_test_app(tmp_path)
    citing_paper_id, _ = collect(app, BASE_RECORD)
    cited_identifier = normalize_identifier("doi", "10.1000/CITED.1")
    with app.connection:
        assert record_citation_edge(
            app.connection,
            citing_paper_id=citing_paper_id,
            cited_identifier=cited_identifier,
            provenance="openalex:referenced_works",
        )
        assert not record_citation_edge(
            app.connection,
            citing_paper_id=citing_paper_id,
            cited_identifier=cited_identifier,
            provenance="openalex:referenced_works",
        )
    cited_paper_id, _ = collect(
        app,
        replace(
            BASE_RECORD, provider="doi", provider_paper_id="10.1000/cited.1", title="The cited work", abstract="Cited."
        ),
    )
    assert resolve_citation_edges(app.connection) == 1
    assert app.connection.execute("SELECT cited_paper_id FROM citation_edges").fetchone()[0] == cited_paper_id

    drain_queue(app)
    review_id_a, review_id_b = [row[0] for row in app.connection.execute("SELECT review_id FROM reviews")]
    team_safety_id = topic_id_by_key(app.connection, "team-safety")
    assert build_comparison_key(team_safety_id, "ab" * 32, review_id_a, review_id_b) == build_comparison_key(
        team_safety_id, "ab" * 32, review_id_b, review_id_a
    )
    record_this_comparison = functools.partial(
        record_comparison,
        app.connection,
        topic_id=team_safety_id,
        question_sha256="ab" * 32,
        comparison_output={"x": 1},
        role_name="comparison",
        prompt_version="v0",
        model_identity="m",
        backend_build="b",
    )
    first_id, first_is_new = record_this_comparison(review_id_a=review_id_a, review_id_b=review_id_b)
    second_id, second_is_new = record_this_comparison(review_id_a=review_id_b, review_id_b=review_id_a)
    assert first_is_new and not second_is_new and first_id == second_id
    assert count_rows(app.connection, "comparisons") == 1


def test_source_checkpoint_round_trip_and_coverage(tmp_path):
    app = load_test_app(tmp_path)
    checkpoint = SourceCheckpoint(
        search_key="openalex-history:team-safety:q0:2015-2019",
        source_name="openalex",
        topic_id=topic_id_by_key(app.connection, "team-safety"),
        query_parameters={"search": "runtime assurance"},
        candidate_budget=300,
    )
    after_first_page = checkpoint.after_page(next_cursor="cursor-2", newly_admitted_candidates=200)
    assert after_first_page.coverage_status == SearchCoverageStatus.ACTIVE
    after_second_page = after_first_page.after_page(next_cursor="cursor-3", newly_admitted_candidates=120)
    assert after_second_page.coverage_status == SearchCoverageStatus.CAPPED
    assert after_second_page.remaining_candidate_budget == 0
    save_source_checkpoint(app.connection, after_second_page)
    assert load_source_checkpoint(app.connection, checkpoint.search_key) == after_second_page
    assert (
        checkpoint.after_page(next_cursor=None, newly_admitted_candidates=3).coverage_status
        == SearchCoverageStatus.EXHAUSTED
    )
