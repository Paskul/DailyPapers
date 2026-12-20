"""With collector.allow_lookup_by_seed_identifier = false, no provider request is built from a paper the user named
(seed, example paper) or rated (feedback), whether or not a public route also found it; with the setting true, such
papers are used as before. Papers paperwatch found publicly and judged itself stay usable."""

from __future__ import annotations

import argparse
import dataclasses

import pytest
from conftest import build_in_process_app
from fake_paper_providers import FakePaperProviders
from test_discovery_provider_operations import TOPICS, make_gateway, openalex_record
from test_references_and_comparisons import add_openalex_paper, citation_graph, drain, paper_id_of_or_none
from test_references_and_comparisons import collect as collect_references
from test_references_and_comparisons import open_app as references_app

from paperwatch.core.errors import SourceAccessDenied
from paperwatch.core.paper_records import RawIdentifier
from paperwatch.core.scholarly_identifiers import normalize_identifier
from paperwatch.interfaces.cli.commands.security_status import (
    SEED_LOOKUPS_ALLOWED_LINE,
    SEED_LOOKUPS_REFUSED_LINE,
    describe_seed_lookup_setting,
)
from paperwatch.providers.provider_requests import CitingWorksWindow
from paperwatch.storage.catalog import find_paper_id_by_identifier, record_collected_paper
from paperwatch.storage.database import write_transaction
from paperwatch.storage.paper_feedback import FeedbackVerdict, insert_feedback

PUBLIC_WORK_ID = "W4400000001"
SEED_ALSO_PUBLIC_WORK_ID = "W4400000778"
RATED_WORK_ID = "W4400000779"
PUBLIC_DOI = "10.5555/public.one"
RATED_DOI = "10.5555/rated.one"

__all__ = ["citation_graph"]  # a fixture used here


def with_doi(record, doi: str):
    return dataclasses.replace(record, linked_identifiers=(RawIdentifier("doi", doi),))


def build_app(tmp_path, *, seed_lookups_allowed: bool):
    replacements = (
        {"allow_lookup_by_seed_identifier = false": "allow_lookup_by_seed_identifier = true"}
        if seed_lookups_allowed
        else {}
    )
    app = build_in_process_app(tmp_path / "home", topics_toml=TOPICS, config_replacements=replacements)
    record_collected_paper(app.connection, with_doi(openalex_record(PUBLIC_WORK_ID, "test:public-route"), PUBLIC_DOI))
    # A seed of the user's library that a public route found as well.
    record_collected_paper(app.connection, openalex_record(SEED_ALSO_PUBLIC_WORK_ID, "zotero-seed:ABCD2345"))
    record_collected_paper(app.connection, openalex_record(SEED_ALSO_PUBLIC_WORK_ID, "test:public-route"))
    # A paper paperwatch found publicly, which the user then rated.
    record_collected_paper(app.connection, with_doi(openalex_record(RATED_WORK_ID, "test:public-route"), RATED_DOI))
    rated_paper_id = find_paper_id_by_identifier(app.connection, normalize_identifier("openalex", RATED_WORK_ID))
    assert rated_paper_id is not None
    with write_transaction(app.connection):
        insert_feedback(
            app.connection,
            paper_id=rated_paper_id,
            topic_id=None,
            verdict=FeedbackVerdict("not_relevant"),
            note=None,
            given_by="cli",
            given_at="2026-01-01T00:00:00Z",
        )
    return app


@pytest.fixture
def providers() -> FakePaperProviders:
    return FakePaperProviders()


@pytest.mark.parametrize("users_own_work_id", [SEED_ALSO_PUBLIC_WORK_ID, RATED_WORK_ID])
def test_with_seed_lookups_off_a_users_own_paper_is_no_lookup_target_anchor_or_example(
    tmp_path, providers, users_own_work_id
):
    app = build_app(tmp_path, seed_lookups_allowed=False)
    gateway = make_gateway(app, providers)
    own_id = f"openalex:{users_own_work_id}"
    with pytest.raises(SourceAccessDenied, match="your own interest"):
        gateway.get_work(own_id)
    with pytest.raises(SourceAccessDenied, match="your own interest"):
        gateway.get_works([f"openalex:{PUBLIC_WORK_ID}", own_id])
    with pytest.raises(SourceAccessDenied, match="your own interest"):
        gateway.citing_works(own_id, CitingWorksWindow())
    with pytest.raises(SourceAccessDenied, match="your own interest"):
        gateway.related_works(own_id)
    assert providers.sent_requests == []
    app.close()


def test_with_seed_lookups_off_a_paper_found_publicly_and_judged_by_the_tool_stays_usable(tmp_path, providers):
    app = build_app(tmp_path, seed_lookups_allowed=False)
    gateway = make_gateway(app, providers)
    assert not gateway.withholds_users_own_identifier(f"openalex:{PUBLIC_WORK_ID}")
    gateway.related_works(f"openalex:{PUBLIC_WORK_ID}")
    assert len(providers.sent_requests) == 1
    app.close()


def test_with_seed_lookups_off_a_rated_paper_is_no_recommendation_example(tmp_path, providers):
    app = build_app(tmp_path, seed_lookups_allowed=False)
    gateway = make_gateway(app, providers)
    with pytest.raises(SourceAccessDenied, match="your own interest"):
        gateway.recommendations([f"doi:{RATED_DOI}"])
    with pytest.raises(SourceAccessDenied, match="your own interest"):
        gateway.recommendations([f"doi:{PUBLIC_DOI}"], [f"doi:{RATED_DOI}"])
    assert providers.sent_requests == []
    app.close()


@pytest.mark.parametrize("users_own_work_id", [SEED_ALSO_PUBLIC_WORK_ID, RATED_WORK_ID])
def test_with_seed_lookups_on_a_users_own_paper_is_used_as_before(tmp_path, providers, users_own_work_id):
    app = build_app(tmp_path, seed_lookups_allowed=True)
    gateway = make_gateway(app, providers)
    assert not gateway.withholds_users_own_identifier(f"openalex:{users_own_work_id}")
    gateway.related_works(f"openalex:{users_own_work_id}")
    assert len(providers.sent_requests) == 1
    app.close()


def test_a_cited_work_that_is_a_users_own_paper_is_left_out_of_the_reference_lookup_not_the_whole_batch(
    tmp_path, citation_graph
):
    """W1 cites W2 and W3; the user rated W3. The lookup of W1's references asks for W2 only, and W2 is catalogued."""
    app = references_app(tmp_path)
    add_openalex_paper(app, citation_graph.openalex_works[0])
    rated_paper_id = add_openalex_paper(app, citation_graph.openalex_works[2])
    with write_transaction(app.connection):
        insert_feedback(
            app.connection,
            paper_id=rated_paper_id,
            topic_id=None,
            verdict=FeedbackVerdict("relevant"),
            note=None,
            given_by="cli",
            given_at="2026-01-01T00:00:00Z",
        )
    drain(app)
    collect_references(app, citation_graph)

    batch_lookups = [
        request.url.params.get("filter", "")
        for request in citation_graph.sent_requests
        if request.url.path == "/works" and request.url.params.get("filter", "").startswith("openalex:")
    ]
    assert batch_lookups
    assert all("W3" not in lookup.removeprefix("openalex:").split("|") for lookup in batch_lookups)
    assert any("W2" in lookup.removeprefix("openalex:").split("|") for lookup in batch_lookups)
    assert paper_id_of_or_none(app, "W2") is not None
    app.close()


def test_status_says_what_the_seed_lookup_setting_currently_allows(tmp_path):
    for allowed, expected_line in ((False, SEED_LOOKUPS_REFUSED_LINE), (True, SEED_LOOKUPS_ALLOWED_LINE)):
        app = build_app(tmp_path / str(allowed), seed_lookups_allowed=allowed)
        assert describe_seed_lookup_setting(app) == [expected_line]
        app.close()


def test_the_status_command_prints_the_seed_lookup_line(tmp_path, capsys):
    from paperwatch.interfaces.cli.commands.status_command import run_status_command

    app = build_app(tmp_path, seed_lookups_allowed=False)
    assert run_status_command(app, argparse.Namespace(show_everything=True)) == 0
    assert SEED_LOOKUPS_REFUSED_LINE in capsys.readouterr().out
    app.close()
