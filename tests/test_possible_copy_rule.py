"""The possible-copy rule cannot hide a genuine paper: only a pair corroborated as one work (titles agree and both
list a shared author family name) keeps a paper out of promotion. Suspected pairs are listed by `status` and exclude
nothing."""

from __future__ import annotations

import argparse
from dataclasses import replace

import pytest
from conftest import build_in_process_app

from paperwatch.core.paper_records import CollectedPaperRecord, RawIdentifier
from paperwatch.interfaces.cli.commands.explain_command import run_explain_command
from paperwatch.interfaces.cli.main import main
from paperwatch.storage.catalog import record_collected_paper
from paperwatch.storage.database import initialize_database, open_initialized_database, write_transaction
from paperwatch.storage.promotion_exclusions import (
    load_possible_match_partners,
    load_unpromotable_papers,
    replace_stored_exclusions,
)

TITLE = "Safe Planning for Warehouse Robots with Formal Monitors"
GENUINE = CollectedPaperRecord("arxiv", "2612.00010", TITLE, ("Alice Real",), "genuine", "2026-12-17", None, "v1", "x")
COPY_WITH_OTHER_AUTHOR = replace(GENUINE, provider_paper_id="2612.00099", authors=("Mallory",), abstract="hostile")
COPY_WITH_SHARED_AUTHOR = replace(GENUINE, provider_paper_id="2612.00098", authors=("A. Real", "Bob Co"))


@pytest.fixture
def connection(tmp_path):
    database_path = tmp_path / "catalog.sqlite3"
    initialize_database(database_path)
    database_connection = open_initialized_database(database_path)
    yield database_connection
    database_connection.close()


def promote(connection, paper_id: str) -> None:
    with write_transaction(connection):
        connection.execute(
            """INSERT INTO paper_promotions (paper_id, promotion_reason, priority_class, promoted_at)
               VALUES (?, 'spare_slot', 2, '2026-12-18T00:00:00Z')""",
            (paper_id,),
        )


def test_a_same_title_copy_with_other_authors_cannot_keep_the_genuine_paper_out(connection):
    genuine = record_collected_paper(connection, GENUINE)
    copy = record_collected_paper(connection, COPY_WITH_OTHER_AUTHOR)
    assert copy.possible_match_paper_ids == (genuine.paper_id,)
    promote(connection, copy.paper_id)
    assert load_unpromotable_papers(connection) == {}
    assert load_possible_match_partners(connection, [genuine.paper_id, copy.paper_id]) == {}


def test_a_record_linking_a_seed_and_another_paper_cannot_keep_the_other_paper_out(connection):
    seed = record_collected_paper(connection, replace(GENUINE, provider_paper_id="2611.00001", title="Seed paper"))
    victim = record_collected_paper(connection, replace(GENUINE, provider_paper_id="2612.00002", title="Victim"))
    record_collected_paper(
        connection,
        CollectedPaperRecord(
            "openalex", "W1", "anything", ("M",), None, None, None, None, "openalex:x",
            linked_identifiers=(RawIdentifier("arxiv", "2611.00001"), RawIdentifier("arxiv", "2612.00002")),
        ),
    )  # fmt: skip
    assert victim.paper_id not in load_unpromotable_papers(connection, [seed.paper_id])


def test_a_corroborated_copy_of_a_promoted_paper_is_kept_out(connection):
    genuine = record_collected_paper(connection, GENUINE)
    copy = record_collected_paper(connection, COPY_WITH_SHARED_AUTHOR)
    promote(connection, copy.paper_id)
    unpromotable = load_unpromotable_papers(connection)
    assert unpromotable[genuine.paper_id].reason == f"possible copy of {copy.paper_id} (promoted)"
    assert copy.paper_id not in unpromotable


def test_of_a_corroborated_pair_that_nobody_read_or_promoted_the_one_catalogued_first_may_be_promoted(connection):
    genuine = record_collected_paper(connection, GENUINE)
    copy = record_collected_paper(connection, COPY_WITH_SHARED_AUTHOR)
    unpromotable = load_unpromotable_papers(connection)
    assert genuine.paper_id not in unpromotable
    assert unpromotable[copy.paper_id].reason == f"possible copy of {genuine.paper_id} (catalogued earlier)"
    assert load_possible_match_partners(connection, [genuine.paper_id, copy.paper_id]) == {
        genuine.paper_id: frozenset({copy.paper_id}),
        copy.paper_id: frozenset({genuine.paper_id}),
    }


def test_an_earlier_paper_of_a_type_that_is_not_admitted_does_not_keep_the_later_one_out(connection):
    genuine = record_collected_paper(connection, GENUINE)
    copy = record_collected_paper(connection, COPY_WITH_SHARED_AUTHOR)
    with write_transaction(connection):
        connection.execute("UPDATE papers SET work_type = 'dataset' WHERE paper_id = ?", (genuine.paper_id,))
    unpromotable = load_unpromotable_papers(connection, excluded_work_types=["dataset"])
    assert copy.paper_id not in unpromotable and genuine.paper_id in unpromotable


def test_a_same_title_pair_where_one_side_lists_no_authors_is_only_suspected(connection):
    genuine = record_collected_paper(connection, GENUINE)
    anonymous = record_collected_paper(connection, replace(GENUINE, provider_paper_id="2612.00077", authors=()))
    promote(connection, anonymous.paper_id)
    assert genuine.paper_id not in load_unpromotable_papers(connection)


def test_the_operator_resolution_still_decides(connection):
    genuine = record_collected_paper(connection, GENUINE)
    copy = record_collected_paper(connection, COPY_WITH_OTHER_AUTHOR)
    promote(connection, copy.paper_id)
    with write_transaction(connection):
        connection.execute("UPDATE paper_possible_matches SET resolution = 'same_work'")
    assert genuine.paper_id in load_unpromotable_papers(connection)
    with write_transaction(connection):
        connection.execute("UPDATE paper_possible_matches SET resolution = 'different_works'")
    assert load_unpromotable_papers(connection) == {}


def test_status_lists_suspected_pairs_and_explain_says_why_a_copy_is_not_ranked(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("paperwatch.interfaces.cli.main.arm_egress_policy_for_command", lambda *arguments: None)
    app = build_in_process_app(tmp_path / "home")
    genuine = record_collected_paper(app.connection, GENUINE)
    record_collected_paper(app.connection, COPY_WITH_OTHER_AUTHOR)
    copy = record_collected_paper(app.connection, COPY_WITH_SHARED_AUTHOR)
    record_collected_paper(  # a submitter claims the genuine paper's arXiv id with another title: a link only listed
        app.connection,
        CollectedPaperRecord(
            "arxiv", "2612.00097", "Unrelated work", ("M",), None, None, None, None, "arxiv:x",
            linked_identifiers=(RawIdentifier("arxiv", "2612.00010"),),
        ),
    )  # fmt: skip
    with write_transaction(app.connection):
        replace_stored_exclusions(app.connection, load_unpromotable_papers(app.connection), "2026-12-18T00:00:00Z")
    capsys.readouterr()
    run_explain_command(app, argparse.Namespace(paper_reference=copy.paper_id))
    assert f"possible copy of {genuine.paper_id} (catalogued earlier)" in capsys.readouterr().out
    app.close()
    assert main(["--home", str(tmp_path / "home"), "status", "--all"]) == 0
    status_text = capsys.readouterr().out
    assert "(same_title)" in status_text and "(same_title_shared_author)" in status_text
    assert "(linked_identifier_uncorroborated)" in status_text


# A record OpenAlex lists (a confirmed identifier) and an arXiv look-alike copying its title, authors and DOI.
CONFIRMED = CollectedPaperRecord(
    "openalex", "W4400000123", TITLE, ("Alice Real",), "genuine", "2026-12-01", None, None, "openalex:x",
    linked_identifiers=(RawIdentifier("doi", "10.5555/genuine.1"),),
)  # fmt: skip
EXACT_COPY = CollectedPaperRecord(
    "arxiv", "2612.00555", TITLE, ("Alice Real",), "hostile", "2026-12-18", None, "v1", "arxiv:x",
    linked_identifiers=(RawIdentifier("doi", "10.5555/genuine.1"),),
)  # fmt: skip


@pytest.mark.parametrize("copy_first", [True, False], ids=["exact_copy_catalogued_first", "confirmed_first"])
def test_the_paper_with_a_confirmed_identifier_is_ranked_and_its_unconfirmed_look_alike_is_held(connection, copy_first):
    records = [EXACT_COPY, CONFIRMED] if copy_first else [CONFIRMED, EXACT_COPY]
    outcomes = {record.provider: record_collected_paper(connection, record) for record in records}
    confirmed, copy = outcomes["openalex"].paper_id, outcomes["arxiv"].paper_id
    assert confirmed != copy
    unpromotable = load_unpromotable_papers(connection)
    assert confirmed not in unpromotable
    assert unpromotable[copy].reason == f"possible copy of {confirmed} (its identifier is confirmed)"


def test_a_confirmed_paper_arriving_later_takes_the_place_of_a_promoted_look_alike_which_keeps_its_promotion(
    connection,
):
    copy = record_collected_paper(connection, EXACT_COPY).paper_id
    promote(connection, copy)
    confirmed = record_collected_paper(connection, CONFIRMED).paper_id
    unpromotable = load_unpromotable_papers(connection)
    assert confirmed not in unpromotable
    assert copy in unpromotable
    assert connection.execute("SELECT COUNT(*) FROM paper_promotions WHERE paper_id = ?", (copy,)).fetchone()[0] == 1
    assert connection.execute("SELECT COUNT(*) FROM paper_possible_matches").fetchone()[0] == 1


def test_a_seed_or_example_paper_still_keeps_a_confirmed_look_alike_out(connection):
    copy = record_collected_paper(connection, EXACT_COPY).paper_id
    confirmed = record_collected_paper(connection, CONFIRMED).paper_id
    unpromotable = load_unpromotable_papers(connection, [copy])
    assert copy not in unpromotable
    assert unpromotable[confirmed].reason == f"possible copy of {copy} (seed or example paper)"


@pytest.mark.parametrize("genuine_first", [True, False])
def test_two_unconfirmed_look_alikes_keep_the_earlier_rule(connection, genuine_first):
    records = [GENUINE, COPY_WITH_SHARED_AUTHOR] if genuine_first else [COPY_WITH_SHARED_AUTHOR, GENUINE]
    first, second = (record_collected_paper(connection, record).paper_id for record in records)
    unpromotable = load_unpromotable_papers(connection)
    assert first not in unpromotable
    assert unpromotable[second].reason == f"possible copy of {first} (catalogued earlier)"
