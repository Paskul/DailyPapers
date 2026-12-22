"""Candidate retention: old candidates that never mattered are deleted with everything that hangs on them; anything
promoted, read, seeded, or scored within the promotion range is kept."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime, timedelta

import pytest
from conftest import build_in_process_app, topic_id_by_key

from paperwatch.core.clock import format_utc_timestamp
from paperwatch.core.paper_records import CollectedPaperRecord
from paperwatch.core.scholarly_identifiers import normalize_identifier
from paperwatch.core.text_normalization import build_screening_document_text
from paperwatch.interfaces.cli.commands.collect_command import run_collect_command
from paperwatch.storage.candidate_retention import (
    RETENTION_BATCH_SIZE,
    delete_expired_candidates,
    find_expired_candidate_ids,
)
from paperwatch.storage.catalog import record_collected_paper
from paperwatch.storage.database import write_transaction
from paperwatch.storage.embedding_cache import hash_model_input_text
from paperwatch.storage.research_graph import record_citation_edge

TOPICS = """
[[topics]]
id = "team-safety"
question = "PRIVATE-QUESTION: which monitors keep robot teams safe?"
public_queries = ["runtime assurance"]
arxiv_categories = ["cs.RO"]
"""
NOW = datetime(2026, 12, 18, 12, 0, tzinfo=UTC)
LONG_AGO = format_utc_timestamp(NOW - timedelta(days=120))
RECENTLY = format_utc_timestamp(NOW - timedelta(days=10))


@pytest.fixture
def app(tmp_path):
    test_app = build_in_process_app(tmp_path / "home", topics_toml=TOPICS)
    yield test_app
    test_app.close()


def add_candidate(app, arxiv_id: str, *, discovered_at: str = LONG_AGO, route: str = "arxiv-feed:cs.RO") -> str:
    paper_id = record_collected_paper(
        app.connection,
        CollectedPaperRecord(
            provider="arxiv",
            provider_paper_id=f"{arxiv_id}v1",
            title=f"Synthetic candidate {arxiv_id}",
            authors=("A. Synthetic",),
            abstract=f"SYNTHETIC abstract {arxiv_id}.",
            first_published_date="2026-08-01",
            latest_revision_date=None,
            source_version="v1",
            discovery_route=route,
        ),
    ).paper_id
    with write_transaction(app.connection):
        app.connection.execute("UPDATE papers SET discovered_at = ? WHERE paper_id = ?", (discovered_at, paper_id))
    return paper_id


def add_score(app, paper_id: str, score: float) -> None:
    topic_id = topic_id_by_key(app.connection, "team-safety")
    edition_id = app.connection.execute(
        "SELECT edition_id FROM paper_editions WHERE paper_id = ?", (paper_id,)
    ).fetchone()[0]
    with write_transaction(app.connection):
        app.connection.execute(
            """INSERT INTO candidate_topic_scores (paper_id, topic_id, edition_id, unnormalized_score,
                   screening_input_sha256, topic_relevance_sha256, scored_at) VALUES (?, ?, ?, ?, 'x', 'y', ?)""",
            (paper_id, topic_id, edition_id, score, LONG_AGO),
        )


def promote(app, paper_id: str, score: float) -> None:
    topic_id = topic_id_by_key(app.connection, "team-safety")
    with write_transaction(app.connection):
        app.connection.execute(
            """INSERT INTO paper_promotions (paper_id, promotion_reason, topic_id, best_topic_id, unnormalized_score,
                   priority_class, promoted_at) VALUES (?, 'topic_share', ?, ?, ?, 2, ?)""",
            (paper_id, topic_id, topic_id, score, LONG_AGO),
        )


def paper_exists(app, paper_id: str) -> bool:
    return app.connection.execute("SELECT 1 FROM papers WHERE paper_id = ?", (paper_id,)).fetchone() is not None


def test_an_old_low_scoring_candidate_is_deleted_with_its_scores_edges_and_embedding(app):
    promoted = add_candidate(app, "2608.00001")
    add_score(app, promoted, 0.60)
    promote(app, promoted, 0.60)
    expired = add_candidate(app, "2608.00002")
    add_score(app, expired, 0.20)
    citing_candidate = add_candidate(app, "2608.00003")
    add_score(app, citing_candidate, 0.10)
    with write_transaction(app.connection):
        # the expired candidate cites the promoted paper, and the promoted paper cites the expired candidate
        record_citation_edge(
            app.connection,
            citing_paper_id=expired,
            cited_identifier=normalize_identifier("arxiv", "2608.00001"),
            provenance="openalex:cites",
        )
        record_citation_edge(
            app.connection,
            citing_paper_id=promoted,
            cited_identifier=normalize_identifier("arxiv", "2608.00002"),
            provenance="openalex:referenced_works",
        )
        expired_text_hash = hash_model_input_text(
            build_screening_document_text("Synthetic candidate 2608.00002", "SYNTHETIC abstract 2608.00002.")
        )
        app.connection.execute(
            """INSERT INTO text_embeddings (embedding_model_identity, text_sha256, dimensions, vector_float32,
                   created_at) VALUES ('model', ?, 1, x'00000000', ?)""",
            (expired_text_hash, LONG_AGO),
        )

    outcome = delete_expired_candidates(app.connection, retention_days=90, moment=NOW)

    assert (outcome.papers_deleted, outcome.scores_deleted, outcome.embeddings_deleted) == (2, 2, 1)
    assert paper_exists(app, promoted) and not paper_exists(app, expired) and not paper_exists(app, citing_candidate)
    remaining_edges = app.connection.execute("SELECT citing_paper_id, cited_paper_id FROM citation_edges").fetchall()
    assert [tuple(edge) for edge in remaining_edges] == [(promoted, None)]  # kept, unresolved again
    assert (
        app.connection.execute("SELECT COUNT(*) FROM paper_aliases WHERE paper_id = ?", (expired,)).fetchone()[0] == 0
    )
    assert "2 candidates older than 90 days deleted" in outcome.describe(90)


def test_protected_recent_and_in_range_candidates_are_kept(app):
    promoted = add_candidate(app, "2608.00010")
    add_score(app, promoted, 0.50)
    promote(app, promoted, 0.50)
    in_range = add_candidate(app, "2608.00011")
    add_score(app, in_range, 0.55)  # at or above the topic's lowest promoted score
    recent = add_candidate(app, "2608.00012", discovered_at=RECENTLY)
    add_score(app, recent, 0.01)
    seed = add_candidate(app, "2608.00013", route="zotero-seed:ABCDEFGH")
    add_score(app, seed, 0.01)
    unscored = add_candidate(app, "2608.00014")
    example = add_candidate(app, "2608.00015")
    add_score(app, example, 0.01)
    queued = add_candidate(app, "2608.00016")
    add_score(app, queued, 0.01)
    topic_id = topic_id_by_key(app.connection, "team-safety")
    with write_transaction(app.connection):
        app.connection.execute(
            "INSERT INTO topic_seed_papers (topic_id, identifier, added_at, added_by) VALUES (?, 'arxiv:2608.00015', ?, 'cli')",
            (topic_id, LONG_AGO),
        )
        app.connection.execute("UPDATE papers SET status = 'queued' WHERE paper_id = ?", (queued,))

    assert (
        find_expired_candidate_ids(app.connection, discovered_before=format_utc_timestamp(NOW - timedelta(days=90)))
        == []
    )
    assert delete_expired_candidates(app.connection, retention_days=90, moment=NOW).papers_deleted == 0
    for kept in (promoted, in_range, recent, seed, unscored, example, queued):
        assert paper_exists(app, kept)


def test_a_candidate_the_user_gave_a_verdict_on_is_never_deleted(app):
    from paperwatch.storage.paper_feedback import FeedbackVerdict, insert_feedback

    judged = add_candidate(app, "2608.00030")
    add_score(app, judged, 0.01)
    judged_for_all = add_candidate(app, "2608.00031")
    add_score(app, judged_for_all, 0.01)
    unjudged = add_candidate(app, "2608.00032")
    add_score(app, unjudged, 0.01)
    promoted = add_candidate(app, "2608.00033")  # gives the topic a promotion floor above the others
    add_score(app, promoted, 0.50)
    promote(app, promoted, 0.50)
    topic_id = topic_id_by_key(app.connection, "team-safety")
    with write_transaction(app.connection):
        for paper_id, verdict_topic in ((judged, topic_id), (judged_for_all, None)):
            insert_feedback(
                app.connection,
                paper_id=paper_id,
                topic_id=verdict_topic,
                verdict=FeedbackVerdict.NOT_RELEVANT,
                note=None,
                given_by="cli",
                given_at=LONG_AGO,
            )
    assert delete_expired_candidates(app.connection, retention_days=90, moment=NOW).papers_deleted == 1
    assert paper_exists(app, judged) and paper_exists(app, judged_for_all) and not paper_exists(app, unjudged)


def test_a_topic_that_never_promoted_anything_protects_its_candidates_and_zero_days_keeps_everything(app):
    candidate = add_candidate(app, "2608.00020")
    add_score(app, candidate, 0.01)
    assert delete_expired_candidates(app.connection, retention_days=90, moment=NOW).papers_deleted == 0
    promoted = add_candidate(app, "2608.00021")
    add_score(app, promoted, 0.40)
    promote(app, promoted, 0.40)
    assert delete_expired_candidates(app.connection, retention_days=0, moment=NOW).papers_deleted == 0
    assert "off" in delete_expired_candidates(app.connection, retention_days=0, moment=NOW).describe(0)
    assert delete_expired_candidates(app.connection, retention_days=90, moment=NOW).papers_deleted == 1


def test_retention_deletes_in_batches_and_a_paper_found_again_is_a_new_candidate(app):
    promoted = add_candidate(app, "2608.09999")
    add_score(app, promoted, 0.9)
    promote(app, promoted, 0.9)
    for index in range(RETENTION_BATCH_SIZE + 3):
        add_score(app, add_candidate(app, f"2609.{index:05d}"), 0.1)
    assert delete_expired_candidates(app.connection, retention_days=90, moment=NOW).papers_deleted == (
        RETENTION_BATCH_SIZE + 3
    )
    found_again = add_candidate(app, "2609.00000", discovered_at=RECENTLY)
    assert paper_exists(app, found_again)


def test_collect_runs_retention_and_reports_it(app, capsys):
    namespace = argparse.Namespace(fixture_paths=None, skip_searches=True)
    assert run_collect_command(app, namespace, build_gateway=lambda: pytest.fail("no provider is needed")) == 0
    assert "Retention: 0 candidates older than 90 days deleted" in capsys.readouterr().out


def schema_references_to_papers(connection) -> set[tuple[str, str, str]]:
    """(table, column, referenced table) for every column of the schema that refers to `papers` or `paper_editions`."""
    tables = [row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
    return {
        (table_name, key["from"], key["table"])
        for table_name in tables
        for key in connection.execute(f"PRAGMA foreign_key_list({table_name})")
        if key["table"] in ("papers", "paper_editions")
    }


def insert_filler_row(connection, table_name: str, values: dict[str, object]) -> None:
    """One row of `table_name` with `values`, every other required column filled with a distinct placeholder. Check
    constraints are off while the row is written: the row only has to point where the test needs it to."""
    columns = list(connection.execute(f"PRAGMA table_info({table_name})"))
    row = dict(values)
    for column in columns:
        if column["name"] in row or not column["notnull"] or column["dflt_value"] is not None:
            continue
        placeholder_number = len(row) + 1
        declared_type = (column["type"] or "").upper()
        row[column["name"]] = (
            placeholder_number if "INT" in declared_type or "REAL" in declared_type else f"filler-{placeholder_number}"
        )
    names = ", ".join(row)
    marks = ", ".join("?" * len(row))
    connection.execute("PRAGMA ignore_check_constraints = ON")
    try:
        with write_transaction(connection):
            connection.execute(f"INSERT INTO {table_name} ({names}) VALUES ({marks})", tuple(row.values()))  # noqa: S608  # names read from the schema
    finally:
        connection.execute("PRAGMA ignore_check_constraints = OFF")


def row_values_pointing_at(connection, table_name: str, targets: dict[str, str], topic_id: str) -> dict[str, object]:
    """Values for every foreign key column of `table_name`: papers and editions from `targets`, topics to the topic."""
    values: dict[str, object] = {}
    for key in connection.execute(f"PRAGMA foreign_key_list({table_name})"):
        if key["table"] in targets:
            values[key["from"]] = targets[key["table"]]
        elif key["table"] == "topics":
            values[key["from"]] = topic_id
    return values


def edition_of(app, paper_id: str) -> str:
    return app.connection.execute("SELECT edition_id FROM paper_editions WHERE paper_id = ?", (paper_id,)).fetchone()[0]


def test_every_schema_column_referring_to_a_paper_has_a_retention_rule(app):
    from paperwatch.storage import candidate_retention as retention

    declared = {
        (table_name, column_name, "papers")
        for table_name, column_name in retention.PROTECTING_PAPER_REFERENCES
        + retention.DELETED_PAPER_REFERENCES
        + retention.CLEARED_PAPER_REFERENCES
    } | {
        (table_name, column_name, "paper_editions")
        for table_name, column_name in retention.PROTECTING_EDITION_REFERENCES + retention.DELETED_EDITION_REFERENCES
    }
    assert declared == schema_references_to_papers(app.connection)
    protecting_tables = {table_name for table_name, _column in retention.PROTECTING_PAPER_REFERENCES}
    for table_name, _column in retention.PROTECTING_EDITION_REFERENCES:
        assert table_name in protecting_tables  # its paper column decides


def test_retention_deletes_or_clears_every_row_that_refers_to_a_deleted_candidate(app):
    """One row in every table that refers to papers or editions without protecting them; the candidate goes, every
    row naming only it goes, and rows of a kept paper that point at it keep their row with the pointer cleared."""
    from paperwatch.storage import candidate_retention as retention

    kept = add_candidate(app, "2608.00050")
    add_score(app, kept, 0.90)
    promote(app, kept, 0.90)
    expired = add_candidate(app, "2608.00051")
    add_score(app, expired, 0.10)
    # The filler rows belong to an archived topic, whose scores neither protect nor collide with the live topic's.
    insert_filler_row(app.connection, "topics", {"topic_id": "archived-filler-topic", "status": "archived"})
    topic_id = "archived-filler-topic"
    protecting = set(retention.PROTECTING_PAPER_REFERENCES + retention.PROTECTING_EDITION_REFERENCES)
    kept_targets = {"papers": kept, "paper_editions": edition_of(app, kept)}
    expired_targets = {"papers": expired, "paper_editions": edition_of(app, expired)}
    references = sorted(
        reference for reference in schema_references_to_papers(app.connection) if reference[:2] not in protecting
    )
    assert references  # the schema has such tables; the loop below must not be empty by accident
    for table_name, column_name, referenced_table in references:
        if table_name == "paper_editions":
            continue  # the candidate already has its edition
        if table_name == "candidate_topic_scores" and column_name == "paper_id":
            continue  # it has its score
        values = row_values_pointing_at(app.connection, table_name, kept_targets, topic_id)
        values[column_name] = expired_targets[referenced_table]
        insert_filler_row(app.connection, table_name, values)

    outcome = delete_expired_candidates(app.connection, retention_days=90, moment=NOW)

    assert outcome.papers_deleted == 1 and not paper_exists(app, expired) and paper_exists(app, kept)
    assert app.connection.execute("PRAGMA foreign_key_check").fetchall() == []
    for table_name, column_name, referenced_table in references:
        still_pointing = app.connection.execute(
            f"SELECT COUNT(*) FROM {table_name} WHERE {column_name} = ?",  # noqa: S608  # names from the schema
            (expired_targets[referenced_table],),
        ).fetchone()[0]
        assert still_pointing == 0, (table_name, column_name)
    for table_name, column_name in retention.CLEARED_PAPER_REFERENCES:
        cleared_rows = app.connection.execute(
            f"SELECT COUNT(*) FROM {table_name} WHERE {column_name} IS NULL"  # noqa: S608  # names read from the schema
        ).fetchone()[0]
        assert cleared_rows == 1, table_name  # the kept paper's row survives, unresolved


def test_a_row_in_any_protecting_table_keeps_the_candidate(app):
    from paperwatch.storage import candidate_retention as retention

    promoted = add_candidate(app, "2608.00060")
    add_score(app, promoted, 0.90)
    promote(app, promoted, 0.90)
    candidate = add_candidate(app, "2608.00061")
    add_score(app, candidate, 0.10)
    topic_id = topic_id_by_key(app.connection, "team-safety")
    targets = {"papers": candidate, "paper_editions": edition_of(app, candidate)}
    before = format_utc_timestamp(NOW - timedelta(days=90))
    assert find_expired_candidate_ids(app.connection, discovered_before=before) == [candidate]
    app.connection.execute("PRAGMA foreign_keys = OFF")  # rows of jobs, reviews and the like need no real parents here
    try:
        for table_name, column_name in retention.PROTECTING_PAPER_REFERENCES:
            values = row_values_pointing_at(app.connection, table_name, targets, topic_id)
            values = {name: value for name, value in values.items() if value in targets.values()} | {
                column_name: candidate
            }
            insert_filler_row(app.connection, table_name, values)
            assert find_expired_candidate_ids(app.connection, discovered_before=before) == [], table_name
            with write_transaction(app.connection):
                app.connection.execute(f"DELETE FROM {table_name} WHERE {column_name} = ?", (candidate,))  # noqa: S608  # names read from the schema
    finally:
        app.connection.execute("PRAGMA foreign_keys = ON")


def add_score_for_topic(app, paper_id: str, topic_id: str, score: float) -> None:
    with write_transaction(app.connection):
        app.connection.execute(
            """INSERT INTO candidate_topic_scores (paper_id, topic_id, edition_id, unnormalized_score,
                   screening_input_sha256, topic_relevance_sha256, scored_at) VALUES (?, ?, ?, ?, 'x', 'y', ?)""",
            (paper_id, topic_id, edition_of(app, paper_id), score, LONG_AGO),
        )


def test_replacing_a_topic_many_times_leaves_no_candidate_protected_by_the_archived_versions(app):
    from paperwatch.topics.topic_operations import TopicContent, replace_topic

    candidates = []
    for version in range(4):  # each version scores its candidates and is replaced before it promotes anything
        topic_id = topic_id_by_key(app.connection, "team-safety")
        for number in range(3):
            candidate = add_candidate(app, f"2608.{version}{number:04d}")
            add_score_for_topic(app, candidate, topic_id, 0.95)
            candidates.append(candidate)
        replace_topic(
            app.connection,
            "team-safety",
            TopicContent(question=f"PRIVATE-QUESTION: version {version + 1}"),
            created_by="cli",
            public_queries=(f"phrase {version + 1}",),
        )
    live_topic = topic_id_by_key(app.connection, "team-safety")
    promoted = add_candidate(app, "2608.09000")
    add_score_for_topic(app, promoted, live_topic, 0.50)
    promote_for_topic(app, promoted, live_topic, 0.50)
    for candidate in candidates:
        add_score_for_topic(app, candidate, live_topic, 0.10)  # the live topic scored them all below its range

    assert delete_expired_candidates(app.connection, retention_days=90, moment=NOW).papers_deleted == len(candidates)
    assert paper_exists(app, promoted) and not any(paper_exists(app, candidate) for candidate in candidates)


def test_the_finds_of_a_live_topic_s_historical_search_are_kept_until_the_topic_is_replaced(app):
    from paperwatch.topics.topic_operations import TopicContent, replace_topic

    old_topic = topic_id_by_key(app.connection, "team-safety")
    promoted = add_candidate(app, "2608.00080")
    add_score(app, promoted, 0.60)
    promote(app, promoted, 0.60)
    older_paper = add_candidate(app, "2608.00081", route=f"history:{old_topic}:arxiv:keywords:abc")
    add_score(app, older_paper, 0.10)

    assert delete_expired_candidates(app.connection, retention_days=90, moment=NOW).papers_deleted == 0

    replace_topic(app.connection, "team-safety", TopicContent(question="PRIVATE-QUESTION: v2"), created_by="cli")
    live_topic = topic_id_by_key(app.connection, "team-safety")
    add_score_for_topic(app, older_paper, live_topic, 0.10)
    add_score_for_topic(app, promoted, live_topic, 0.60)
    promote_for_topic(app, add_candidate(app, "2608.00082"), live_topic, 0.50)

    delete_expired_candidates(app.connection, retention_days=90, moment=NOW)

    assert not paper_exists(app, older_paper)


def test_a_candidate_scored_only_by_an_archived_topic_waits_for_a_live_score(app):
    from paperwatch.topics.topic_operations import TopicContent, replace_topic

    old_topic = topic_id_by_key(app.connection, "team-safety")
    candidate = add_candidate(app, "2608.00070")
    add_score_for_topic(app, candidate, old_topic, 0.01)
    replace_topic(app.connection, "team-safety", TopicContent(question="PRIVATE-QUESTION: v2"), created_by="cli")
    live_topic = topic_id_by_key(app.connection, "team-safety")
    promoted = add_candidate(app, "2608.00071")
    add_score_for_topic(app, promoted, live_topic, 0.50)
    promote_for_topic(app, promoted, live_topic, 0.50)

    assert delete_expired_candidates(app.connection, retention_days=90, moment=NOW).papers_deleted == 0
    add_score_for_topic(app, candidate, live_topic, 0.01)
    assert delete_expired_candidates(app.connection, retention_days=90, moment=NOW).papers_deleted == 1


def test_a_paused_topic_keeps_protecting_its_backlog_like_an_active_one(app):
    from paperwatch.topics.topic_operations import pause_topic, resume_topic

    topic_id = topic_id_by_key(app.connection, "team-safety")
    promoted = add_candidate(app, "2608.00080")
    add_score(app, promoted, 0.50)
    promote(app, promoted, 0.50)
    in_range = add_candidate(app, "2608.00081")
    add_score(app, in_range, 0.70)
    below = add_candidate(app, "2608.00082")
    add_score(app, below, 0.10)
    pause_topic(app.connection, "team-safety", created_by="cli")
    assert app.connection.execute("SELECT status FROM topics WHERE topic_id = ?", (topic_id,)).fetchone()[0] == (
        "paused"
    )

    assert delete_expired_candidates(app.connection, retention_days=90, moment=NOW).papers_deleted == 1
    assert paper_exists(app, in_range) and not paper_exists(app, below)
    resume_topic(app.connection, "team-safety", created_by="cli")
    assert paper_exists(app, in_range)


def promote_for_topic(app, paper_id: str, topic_id: str, score: float) -> None:
    with write_transaction(app.connection):
        app.connection.execute(
            """INSERT INTO paper_promotions (paper_id, promotion_reason, topic_id, best_topic_id, unnormalized_score,
                   priority_class, promoted_at) VALUES (?, 'topic_share', ?, ?, ?, 2, ?)""",
            (paper_id, topic_id, topic_id, score, LONG_AGO),
        )


def test_collect_succeeds_again_and_again_with_an_old_possible_copy_listed_as_unpromotable(app, capsys):
    """Promotion lists a possible copy in `paper_promotion_exclusions` on every run; once the copy is old enough to
    delete, retention removes it together with that listing, and the next collect succeeds too."""
    from paperwatch.core.clock import utc_now

    long_ago = format_utc_timestamp(utc_now() - timedelta(days=120))
    topic_id = topic_id_by_key(app.connection, "team-safety")
    promoted = add_titled_candidate(app, "2608.00090", "Runtime monitors for robot teams", long_ago)
    add_score_for_topic(app, promoted, topic_id, 0.99)
    promote_for_topic(app, promoted, topic_id, 0.99)
    possible_copy = add_titled_candidate(app, "2608.00091", "Runtime monitors for robot teams", long_ago)
    namespace = argparse.Namespace(fixture_paths=None, skip_searches=True)

    for _run in range(2):
        assert run_collect_command(app, namespace, build_gateway=lambda: pytest.fail("no provider is needed")) == 0

    output = capsys.readouterr().out
    assert "Retention: 1 candidate older than 90 days deleted" in output
    assert "Retention: 0 candidates older than 90 days deleted" in output  # the second run
    assert not paper_exists(app, possible_copy) and paper_exists(app, promoted)
    assert app.connection.execute("PRAGMA foreign_key_check").fetchall() == []


def add_titled_candidate(app, arxiv_id: str, title: str, discovered_at: str) -> str:
    paper_id = record_collected_paper(
        app.connection,
        CollectedPaperRecord(
            provider="arxiv",
            provider_paper_id=f"{arxiv_id}v1",
            title=title,
            authors=("A. Synthetic",),
            abstract="SYNTHETIC abstract.",
            first_published_date="2026-08-01",
            latest_revision_date=None,
            source_version="v1",
            discovery_route="arxiv-feed:cs.RO",
        ),
    ).paper_id
    with write_transaction(app.connection):
        app.connection.execute("UPDATE papers SET discovered_at = ? WHERE paper_id = ?", (discovered_at, paper_id))
    return paper_id
