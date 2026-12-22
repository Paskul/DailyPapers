"""A candidate without an abstract and without a text to read is noted, never read: selection, queue, worker,
awaited full texts, report, explain, status, the dashboard API, feedback and retention."""

from __future__ import annotations

import argparse
import ast
import json
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest
from conftest import build_in_process_app, promotion_without_ratings
from test_dashboard_api import get_json, start_server
from test_ranking_signals_and_fusion import RANKING_MOMENT, TOPIC_TOML, catalogue_candidates

from paperwatch.core.errors import SourceInputError
from paperwatch.core.paper_records import CollectedPaperRecord, RawIdentifier
from paperwatch.core.review_inputs import build_abstract_reading_identity
from paperwatch.interfaces.cli.commands.explain_command import run_explain_command
from paperwatch.interfaces.cli.commands.status_title_only_notes import print_title_only_notes_today
from paperwatch.pipeline.fulltext.awaited_texts import settle_awaited_texts
from paperwatch.pipeline.fulltext.text_prospects import TextProspects, paper_has_text_to_read
from paperwatch.pipeline.reading.review_packet import build_review_packet
from paperwatch.pipeline.reporting.report_title_only_notes import (
    NOTES_SECTION_HEADING,
    ReportNote,
    collect_report_notes,
    render_title_only_notes,
)
from paperwatch.pipeline.screening.promotion_selection import (
    PromotionCandidate,
    compute_slots_available,
)
from paperwatch.pipeline.screening.rated_promotion_selection import (
    TriageSelectionRules,
    select_rated_papers_for_promotion,
)
from paperwatch.pipeline.screening.screening_stage import run_screening_and_promotion
from paperwatch.pipeline.screening.title_only_notes import TitleOnlyNotebook
from paperwatch.storage.candidate_retention import find_expired_candidate_ids
from paperwatch.storage.catalog import record_collected_paper
from paperwatch.storage.database import write_transaction
from paperwatch.storage.dispatch_order import dispatch_order_for_promoted_paper
from paperwatch.storage.fulltext_sources import list_paper_ids_waiting_for_source_text
from paperwatch.storage.jobs import REVIEW_PAPER_JOB_KIND, enqueue_job_if_absent
from paperwatch.storage.paper_feedback import FeedbackVerdict
from paperwatch.storage.promotions import (
    PromotionScoreRecord,
    promote_paper_directly_and_queue_review,
    record_promotion,
)
from paperwatch.storage.reading_queue import ReadingEnqueueOutcome, ReadingJobInput, enqueue_reading_if_needed
from paperwatch.storage.title_only_notes import (
    NoteReason,
    PaperTextFacts,
    load_note,
    load_noted_paper_ids_without_text,
)
from paperwatch.topics.paper_feedback_operations import record_paper_feedback
from paperwatch.topics.research_profile import load_active_seed_library_paper_ids

SMALL_DAY = {
    "daily_promotion_limit = 30": "daily_promotion_limit = 3",
}
ON_TOPIC_TITLE = "Verified Dafny programs check robot plans before they run"
TITLE_ONLY_RECORD = CollectedPaperRecord(
    provider="fixture",
    provider_paper_id="title-only-1",
    title=ON_TOPIC_TITLE,
    authors=("B. Author",),
    abstract=None,
    first_published_date="2021-05-01",
    latest_revision_date=None,
    source_version=None,
    discovery_route="fixture:ranking-test",
    linked_identifiers=(RawIdentifier("doi", "10.1016/j.example.2021.0001"),),
)
SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src" / "paperwatch"


def notes_app(tmp_path, notes_per_topic: int = 5):
    replacements = dict(SMALL_DAY)
    if notes_per_topic != 5:
        replacements["title_only_notes_per_topic = 5"] = f"title_only_notes_per_topic = {notes_per_topic}"
    app = build_in_process_app(tmp_path / "home", topics_toml=TOPIC_TOML, config_replacements=replacements)
    readable_ids = catalogue_candidates(app)
    title_only_id = record_collected_paper(app.connection, TITLE_ONLY_RECORD).paper_id
    app.connection.commit()
    return app, readable_ids, title_only_id


def screen(app, moment=RANKING_MOMENT, **options):
    """One screening that promotes by the ranking alone: no model has rated these papers."""
    topics = app.load_active_topics()
    with promotion_without_ratings():
        return run_screening_and_promotion(
            app.connection,
            topics,
            app.config.screening,
            embedding_model_dir=app.config.embedding_model_dir,
            max_attempts_per_job=app.config.worker.max_attempts_per_job,
            active_seed_paper_ids=load_active_seed_library_paper_ids(app.connection, topics),
            report_timezone=app.config.report_timezone,
            triage_settings=app.config.triage,
            moment=moment,
            **options,
        )


def promoted_ids(connection) -> set[str]:
    return {row[0] for row in connection.execute("SELECT paper_id FROM paper_promotions")}


def fused_rank(connection, paper_id: str) -> int | None:
    rows = connection.execute(
        "SELECT paper_id FROM candidate_topic_scores WHERE fused_score IS NOT NULL ORDER BY fused_score DESC, paper_id"
    ).fetchall()
    order = [row[0] for row in rows]
    return order.index(paper_id) + 1 if paper_id in order else None


# --------------------------------------------------------------------------------------------------------------------
# Promotion
# --------------------------------------------------------------------------------------------------------------------


def test_a_title_only_candidate_reached_by_the_selection_is_noted_and_every_slot_goes_to_a_readable_paper(tmp_path):
    app, _readable_ids, title_only_id = notes_app(tmp_path)
    stage_result = screen(app)
    connection = app.connection
    rank = fused_rank(connection, title_only_id)
    assert rank is not None and rank <= 3
    promoted = promoted_ids(connection)
    assert len(promoted) == 3 and title_only_id not in promoted  # the note took no slot
    note = load_note(connection, title_only_id)
    assert note is not None and note.note_reason == NoteReason.NO_TEXT_TO_READ
    assert note.rank_in_topic == fused_rank(connection, title_only_id) and note.doi == "10.1016/j.example.2021.0001"
    assert json.loads(note.explanation_json)["title_only"] is True
    assert connection.execute("SELECT COUNT(*) FROM jobs WHERE paper_id = ?", (title_only_id,)).fetchone()[0] == 0
    assert any(
        "1 candidate without an abstract or a text to read noted, not read" in line
        for line in stage_result.report_lines
    )
    app.close()


def test_a_noted_paper_leaves_the_pool_and_returns_as_an_ordinary_candidate_when_an_abstract_arrives(tmp_path):
    app, _readable_ids, title_only_id = notes_app(tmp_path)
    screen(app)
    connection = app.connection
    assert title_only_id in load_noted_paper_ids_without_text(connection)
    screen(app, RANKING_MOMENT + timedelta(days=1))
    assert fused_rank(connection, title_only_id) is None  # noted once, not every day
    assert load_note(connection, title_only_id).noted_at.startswith("2026-12-10")  # type: ignore[union-attr]

    record_collected_paper(connection, replace(TITLE_ONLY_RECORD, abstract="We verify robot plans with Dafny."))
    connection.commit()
    assert title_only_id not in load_noted_paper_ids_without_text(connection)
    screen(app, RANKING_MOMENT + timedelta(days=2))
    assert title_only_id in promoted_ids(connection)  # back in the pool, now readable, and the best paper
    assert connection.execute("SELECT COUNT(*) FROM jobs WHERE paper_id = ?", (title_only_id,)).fetchone()[0] == 1
    app.close()


def test_notes_off_skips_such_candidates_and_leaves_them_in_the_pool(tmp_path):
    app, _readable_ids, title_only_id = notes_app(tmp_path, notes_per_topic=0)
    stage_result = screen(app)
    connection = app.connection
    assert load_note(connection, title_only_id) is None
    assert len(promoted_ids(connection)) == 3 and title_only_id not in promoted_ids(connection)
    assert any("skipped, no note left today" in line for line in stage_result.report_lines)
    screen(app, RANKING_MOMENT + timedelta(days=1))
    assert fused_rank(connection, title_only_id) is not None  # still in the pool
    app.close()


def test_a_title_only_candidate_with_a_text_to_read_takes_a_slot_and_waits_for_its_text_without_a_job(tmp_path):
    app, _readable_ids, title_only_id = notes_app(tmp_path)
    screen(app, readable_text_finder=lambda _connection, paper_ids: frozenset(paper_ids))
    connection = app.connection
    assert title_only_id in promoted_ids(connection) and load_note(connection, title_only_id) is None
    assert connection.execute("SELECT COUNT(*) FROM jobs WHERE paper_id = ?", (title_only_id,)).fetchone()[0] == 0
    assert title_only_id in list_paper_ids_waiting_for_source_text(connection, 100)
    app.close()


def slots(count: int):
    return compute_slots_available(
        active_topic_ids=("t",),
        daily_promotion_limit=count,
        promotions_today=0,
        topic_share_promotions_today_by_topic_id={},
    )


CANDIDATES = [PromotionCandidate(f"p{index}", {"t": 1.0 - index / 100}) for index in range(10)]
IN_FALLBACK = TriageSelectionRules(minimum_rating=2, fallback_topic_ids=frozenset({"t"}))


def test_the_selection_notes_unreadable_candidates_where_it_reaches_them_within_the_cap_and_fills_every_slot():
    notebook = TitleOnlyNotebook(frozenset({"p0", "p2", "p3"}), {"t": 2})
    decisions = select_rated_papers_for_promotion(
        CANDIDATES, slots(3), 0.0, ratings={}, rules=IN_FALLBACK, notebook=notebook
    )
    assert [decision.paper_id for decision in decisions] == ["p1", "p4", "p5"]
    assert [note.paper_id for note in notebook.notes] == ["p0", "p2"]
    assert notebook.skipped_paper_ids == {"p3"}  # reached with no note left: stays in the pool


def test_the_rated_selection_notes_unreadable_candidates_in_rating_order_and_fills_every_slot():
    notebook = TitleOnlyNotebook(frozenset({"p5"}), {"t": 5})
    ratings = {f"p{index}": {"t": 4 if index >= 5 else 3} for index in range(10)}
    decisions = select_rated_papers_for_promotion(
        CANDIDATES, slots(3), 0.0, 0.0, ratings=ratings, rules=TriageSelectionRules(minimum_rating=2), notebook=notebook
    )
    assert [decision.paper_id for decision in decisions] == ["p6", "p7", "p8"]
    assert [note.paper_id for note in notebook.notes] == ["p5"]


def test_without_a_notebook_the_selection_is_unchanged():
    without, with_an_empty_one = (
        select_rated_papers_for_promotion(CANDIDATES, slots(3), 0.0, ratings={}, rules=IN_FALLBACK, notebook=notebook)
        for notebook in (None, TitleOnlyNotebook(frozenset(), {"t": 5}))
    )
    assert without == with_an_empty_one


# --------------------------------------------------------------------------------------------------------------------
# No reading of a bare title
# --------------------------------------------------------------------------------------------------------------------


def test_no_code_path_queues_a_reading_whose_only_passage_is_the_title(tmp_path):
    """Review jobs are created in one place, `enqueue_reading_if_needed`, and it refuses an input without an
    abstract or a full text, whichever path asks (promotion, direct or reference promotion, a superseded job)."""
    review_job_creators = []
    for path in SOURCE_ROOT.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for function in (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)):
            for call in (node for node in ast.walk(function) if isinstance(node, ast.Call)):
                if getattr(call.func, "id", getattr(call.func, "attr", None)) != "enqueue_job_if_absent":
                    continue
                kind = next(keyword.value for keyword in call.keywords if keyword.arg == "kind")
                if getattr(kind, "id", None) == "REVIEW_PAPER_JOB_KIND":
                    review_job_creators.append((path.relative_to(SOURCE_ROOT).as_posix(), function.name))
    assert review_job_creators == [("storage/reading_queue.py", "enqueue_reading_if_needed")]

    app, _readable_ids, title_only_id = notes_app(tmp_path)
    connection = app.connection
    with write_transaction(connection):
        outcome, _identity = enqueue_reading_if_needed(
            connection,
            title_only_id,
            dispatch_order=dispatch_order_for_promoted_paper(None, 0.5, RANKING_MOMENT),
            max_attempts=3,
        )
    assert outcome == ReadingEnqueueOutcome.NO_TEXT_TO_READ
    assert not promote_paper_directly_and_queue_review(connection, title_only_id, max_attempts=3)
    assert connection.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 0
    app.close()


def queue_old_title_only_job(connection, paper_id: str) -> None:
    """A reading of a bare title as an earlier version queued it, before the queue refused such inputs."""
    edition = connection.execute(
        "SELECT edition_id, title, abstract FROM paper_editions WHERE paper_id = ?", (paper_id,)
    ).fetchone()
    identity = build_abstract_reading_identity(edition["edition_id"], edition["title"], edition["abstract"])
    with write_transaction(connection):
        record_promotion(
            connection,
            paper_id,
            "topic_share",
            None,
            None,
            PromotionScoreRecord(0.9),
            dispatch_order_for_promoted_paper(None, 0.9, RANKING_MOMENT),
            RANKING_MOMENT,
        )
        enqueue_job_if_absent(
            connection,
            job_key=f"review:{paper_id}:{identity.review_input_key}",
            kind=REVIEW_PAPER_JOB_KIND,
            paper_id=paper_id,
            input_version=identity.review_input_key,
            input_payload=ReadingJobInput(
                identity.edition_id, identity.reading_generation, identity.text_kind
            ).to_payload(),
            dispatch_order=dispatch_order_for_promoted_paper(None, 0.9, RANKING_MOMENT),
            max_attempts=3,
        )


def test_a_title_only_reading_queued_before_is_noted_at_the_worker_without_a_model_call(tmp_path):
    from paperwatch.app.worker.work_cycle import WorkCycleOutcome, run_single_work_cycle

    app, _readable_ids, title_only_id = notes_app(tmp_path)
    queue_old_title_only_job(app.connection, title_only_id)
    outcome = run_single_work_cycle(app, probe_paused_model_now=False).outcome
    assert outcome == WorkCycleOutcome.JOB_COMPLETED
    assert not app.model_backend.requests_for_role("reviewer")
    note = load_note(app.connection, title_only_id)
    assert note is not None and note.note_reason == NoteReason.TEXT_DID_NOT_ARRIVE
    assert app.connection.execute("SELECT status FROM papers WHERE paper_id = ?", (title_only_id,)).fetchone()[0] == (
        "screened_out"
    )
    assert app.connection.execute("SELECT COUNT(*) FROM reviews").fetchone()[0] == 0
    app.close()


def test_the_review_packet_refuses_an_abstract_input_without_an_abstract(tmp_path):
    from paperwatch.app.context import extracted_text_settings

    app, _readable_ids, title_only_id = notes_app(tmp_path)
    edition = app.connection.execute(
        "SELECT edition_id, title FROM paper_editions WHERE paper_id = ?", (title_only_id,)
    ).fetchone()
    identity = build_abstract_reading_identity(edition["edition_id"], edition["title"], None)
    with pytest.raises(SourceInputError, match="a reading of the title alone is not made"):
        build_review_packet(app.connection, extracted_text_settings(app.config), title_only_id, identity)
    app.close()


# --------------------------------------------------------------------------------------------------------------------
# A full text that was expected and did not arrive
# --------------------------------------------------------------------------------------------------------------------


def promote_without_job(connection, paper_id: str, moment) -> None:
    with write_transaction(connection):
        record_promotion(
            connection,
            paper_id,
            "topic_share",
            None,
            None,
            PromotionScoreRecord(0.9),
            dispatch_order_for_promoted_paper(None, 0.9, moment),
            moment,
            explanation_json=json.dumps({"rank_in_topic": 2, "pool_size": 7, "title_only": True}),
        )


@pytest.mark.parametrize(
    ("waiting_for_a_provider", "downloads_possible", "extractor_can_run", "hours_since_promotion", "noted"),
    [
        (True, True, True, 1, False),  # a provider owes the text: wait
        (False, False, True, 1, False),  # this run could not download: wait for the next one
        (False, True, True, 1, True),  # nothing on its way: noted
        (True, True, True, 200, True),  # waited longer than the maximum hold: noted
        (True, True, False, 1, False),  # without the extractor, arXiv's HTML version can still come
        (False, False, False, 1, True),  # nothing a later run could bring can be read: arXiv does not know the paper
    ],
)
def test_a_promoted_title_only_paper_is_noted_when_its_full_text_does_not_arrive(
    tmp_path, waiting_for_a_provider, downloads_possible, extractor_can_run, hours_since_promotion, noted
):
    app, _readable_ids, title_only_id = notes_app(tmp_path)
    connection = app.connection
    promote_without_job(connection, title_only_id, RANKING_MOMENT)
    with write_transaction(connection):
        noted_count = settle_awaited_texts(
            connection,
            papers_waiting_for_text=frozenset({title_only_id}) if waiting_for_a_provider else frozenset(),
            downloads_possible_in_this_run=downloads_possible,
            extractor_can_run=extractor_can_run,
            maximum_hold=timedelta(hours=72),
            moment=RANKING_MOMENT + timedelta(hours=hours_since_promotion),
        )
    note = load_note(connection, title_only_id)
    assert noted_count == int(noted) and (note is not None) == noted
    if noted:
        assert note.note_reason == NoteReason.TEXT_DID_NOT_ARRIVE and note.rank_in_topic == 2  # type: ignore[union-attr]
        assert title_only_id not in list_paper_ids_waiting_for_source_text(connection, 100)
    app.close()


def facts(**overrides) -> PaperTextFacts:
    values = {
        "paper_id": "p",
        "edition_keys": ("openalex:W1",),
        "aliases": (("doi", "10.1016/x"),),
        "has_usable_extracted_text": False,
        "has_acquired_text_to_extract": False,
        "unsuccessful_attempts": 0,
    }
    return PaperTextFacts(**{**values, **overrides})


def test_a_paper_has_a_text_to_read_only_when_it_is_extracted_or_can_be_extracted_from_a_known_open_source():
    ready = TextProspects(extractor_can_run=True, network_downloads_allowed=True, local_folder=None)
    assert not paper_has_text_to_read(facts(), ready)  # a closed DOI only: nothing to read
    assert paper_has_text_to_read(facts(has_usable_extracted_text=True), replace(ready, extractor_can_run=False))
    assert paper_has_text_to_read(facts(has_acquired_text_to_extract=True), ready)
    assert not paper_has_text_to_read(facts(has_acquired_text_to_extract=True), replace(ready, extractor_can_run=False))
    arxiv = facts(aliases=(("arxiv", "2101.00001"),))
    assert paper_has_text_to_read(arxiv, ready)
    assert paper_has_text_to_read(arxiv, replace(ready, extractor_can_run=False))  # arXiv's HTML version needs none
    assert not paper_has_text_to_read(arxiv, replace(ready, network_downloads_allowed=False))
    assert not paper_has_text_to_read(replace(arxiv, unsuccessful_attempts=3), ready)


# --------------------------------------------------------------------------------------------------------------------
# Showing the notes
# --------------------------------------------------------------------------------------------------------------------

HOSTILE = "Evil <script>alert(1)</script> [click](https://bad.example) **bold**"


def test_the_report_lists_the_notes_per_topic_with_escaped_titles_and_trusted_links_only():
    note = ReportNote(
        paper_id="p_0123456789abcdef",
        topic_key="verification",
        title=HOSTILE,
        year="2021",
        work_type="article",
        doi="10.1016/j.example.2021.0001",
        arxiv_id=None,
        rank_in_topic=4,
        pool_size=900,
        closest_example_title=HOSTILE,
        matched_phrases=("verified Dafny programs",),
        triage_rating=2,
    )
    lines = render_title_only_notes((note,))
    text = "\n".join(lines)
    assert NOTES_SECTION_HEADING in lines and "### verification" in lines
    assert "<script>" not in text and "https://bad.example" not in text and "](https://bad" not in text
    assert "(<https://doi.org/10.1016/j.example.2021.0001>)" in text
    assert "rank 4 of 900" in text and "rated 2/4 from its title" in text and "`p_0123456789abcdef`" in text
    assert ReportNote.from_record(json.loads(json.dumps(note.to_record()))) == note
    assert render_title_only_notes(()) == []


def test_the_report_collects_the_notes_of_its_window_status_counts_them_and_explain_says_why(tmp_path, capsys):
    app, _readable_ids, title_only_id = notes_app(tmp_path)
    screen(app)
    connection = app.connection
    topic_ids = frozenset(row[0] for row in connection.execute("SELECT topic_id FROM topics"))
    [report_note] = collect_report_notes(connection, ("2026-12-10T00:00:00Z", "2026-12-11T00:00:00Z"), topic_ids)
    assert report_note.paper_id == title_only_id and report_note.title == ON_TOPIC_TITLE
    assert report_note.year == "2021" and report_note.doi == "10.1016/j.example.2021.0001"
    assert collect_report_notes(connection, ("2026-12-11T00:00:00Z", "2026-12-12T00:00:00Z"), topic_ids) == ()

    connection.execute("UPDATE title_only_notes SET noted_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')")
    connection.commit()
    capsys.readouterr()
    print_title_only_notes_today(connection, app.config.report_timezone)
    assert "Noted, not read today: 1 paper" in capsys.readouterr().out

    assert run_explain_command(app, argparse.Namespace(paper_reference=title_only_id, topic_key=None)) == 0
    explained = capsys.readouterr().out
    assert "scored on its title only (no abstract)" in explained
    assert "too few title-only candidates (1, fewer than 30)" in explained  # a tiny pool: compared with all of it
    assert "Noted, not read, at 20" in explained and "no abstract and no open full text" in explained
    app.close()


def test_the_dashboard_api_gives_a_noted_paper_a_state_to_show_and_filter_on(tmp_path):
    app, _readable_ids, title_only_id = notes_app(tmp_path)
    screen(app)
    server = start_server(app)
    try:
        status, listed = get_json(server, "papers?status=noted")
        assert status == 200 and [item["paper_id"] for item in listed["items"]] == [title_only_id]
        assert listed["items"][0]["noted"] is True
        status, everything = get_json(server, "papers")
        assert {item["paper_id"]: item["noted"] for item in everything["items"]}[title_only_id] is True
        assert sum(item["noted"] for item in everything["items"]) == 1
        status, detail = get_json(server, f"papers/{title_only_id}")
        assert detail["note"]["note_reason"] == "no_text_to_read" and detail["note"]["topic_key"] == "verification"
        assert "explanation_json" not in detail["note"]
        [score] = detail["scores"]
        assert score["title_only"] is True and "scored on its title only" in score["title_only_comparison"]
    finally:
        server.shutdown()
        server.server_close()
    app.close()


def test_feedback_works_on_a_noted_paper_and_a_note_protects_it_from_retention(tmp_path):
    app, _readable_ids, title_only_id = notes_app(tmp_path)
    screen(app)
    connection = app.connection
    with write_transaction(connection):
        record_paper_feedback(
            connection,
            title_only_id,
            FeedbackVerdict.RELEVANT,
            topic_key="verification",
            note="worth finding the PDF",
            given_by="cli",
        )
    assert connection.execute("SELECT COUNT(*) FROM paper_feedback WHERE paper_id = ?", (title_only_id,)).fetchone()[0]
    connection.execute("DELETE FROM paper_feedback")
    connection.execute("UPDATE papers SET discovered_at = '2000-01-01T00:00:00Z'")
    connection.commit()
    assert title_only_id not in find_expired_candidate_ids(connection, discovered_before="2026-01-01T00:00:00Z")
    app.close()


def test_a_promoted_title_only_paper_is_read_from_its_full_text_when_the_text_arrives_and_leaves_the_notes(tmp_path):
    from test_evidence_reading import drain, install_extracted_text, synthetic_full_text

    from paperwatch.storage.promotions import queue_new_reading_for_promoted_paper_in_transaction

    app, _readable_ids, title_only_id = notes_app(tmp_path)
    connection = app.connection
    promote_without_job(connection, title_only_id, RANKING_MOMENT)
    install_extracted_text(app, title_only_id, synthetic_full_text())
    with write_transaction(connection):  # what the source-text stage does after a successful extraction
        assert queue_new_reading_for_promoted_paper_in_transaction(
            connection, title_only_id, active_seed_paper_ids=frozenset(), max_attempts=3
        )
    [job] = connection.execute("SELECT input_version FROM jobs WHERE paper_id = ?", (title_only_id,)).fetchall()
    assert job["input_version"].startswith("extracted_text")
    drain(app)
    assert connection.execute("SELECT coverage FROM reviews WHERE paper_id = ?", (title_only_id,)).fetchone()[0] == (
        "full_text"
    )
    # A paper noted earlier and read later is no longer listed as "not read".
    topic_id = connection.execute("SELECT topic_id FROM topics").fetchone()[0]
    with write_transaction(connection):
        connection.execute(
            """INSERT INTO title_only_notes (paper_id, topic_id, note_reason, explanation_json, noted_at)
               VALUES (?, ?, 'no_text_to_read', '{}', '2026-12-10T12:00:00Z')""",
            (title_only_id, topic_id),
        )
    topic_ids = frozenset({topic_id})
    assert collect_report_notes(connection, ("2026-12-10T00:00:00Z", "2026-12-11T00:00:00Z"), topic_ids) == ()
    app.close()
