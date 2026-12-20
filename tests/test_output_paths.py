"""Files are written only inside the directory they belong in, and only under names built from internal ids.

The database may be writable by another account (the shared state group of the hardened deployment) or come from a
restored backup, so an id read from it is untrusted for a file name: a value that is not an internal id is refused
where the path is built, the row is skipped and named in the log, and the rest of the run goes on. Independently,
every report, note and cached source is written only after its resolved path is proven to lie inside its directory.
"""

from __future__ import annotations

import logging
import os
from datetime import date
from types import SimpleNamespace

import pytest
from conftest import build_in_process_app
from fake_paper_providers import FakeOpenAlexWork
from test_references_and_comparisons import ABSTRACT_A, ABSTRACT_B, TOPICS, add_openalex_paper, drain

from paperwatch.core.errors import UnsafeOutputPath
from paperwatch.core.file_output import write_output_file_atomically
from paperwatch.rendering.comparison_notes import restore_missing_comparison_notes
from paperwatch.rendering.note_locations import (
    LINK_TO_NOTHING,
    comparison_note_link_from_sibling_dir,
    comparison_note_path,
    daily_report_path,
    paper_note_link_from_sibling_dir,
    paper_note_path,
)
from paperwatch.rendering.review_notes import write_paper_note_if_missing
from paperwatch.storage.source_cache import store_extracted_text

PAPER_ID = "p_0123456789abcdef"
REVIEW_ID = "r_0123456789abcdef"
COMPARISON_ID = "k_0123456789abcdef"
HOSTILE_IDS = [
    "../../../../TRAVERSAL_PROOF",
    "/etc/passwd",
    "p_0123456789abcdef/../../x",
    "r_0123456789abcdef\n",
    "",
    "..",
    "k_0123456789ABCDEF",
]


@pytest.mark.parametrize("hostile_id", HOSTILE_IDS)
def test_a_note_path_is_never_built_from_a_value_that_is_not_an_internal_id(tmp_path, hostile_id):
    with pytest.raises(UnsafeOutputPath):
        paper_note_path(tmp_path, hostile_id, REVIEW_ID)
    with pytest.raises(UnsafeOutputPath):
        paper_note_path(tmp_path, PAPER_ID, hostile_id)
    with pytest.raises(UnsafeOutputPath):
        comparison_note_path(tmp_path, hostile_id)
    assert paper_note_link_from_sibling_dir(hostile_id, REVIEW_ID) == LINK_TO_NOTHING
    assert comparison_note_link_from_sibling_dir(hostile_id) == LINK_TO_NOTHING


def test_note_paths_and_links_of_internal_ids_are_unchanged(tmp_path):
    assert paper_note_path(tmp_path, PAPER_ID, REVIEW_ID) == tmp_path / PAPER_ID / f"{REVIEW_ID}.md"
    assert comparison_note_path(tmp_path, COMPARISON_ID) == tmp_path / f"{COMPARISON_ID}.md"
    assert paper_note_link_from_sibling_dir(PAPER_ID, REVIEW_ID) == f"../papers/{PAPER_ID}/{REVIEW_ID}.md"
    assert daily_report_path(tmp_path, "2026-12-19") == tmp_path / "2026-12-19.md"


@pytest.mark.parametrize("report_date", ["../2026-12-19", "2026-12-19/../../x", "2026-12-19\n", "today"])
def test_a_report_path_is_built_only_from_a_date(tmp_path, report_date):
    with pytest.raises(UnsafeOutputPath):
        daily_report_path(tmp_path, report_date)


def test_a_paper_note_with_a_tampered_id_is_refused_before_anything_is_written(tmp_path):
    notes_dir = tmp_path / "output" / "papers"
    selected_review = SimpleNamespace(
        paper=SimpleNamespace(paper_id="../../../escaped"), review=SimpleNamespace(review_id=REVIEW_ID)
    )
    with pytest.raises(UnsafeOutputPath):
        write_paper_note_if_missing(notes_dir, selected_review)  # type: ignore[arg-type]
    assert sorted(path.name for path in tmp_path.rglob("*")) == []


def test_an_output_file_outside_its_directory_is_refused(tmp_path):
    notes_dir = tmp_path / "output" / "papers"
    notes_dir.mkdir(parents=True)
    with pytest.raises(UnsafeOutputPath):
        write_output_file_atomically(notes_dir / ".." / ".." / "escaped.md", b"x", containing_dir=notes_dir)
    assert not (tmp_path / "escaped.md").exists()


def test_an_output_file_behind_a_linked_directory_is_refused(tmp_path):
    notes_dir = tmp_path / "output" / "papers"
    notes_dir.mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    os.symlink(elsewhere, notes_dir / PAPER_ID)
    with pytest.raises(UnsafeOutputPath):
        write_output_file_atomically(notes_dir / PAPER_ID / f"{REVIEW_ID}.md", b"x", containing_dir=notes_dir)
    assert list(elsewhere.iterdir()) == []


def test_a_cached_text_is_written_only_inside_the_cache(tmp_path):
    cache_dir = tmp_path / "cache"
    (cache_dir / "sources").mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    os.symlink(elsewhere, cache_dir / "sources" / "e_0123456789abcdef")
    with pytest.raises(UnsafeOutputPath):
        store_extracted_text(cache_dir, "e_0123456789abcdef", "a" * 64, "text")
    assert list(elsewhere.iterdir()) == []


def test_a_tampered_comparison_id_is_skipped_by_name_and_nothing_is_written_outside_the_notes(tmp_path, caplog):
    # The floor is 0 so that these two reviews, whatever their scores, are compared (comparison_queue.py).
    app = build_in_process_app(
        tmp_path / "home",
        topics_toml=TOPICS,
        config_replacements={"minimum_reading_priority = 65": "minimum_reading_priority = 0"},
    )
    add_openalex_paper(
        app, FakeOpenAlexWork("W1", "Runtime monitoring of joint robot plans", ABSTRACT_A, date(2024, 3, 1))
    )
    add_openalex_paper(app, FakeOpenAlexWork("W2", "Proving joint robot plans exit-safe", ABSTRACT_B, date(2024, 3, 1)))
    drain(app)
    (comparison_id,) = [row[0] for row in app.connection.execute("SELECT comparison_id FROM comparisons")]
    notes_dir = app.config.comparison_notes_dir
    (notes_dir / f"{comparison_id}.md").unlink()
    app.connection.execute("PRAGMA foreign_keys = OFF")
    app.connection.execute(
        "UPDATE comparisons SET comparison_id = ? WHERE comparison_id = ?",
        ("../../../../TRAVERSAL_PROOF_comparison", comparison_id),
    )
    app.connection.commit()

    with caplog.at_level(logging.WARNING):
        assert restore_missing_comparison_notes(app.connection, notes_dir) == 0
    assert "TRAVERSAL_PROOF_comparison" in caplog.text
    assert not list(tmp_path.rglob("TRAVERSAL_PROOF*"))


def test_a_note_with_a_tampered_id_after_a_worker_commit_is_skipped_named_and_counted_by_status(
    tmp_path, caplog, capsys, monkeypatch
):
    from dataclasses import replace as replace_fields

    from paperwatch.app.worker import job_handlers
    from paperwatch.app.worker.work_cycle import WorkCycleOutcome, run_single_work_cycle
    from paperwatch.interfaces.cli.main import main

    app = build_in_process_app(tmp_path / "home", topics_toml=TOPICS)
    add_openalex_paper(
        app, FakeOpenAlexWork("W1", "Runtime monitoring of joint robot plans", ABSTRACT_A, date(2024, 3, 1))
    )
    from paperwatch.rendering.review_notes import load_selected_review as real_load

    def load_tampered(connection, review_id):  # the row as an altered database would return it
        selected = real_load(connection, review_id)
        return replace_fields(
            selected, paper=replace_fields(selected.paper, paper_id="../../../TRAVERSAL_PROOF_worker")
        )

    monkeypatch.setattr(job_handlers, "load_selected_review", load_tampered)
    with caplog.at_level(logging.WARNING):
        report = run_single_work_cycle(app, probe_paused_model_now=True)
    assert report.outcome == WorkCycleOutcome.JOB_COMPLETED
    assert "note skipped" in report.message and "paperwatch status" in report.message
    assert [line for line in caplog.text.splitlines() if "TRAVERSAL_PROOF_worker" in line] != []
    assert not list(tmp_path.rglob("TRAVERSAL_PROOF*"))
    assert app.connection.execute("SELECT COUNT(*) FROM reviews").fetchone()[0] == 1
    assert app.connection.execute("SELECT status FROM jobs WHERE kind = 'review_paper'").fetchone()[0] == "done"

    # The same row, altered in the database itself, is counted by `status`.
    app.connection.execute("PRAGMA foreign_keys = OFF")
    app.connection.execute("UPDATE reviews SET review_id = '../../../TRAVERSAL_PROOF_review'")
    app.connection.commit()
    app.close()
    capsys.readouterr()
    monkeypatch.setattr("paperwatch.interfaces.cli.main.arm_egress_policy_for_command", lambda *arguments: None)
    assert main(["--home", str(tmp_path / "home"), "status", "--all"]) == 0
    assert "Notes never written: 1 review and 0 comparisons" in capsys.readouterr().out
