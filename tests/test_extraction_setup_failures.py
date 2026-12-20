"""An extractor that cannot run is a problem of the setup, not of the file: nothing is marked failed, the stage stops
trying for this run and says so once, and the files are extracted on the run after the setup is fixed. A failure of
the extraction itself stays `failed`, and is tried again only under another extractor image."""

from __future__ import annotations

import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from conftest import build_in_process_app

from paperwatch.config import ExtractorSettings
from paperwatch.core.errors import ExtractionError, ExtractorUnavailable
from paperwatch.core.paper_records import CollectedPaperRecord
from paperwatch.pipeline.collection_context import CollectionContext
from paperwatch.pipeline.fulltext.sandboxed_extractor import extract_text_in_sandbox
from paperwatch.pipeline.fulltext.source_text import SourceTextRunCounts, SourceTextSettings, _extract_pending_texts
from paperwatch.storage.catalog import record_collected_paper
from paperwatch.storage.database import write_transaction
from paperwatch.storage.fulltext_sources import AcquiredSourceFile, record_source_text_acquired
from paperwatch.storage.source_cache import store_source_bytes

FIRST_IMAGE = "a" * 64
SECOND_IMAGE = "b" * 64


def write_runtime(directory: Path, name: str, run_behaviour: str) -> Path:
    """A fake container runtime: every `run` appends a line to `<name>.runs`, then does `run_behaviour`."""
    runtime_path = directory / name
    runtime_path.write_text(
        textwrap.dedent(f"""\
        #!/bin/sh
        if [ "$1" = "rm" ]; then exit 0; fi
        echo run >> "{directory}/{name}.runs"
        {run_behaviour}
    """)
    )
    runtime_path.chmod(0o755)
    return runtime_path


def runs_of(runtime_path: Path) -> int:
    runs_file = runtime_path.parent / f"{runtime_path.name}.runs"
    return len(runs_file.read_text().splitlines()) if runs_file.exists() else 0


@pytest.fixture
def home(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    yield SimpleNamespace(app=app, cache_dir=tmp_path / "cache", directory=tmp_path)
    app.close()


def add_acquired_source_file(home, arxiv_id: str) -> Path:
    """An acquired, not yet extracted source file of a new paper; returns the cached file."""
    outcome = record_collected_paper(
        home.app.connection,
        CollectedPaperRecord(
            provider="arxiv",
            provider_paper_id=f"{arxiv_id}v1",
            title=f"Synthetic paper {arxiv_id}",
            authors=("A. Synthetic",),
            abstract="SYNTHETIC abstract.",
            first_published_date="2026-08-01",
            latest_revision_date=None,
            source_version="v1",
            discovery_route="arxiv-feed:cs.RO",
        ),
    )
    cached = store_source_bytes(
        home.cache_dir, outcome.edition_id, f"%PDF-1.4 synthetic {arxiv_id}".encode(), "application/pdf"
    )
    with write_transaction(home.app.connection):
        record_source_text_acquired(
            home.app.connection,
            AcquiredSourceFile(
                outcome.edition_id,
                outcome.paper_id,
                cached.file_path.name,
                cached.content_sha256,
                "application/pdf",
                cached.byte_count,
            ),
            text_route="arxiv_pdf",
            downloaded_from_network=True,
            recorded_at="2026-12-18T00:00:00Z",
        )
    return cached.file_path


def extract_pending(home, runtime_path: Path, image: str = FIRST_IMAGE) -> SourceTextRunCounts:
    context = SimpleNamespace(  # the parts of a collection context that extraction uses
        connection=home.app.connection,
        started_at_timestamp="2026-12-18T01:00:00Z",
        active_seed_paper_ids=frozenset(),
        max_attempts_per_job=3,
    )
    settings = SourceTextSettings(
        home.cache_dir, home.directory / "local", ExtractorSettings(container_runtime=str(runtime_path), image=image)
    )
    counts = SourceTextRunCounts()
    _extract_pending_texts(cast(CollectionContext, context), settings, counts)
    return counts


def extraction_states(home) -> list[tuple[str, str | None]]:
    return [
        (row["extraction_status"], row["extractor_image"])
        for row in home.app.connection.execute(
            "SELECT extraction_status, extractor_image FROM edition_source_texts ORDER BY edition_id"
        )
    ]


@pytest.mark.parametrize("exit_code", [125, 126, 127])
def test_a_runtime_failure_exit_code_means_the_extractor_is_unavailable(home, exit_code):
    source_file = add_acquired_source_file(home, "2608.00001")
    runtime = write_runtime(home.directory, "fake-podman", f"echo 'image not known' >&2; exit {exit_code}")
    with pytest.raises(ExtractorUnavailable, match=f"status {exit_code}") as unavailable:
        extract_text_in_sandbox(
            home.cache_dir, source_file, ExtractorSettings(container_runtime=str(runtime), image=FIRST_IMAGE)
        )
    assert "image inspect" in (unavailable.value.operator_hint or "")
    assert "paperwatch doctor" in (unavailable.value.operator_hint or "")


def test_a_runtime_that_cannot_be_started_means_the_extractor_is_unavailable(home):
    source_file = add_acquired_source_file(home, "2608.00001")
    not_executable = home.directory / "not-a-runtime"
    not_executable.write_text("plain text, not executable")
    with pytest.raises(ExtractorUnavailable, match="cannot start the container runtime"):
        extract_text_in_sandbox(
            home.cache_dir, source_file, ExtractorSettings(container_runtime=str(not_executable), image=FIRST_IMAGE)
        )


def test_a_parser_failure_is_an_extraction_error_of_that_file(home):
    source_file = add_acquired_source_file(home, "2608.00001")
    runtime = write_runtime(home.directory, "fake-podman", "echo 'broken pdf' >&2; exit 3")
    with pytest.raises(ExtractionError) as failure:
        extract_text_in_sandbox(
            home.cache_dir, source_file, ExtractorSettings(container_runtime=str(runtime), image=FIRST_IMAGE)
        )
    assert not isinstance(failure.value, ExtractorUnavailable)


def test_an_extractor_that_cannot_run_marks_nothing_failed_and_the_files_extract_once_it_runs(home):
    add_acquired_source_file(home, "2608.00001")
    add_acquired_source_file(home, "2608.00002")
    broken = write_runtime(home.directory, "broken-podman", "echo 'Error: image not known' >&2; exit 125")

    counts = extract_pending(home, broken)

    assert runs_of(broken) == 1  # the first failure ends extraction for this run
    assert counts.extraction_failed == 0 and counts.extraction_waiting_for_extractor == 2
    assert [status for status, _image in extraction_states(home)] in (
        ["not_configured", "pending"],
        ["pending", "not_configured"],
    )
    line = counts.describe_extractor_unavailable()
    assert line is not None and line.startswith("Extractor: NOT usable, so 2 source files wait")
    assert "image not known" in line and "paperwatch doctor" in line

    working = write_runtime(home.directory, "working-podman", "printf 'extracted text'")
    fixed_counts = extract_pending(home, working)

    assert fixed_counts.extracted == 2 and fixed_counts.describe_extractor_unavailable() is None
    assert extraction_states(home) == [("extracted", FIRST_IMAGE), ("extracted", FIRST_IMAGE)]


def test_a_failed_extraction_is_tried_again_only_under_another_image(home):
    add_acquired_source_file(home, "2608.00001")
    failing = write_runtime(home.directory, "failing-podman", "echo 'broken pdf' >&2; exit 3")

    assert extract_pending(home, failing).extraction_failed == 1
    assert extraction_states(home) == [("failed", FIRST_IMAGE)]
    assert extract_pending(home, failing).extraction_failed == 0  # the same image is not tried again
    assert runs_of(failing) == 1

    working = write_runtime(home.directory, "working-podman", "printf 'extracted text'")
    assert extract_pending(home, working, image=SECOND_IMAGE).extracted == 1
    assert extraction_states(home) == [("extracted", SECOND_IMAGE)]
