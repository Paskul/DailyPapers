"""`collect` says what it is doing before a step that can take minutes, and how far it is while that step runs.

The longest step on a first run is embedding every new paper for screening on this machine; the source-text stage
may wait for a paused provider; the provider stages wait for each provider's request spacing.
"""

from __future__ import annotations

from datetime import date

import pytest
from conftest import build_in_process_app
from fake_paper_providers import FeedItem
from test_collection import (
    app_with_extractor,  # noqa: F401  (pytest fixture)
    collect,
    providers,  # noqa: F401  (pytest fixture)
    synthetic_paper,
    test_clock,  # noqa: F401  (pytest fixture)
)

from paperwatch.models.text_embedders import HashingTestEmbedder, embed_texts_with_cache
from paperwatch.pipeline.fulltext import source_text
from paperwatch.pipeline.screening.embedding_progress import (
    MINIMUM_PAPERS_TO_ANNOUNCE,
    PROGRESS_LINE_INTERVAL_SECONDS,
    EmbeddingProgressLines,
    describe_duration,
)
from paperwatch.storage.embedding_cache import hash_model_input_text, load_cached_vectors


class SteppedClock:
    """A monotonic clock that moves on by a fixed step each time it is read."""

    def __init__(self, step_seconds: float) -> None:
        self.now, self.step_seconds = 0.0, step_seconds

    def __call__(self) -> float:
        self.now += self.step_seconds
        return self.now


def test_a_long_embedding_step_is_announced_with_its_size_then_reports_progress_and_its_duration():
    lines: list[str] = []
    progress = EmbeddingProgressLines(lines.append, monotonic=SteppedClock(PROGRESS_LINE_INTERVAL_SECONDS))
    total = 2169
    for embedded in (0, 256, 512, 768, total):
        progress(embedded, total)
    assert lines[0] == (
        "Screening: embedding the titles and abstracts of 2,169 new papers on this machine "
        "(later runs embed only papers that are new) ..."
    )
    # 256 papers in 30 s at the first progress line: 1,913 left take about 224 s at that measured rate
    assert lines[1] == "Screening: 256 of 2,169 papers embedded (about 4 min left at the rate so far)"
    assert lines[-1] == "Screening: 2,169 papers embedded in 2 min"
    assert len(lines) == 5


def test_progress_lines_come_at_most_every_interval_and_a_small_step_says_nothing():
    lines: list[str] = []
    progress = EmbeddingProgressLines(lines.append, monotonic=SteppedClock(1.0))
    progress(0, 5000)
    for embedded in range(256, 5000, 256):
        progress(embedded, 5000)
    assert len(lines) == 1  # 19 batches in 19 s: no progress line is due yet
    quiet: list[str] = []
    small_step = EmbeddingProgressLines(quiet.append)
    small_step(0, MINIMUM_PAPERS_TO_ANNOUNCE - 1)
    small_step(MINIMUM_PAPERS_TO_ANNOUNCE - 1, MINIMUM_PAPERS_TO_ANNOUNCE - 1)
    assert quiet == []


def test_durations_read_like_a_person_would_say_them():
    assert [describe_duration(seconds) for seconds in (0.2, 40, 89, 224, 3900)] == [
        "1 s",
        "40 s",
        "89 s",
        "4 min",
        "1 h 05 min",
    ]


def test_embedding_with_progress_caches_each_batch_as_it_goes_and_reports_after_each(tmp_path):
    app = build_in_process_app(tmp_path / "home")
    try:
        embedder = HashingTestEmbedder()
        texts = [f"paper number {number} about runtime monitors" for number in range(10)]
        cached_counts: list[tuple[int, int, int]] = []

        def record_progress(embedded: int, total: int) -> None:
            cached = load_cached_vectors(app.connection, embedder.identity, set(cached_hashes))
            cached_counts.append((embedded, total, len(cached)))

        cached_hashes = [hash_model_input_text(text) for text in texts]
        with_progress = embed_texts_with_cache(
            app.connection, embedder, texts, on_progress=record_progress, progress_batch_size=4
        )
        assert cached_counts == [(0, 10, 0), (4, 10, 4), (8, 10, 8), (10, 10, 10)]
        assert (with_progress == embedder.embed_texts(texts)).all()
        cached_counts.clear()
        embed_texts_with_cache(app.connection, embedder, texts, on_progress=record_progress)
        assert cached_counts == []  # everything is cached: nothing to embed, nothing to say
    finally:
        app.close()


@pytest.mark.usefixtures("every_topic_in_fallback")
def test_the_source_text_stage_says_so_before_it_waits_for_a_paused_provider(
    app_with_extractor,  # noqa: F811
    providers,  # noqa: F811
    test_clock,  # noqa: F811
    monkeypatch,
    capsys,
):
    printed_before_the_wait: list[str] = []

    def wait(seconds: float) -> None:
        printed_before_the_wait.append(capsys.readouterr().out)
        test_clock.advance(seconds=seconds)

    monkeypatch.setattr(source_text, "wait_for_provider_pause", wait)
    providers.feeds["cs.RO"] = (
        date(2026, 11, 16),
        [FeedItem(synthetic_paper("2611.06100", date(2026, 11, 13)), "new")],
    )
    providers.statuses_before_success[("export.arxiv.org", "/pdf/")] = [429, 429]  # refused, and on the retry
    collect(app_with_extractor, providers)
    [output_before_the_wait] = printed_before_the_wait
    last_line = output_before_the_wait.splitlines()[-1]
    assert last_line.startswith("Source text: waiting ") and "for a paused provider to resume (1 paper waiting" in (
        last_line
    )
