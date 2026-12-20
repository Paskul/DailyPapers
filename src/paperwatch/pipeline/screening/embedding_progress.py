"""What screening says while it embeds many new papers on this machine: the step that takes longest on a first run.

The embeddings are cached, so later runs embed only papers that are new. A first run (or a changed embedding model)
may embed thousands of titles and abstracts on the CPU, which takes minutes. `EmbeddingProgressLines` receives
(embedded so far, to embed in all) from paperwatch.models.text_embedders.embed_texts_with_cache and writes:

  * before the first batch, how many papers will be embedded;
  * at most every PROGRESS_LINE_INTERVAL_SECONDS, how far it is, with the time left estimated from the rate
    measured so far in this run (never from an assumed speed);
  * at the end, how long it took.

A step with fewer than MINIMUM_PAPERS_TO_ANNOUNCE papers finishes in seconds and says nothing.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

EMBEDDING_PROGRESS_BATCH_SIZE = 256  # embedded and cached together; progress is known after each batch
MINIMUM_PAPERS_TO_ANNOUNCE = 200
PROGRESS_LINE_INTERVAL_SECONDS = 30.0


def describe_duration(seconds: float) -> str:
    """'40 s', '3 min', '1 h 05 min': rounded, for a person reading a progress line."""
    if seconds < 90:
        return f"{max(1, round(seconds))} s"
    minutes = round(seconds / 60)
    return f"{minutes} min" if minutes < 60 else f"{minutes // 60} h {minutes % 60:02d} min"


@dataclass
class EmbeddingProgressLines:
    report_line: Callable[[str], None]
    monotonic: Callable[[], float] = time.monotonic
    _started_at: float = field(default=0.0, init=False)
    _last_line_at: float = field(default=0.0, init=False)

    def __call__(self, embedded_count: int, total_count: int) -> None:
        if total_count < MINIMUM_PAPERS_TO_ANNOUNCE:
            return
        now = self.monotonic()
        if embedded_count == 0:
            self._started_at = self._last_line_at = now
            self.report_line(
                f"Screening: embedding the titles and abstracts of {total_count:,} new papers on this machine "
                "(later runs embed only papers that are new) ..."
            )
            return
        elapsed_seconds = now - self._started_at
        if embedded_count >= total_count:
            self.report_line(f"Screening: {total_count:,} papers embedded in {describe_duration(elapsed_seconds)}")
            return
        if now - self._last_line_at < PROGRESS_LINE_INTERVAL_SECONDS or elapsed_seconds <= 0:
            return
        self._last_line_at = now
        seconds_left = (total_count - embedded_count) * elapsed_seconds / embedded_count
        self.report_line(
            f"Screening: {embedded_count:,} of {total_count:,} papers embedded "
            f"(about {describe_duration(seconds_left)} left at the rate so far)"
        )
