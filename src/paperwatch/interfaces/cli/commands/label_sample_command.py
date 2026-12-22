"""`paperwatch label-sample OUTPUT.csv [--size 40] [--seed N]` (ranking quality): write a fixed,
shuffled sample of screened candidates WITHOUT scores for the operator to mark "would read" and why. Read-only on the
database; never overwrites an existing file. `paperwatch evaluate ranking --labels` reads the filled-in sheet."""

from __future__ import annotations

import argparse
import shlex
import sys

from paperwatch.app.context import AppContext
from paperwatch.core.plurals import count_noun
from paperwatch.pipeline.evaluation.label_sample import draw_label_sample, write_label_sheet

EXIT_CODE_LABEL_SAMPLE_FAILED = 15


def run_label_sample_command(app: AppContext, arguments: argparse.Namespace) -> int:
    topics = app.load_active_topics()
    sample = draw_label_sample(app.connection, topics, sample_size=arguments.sample_size, seed=arguments.sample_seed)
    if not sample:
        print("paperwatch: FAILED [label-sample] no screened candidates yet (run `collect` first)", file=sys.stderr)
        return EXIT_CODE_LABEL_SAMPLE_FAILED
    try:
        write_label_sheet(app.connection, topics, sample, arguments.output_path)
    except FileExistsError:
        print(
            f"paperwatch: FAILED [label-sample] {arguments.output_path} exists; labels are never overwritten",
            file=sys.stderr,
        )
        return EXIT_CODE_LABEL_SAMPLE_FAILED
    topic_count = len({candidate.topic_id for candidate in sample})
    print(
        f"wrote {count_noun(len(sample), 'candidate')} across {count_noun(topic_count, 'topic')} to "
        f"{arguments.output_path} (seed "
        f"{arguments.sample_seed}); fill in would_read (yes/no) and reason before looking at any score"
    )
    print(
        "then measure the ranking against your grades: "
        f"paperwatch evaluate ranking --labels {shlex.quote(str(arguments.output_path))}"
    )
    return 0
