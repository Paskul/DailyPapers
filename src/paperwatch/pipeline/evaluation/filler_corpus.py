"""A large pool for the ranking benchmark: the graded corpus with thousands of deterministic filler papers added.

The bundled corpus has 72 papers per pool; there one rank is 1.4 percentile points, so a rule that trades fused score
for something else cannot reach far down the ranking. In a real pool of thousands the fused scores at the top lie
close together (rank 1 and rank 130 differ by about two percentile points), and such a rule can then pass over the
best papers. Filler papers make the corpus pools that large. Each is a word salad drawn from the corpus's own
abstracts (so it is loosely on every topic's subject, as the papers a search finds are, and the signals spread
continuously instead of separating corpus from filler), it is graded 0 for every topic, and it is old enough never
to be a new release. The words come from a seeded generator: the same count gives the same corpus everywhere.
"""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import replace

from paperwatch.core.graded_corpus import CorpusPaper, GradedCorpus

FILLER_TITLE_WORDS = 8
FILLER_ABSTRACT_WORDS = 80
FILLER_MINIMUM_AGE_DAYS = 400


def corpus_vocabulary(corpus: GradedCorpus) -> list[str]:
    words = {
        word
        for paper in corpus.papers
        for word in re.findall(r"[a-z]+", f"{paper.title} {paper.abstract}".lower())
        if len(word) > 3
    }
    return sorted(words)


def with_filler_papers(corpus: GradedCorpus, count: int) -> GradedCorpus:
    """`corpus` with `count` filler papers appended (module docstring)."""
    vocabulary = corpus_vocabulary(corpus)
    fillers = []
    for index in range(count):
        generator = random.Random(f"paperwatch-filler-{index}")  # noqa: S311  # test data, not secrets
        title = " ".join(generator.choices(vocabulary, k=FILLER_TITLE_WORDS)).capitalize()
        abstract = " ".join(generator.choices(vocabulary, k=FILLER_ABSTRACT_WORDS)).capitalize() + "."
        fillers.append(
            CorpusPaper(
                paper_id=f"filler-{index:05d}",
                title=title,
                authors=("F. Iller",),
                abstract=abstract,
                published_days_ago=FILLER_MINIMUM_AGE_DAYS + index % 365,
                doi=f"10.5555/filler.{index:05d}",
                references=(),
            )
        )
    digest = hashlib.sha256(f"{corpus.sha256}|filler|{count}".encode()).hexdigest()
    return replace(corpus, papers=corpus.papers + tuple(fillers), sha256=digest)
