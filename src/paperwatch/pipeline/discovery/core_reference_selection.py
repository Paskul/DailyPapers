"""The rules of the core-references route, free of I/O: who is a parent, and which cited works are looked up.

Parents of a topic: its pool's candidates in fused-score order, the first `parents_per_topic` that can be asked for
(an OpenAlex alias, not withdrawn, not a paper whose identifier the gateway withholds), then, with seed lookups on,
its seeds and example papers that have an OpenAlex alias.

A cited work qualifies when at least `minimum_citing_parents` candidate parents cite it, or at least
`minimum_citing_seeds` seed parents. Qualifying works that are neither in the catalog nor looked up before are taken,
most citing parents first (ties: the OpenAlex id), up to what the per-run and the total cap leave.

Reference lists asked for in a run: every parent never asked for, and at most one request's worth of the parents an
earlier answer left out (asked for again, so one odd answer does not lose them; given up after
MAXIMUM_ANSWERS_WITHOUT_RECORD such answers).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from paperwatch.storage.core_references import (
    PARENT_KIND_CANDIDATE,
    PARENT_KIND_SEED,
    CitedWorkCount,
    CoreReferenceParent,
)

MAXIMUM_ANSWERS_WITHOUT_RECORD = 3  # answers that left a parent out before it is stored as having no record


def choose_parents_to_ask_for(
    never_asked: Sequence[str], left_out_before: Sequence[str], *, ids_per_request: int
) -> list[str]:
    """The parents whose reference lists this run asks for, in order: those never asked for, then at most
    `ids_per_request` of those an earlier answer left out, so asking again adds at most one request to a run."""
    return [*never_asked, *left_out_before[:ids_per_request]]


@dataclass(frozen=True)
class ChosenParent:
    parent: CoreReferenceParent
    openalex_work_id: str


def choose_parents(
    ranked_pool: Sequence[str],
    seed_paper_ids: Iterable[str],
    *,
    parents_per_topic: int,
    openalex_work_id_of: Callable[[str], str | None],
    may_be_asked_for: Callable[[str], bool],
    include_seeds: bool,
) -> list[ChosenParent]:
    """The topic's parents (module docstring). `ranked_pool` is the pool best first; `openalex_work_id_of` gives a
    paper's OpenAlex alias or None; `may_be_asked_for` is False for a withdrawn paper or one whose identifier must not
    be sent."""
    chosen: list[ChosenParent] = []
    for rank, paper_id in enumerate(ranked_pool, start=1):
        if len(chosen) >= parents_per_topic:
            break
        work_id = openalex_work_id_of(paper_id)
        if work_id is not None and may_be_asked_for(paper_id):
            chosen.append(ChosenParent(CoreReferenceParent(paper_id, PARENT_KIND_CANDIDATE, rank), work_id))
    if include_seeds:
        taken = {choice.parent.paper_id for choice in chosen}
        for seed_paper_id in dict.fromkeys(seed_paper_ids):
            work_id = openalex_work_id_of(seed_paper_id)
            if seed_paper_id not in taken and work_id is not None and may_be_asked_for(seed_paper_id):
                chosen.append(ChosenParent(CoreReferenceParent(seed_paper_id, PARENT_KIND_SEED, None), work_id))
    return chosen


def qualifies(count: CitedWorkCount, *, minimum_citing_parents: int, minimum_citing_seeds: int) -> bool:
    return count.citing_candidates >= minimum_citing_parents or count.citing_seeds >= minimum_citing_seeds


def select_works_to_look_up(
    counts: Iterable[CitedWorkCount],
    *,
    minimum_citing_parents: int,
    minimum_citing_seeds: int,
    looked_up_before: set[str],
    may_be_asked_for: Callable[[str], bool],
    per_run_cap: int,
    total_left: int,
) -> list[CitedWorkCount]:
    """The works to look up now, in order (module docstring). A work already in the catalog (`cited_paper_id` set),
    looked up before, or whose identifier must not be sent is never taken."""
    eligible = [
        count
        for count in counts
        if qualifies(count, minimum_citing_parents=minimum_citing_parents, minimum_citing_seeds=minimum_citing_seeds)
        and count.cited_paper_id is None
        and count.openalex_work_id not in looked_up_before
    ]
    eligible.sort(key=lambda count: (-count.citing_parents, count.openalex_work_id))
    limit = max(0, min(per_run_cap, total_left))
    selected: list[CitedWorkCount] = []
    for count in eligible:
        if len(selected) >= limit:
            break
        if may_be_asked_for(count.openalex_work_id):
            selected.append(count)
    return selected


def count_qualifying(
    counts: Iterable[CitedWorkCount], *, minimum_citing_parents: int, minimum_citing_seeds: int
) -> int:
    return sum(
        qualifies(count, minimum_citing_parents=minimum_citing_parents, minimum_citing_seeds=minimum_citing_seeds)
        for count in counts
    )
