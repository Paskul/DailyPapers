"""The feedback similarity signal: closer to papers the user marked relevant than to papers marked not relevant.

`paperwatch feedback` records verdicts (paperwatch.storage.paper_feedback). For one topic the verdicts that count are,
per paper, the latest one given for that topic or for every topic. Definition, with normalize(cosine) = max(0, cosine)
over the same embeddings as the seed signal:

    closeness(d, S)   mean normalize(cosine(d, s)) over the `closest_count` papers s in S most similar to d
                      (0 when S is empty)
    signal(d)         0.5 + 0.5 x (closeness(d, marked relevant) - closeness(d, marked not relevant)), in 0-1
A paper never counts as its own neighbour, so marking a paper relevant does not raise its own score (and a label
does not leak into its own feature in the learned fusion). Without any verdict of either kind for the topic (other
than the paper's own), the signal is unavailable (None) and leaves the fusion unchanged. The verdict `seed` is not
part of this signal: a seed acts through the seed similarity instead.
"""

from __future__ import annotations

import numpy as np


def closest_mean_similarity(
    cosines: np.ndarray, paper_ids: tuple[str, ...], own_paper_id: str, closest_count: int
) -> float:
    """Mean normalized similarity of the closest papers, excluding the paper itself; 0.0 when none remain."""
    similarities = sorted(
        (max(0.0, min(1.0, float(cosine))) for cosine, paper_id in zip(cosines, paper_ids) if paper_id != own_paper_id),
        reverse=True,
    )[:closest_count]
    return sum(similarities) / len(similarities) if similarities else 0.0


def compute_feedback_similarity(
    relevant_cosines: np.ndarray,
    relevant_paper_ids: tuple[str, ...],
    not_relevant_cosines: np.ndarray,
    not_relevant_paper_ids: tuple[str, ...],
    own_paper_id: str,
    closest_count: int,
) -> float | None:
    """The signal for one paper (module docstring); None when no verdict other than its own exists."""
    has_other_relevant = any(paper_id != own_paper_id for paper_id in relevant_paper_ids)
    has_other_not_relevant = any(paper_id != own_paper_id for paper_id in not_relevant_paper_ids)
    if not (has_other_relevant or has_other_not_relevant):
        return None
    toward_relevant = closest_mean_similarity(relevant_cosines, relevant_paper_ids, own_paper_id, closest_count)
    toward_not_relevant = closest_mean_similarity(
        not_relevant_cosines, not_relevant_paper_ids, own_paper_id, closest_count
    )
    return 0.5 + 0.5 * (toward_relevant - toward_not_relevant)
