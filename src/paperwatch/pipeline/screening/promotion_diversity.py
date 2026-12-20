"""Diversity in promotion: maximal marginal relevance over the candidates' embeddings.

With `[screening] diversity` = d (0 <= d < 1), each regular pick takes the qualifying candidate with the highest
    selection value = (1 - d) x fused score - d x redundancy
where redundancy is the largest normalize(cosine) = max(0, cosine) between the candidate and the papers already
TAKEN: read, or chosen for a reading earlier or earlier in this run. So a near-duplicate of a paper chosen today, or
already read, yields its slot to the next different paper. With d = 0 the selection value orders exactly like the
fused score. Ties are broken by paper id. A candidate whose vector is not in the embedding cache has redundancy 0;
a taken paper without a cached vector is not compared.

The vectors are the screening embeddings (L2-normalized, so a dot product is the cosine), read from the cache
without loading the model; nothing is embedded here.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


class RedundancyTracker:
    """The redundancy of every candidate against the taken papers, updated as papers are chosen."""

    def __init__(
        self,
        candidate_vectors: Mapping[str, np.ndarray],
        taken_vectors: Mapping[str, np.ndarray],
    ) -> None:
        self._candidate_ids = sorted(candidate_vectors)
        self._row_of_candidate = {paper_id: row for row, paper_id in enumerate(self._candidate_ids)}
        dimensions = next(iter(candidate_vectors.values())).shape[0] if candidate_vectors else 0
        self._candidate_matrix = (
            np.vstack([candidate_vectors[paper_id] for paper_id in self._candidate_ids]).astype(np.float64)
            if self._candidate_ids
            else np.zeros((0, dimensions))
        )
        self._redundancy = np.zeros(len(self._candidate_ids), dtype=np.float64)
        self._most_similar: list[str | None] = [None] * len(self._candidate_ids)
        for taken_paper_id in sorted(taken_vectors):
            self._take_vector(taken_paper_id, taken_vectors[taken_paper_id])

    def _take_vector(self, taken_paper_id: str, vector: np.ndarray) -> None:
        if not self._candidate_ids or vector.shape[0] != self._candidate_matrix.shape[1]:
            return
        similarities = np.clip(self._candidate_matrix @ vector.astype(np.float64), 0.0, 1.0)
        for row in np.nonzero(similarities > self._redundancy)[0]:
            self._redundancy[row] = similarities[row]
            self._most_similar[row] = taken_paper_id

    def take(self, paper_id: str) -> None:
        """Count a candidate chosen in this run as taken (no-op when it has no vector)."""
        row = self._row_of_candidate.get(paper_id)
        if row is not None:
            self._take_vector(paper_id, self._candidate_matrix[row])

    def redundancy(self, paper_id: str) -> float:
        row = self._row_of_candidate.get(paper_id)
        return 0.0 if row is None else float(self._redundancy[row])

    def most_similar_taken_paper_id(self, paper_id: str) -> str | None:
        row = self._row_of_candidate.get(paper_id)
        return None if row is None else self._most_similar[row]


def selection_value(fused_score: float, redundancy: float, diversity: float) -> float:
    """The MMR value of one pick (module docstring)."""
    return (1.0 - diversity) * fused_score - diversity * redundancy
