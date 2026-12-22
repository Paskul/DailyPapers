"""Diversity in promotion: maximal marginal relevance over the candidates' embeddings.

With `[screening] diversity` = d (0 <= d < 1), each regular pick takes the qualifying candidate with the highest
    selection value = (1 - d) x fused score - d x redundancy
where redundancy is the largest normalize(cosine) = max(0, cosine) between the candidate and the papers already
TAKEN: read, or chosen for a reading earlier or earlier in this run. So a near-duplicate of a paper chosen today, or
already read, yields its slot to the next different paper. With d = 0 the selection value orders exactly like the
fused score. Ties are broken by paper id. A candidate whose vector is not in the embedding cache has redundancy 0;
a taken paper without a cached vector is not compared.

The vectors are the screening embeddings (L2-normalized, so a dot product is the cosine), read from the cache
without loading the model; nothing is embedded here. A candidate is compared when the selection asks about it, with
all taken papers in one matrix product. The selection asks about few candidates; comparing each of a large pool with
every paper ever read took up to a minute, inside promotion's write transaction.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np

# Two records of one text have the same vector, but their place in the matrix can change the last digit of a product.
# Similarities this close count as equal, and the first of the papers is named.
EQUAL_SIMILARITY_TOLERANCE = 1e-12


class RedundancyTracker:
    """How close a candidate is to the papers taken before it, and to which one. `vector_of_candidate` gives a
    candidate's vector, or None when it has none; `taken_vectors` are the papers taken before this run. All vectors
    come from one embedding model, so they have one length."""

    def __init__(
        self, vector_of_candidate: Callable[[str], np.ndarray | None], taken_vectors: Mapping[str, np.ndarray]
    ) -> None:
        self._vector_of_candidate = vector_of_candidate
        self._taken_before_ids = sorted(taken_vectors)
        self._taken_before = np.array([taken_vectors[paper_id] for paper_id in self._taken_before_ids], dtype=float)
        self._chosen_now_ids: list[str] = []
        self._chosen_now: list[np.ndarray] = []
        self._answer_by_paper_id: dict[str, tuple[float, str | None]] = {}

    def take(self, paper_id: str) -> None:
        """Count a candidate chosen in this run as taken (no-op when it has no vector)."""
        vector = self._vector_of_candidate(paper_id)
        if vector is not None:
            self._chosen_now_ids.append(paper_id)
            self._chosen_now.append(vector)
            self._answer_by_paper_id.clear()

    def redundancy(self, paper_id: str) -> float:
        return self._compare(paper_id)[0]

    def most_similar_taken_paper_id(self, paper_id: str) -> str | None:
        return self._compare(paper_id)[1]

    def _compare(self, paper_id: str) -> tuple[float, str | None]:
        """(max(0, cosine) of the closest taken paper, its id); (0, None) for a candidate that is like none."""
        if paper_id not in self._answer_by_paper_id:
            redundancy, most_similar = 0.0, None
            vector = self._vector_of_candidate(paper_id)
            if vector is not None:
                for taken_ids, taken_vectors in (
                    (self._taken_before_ids, self._taken_before),
                    (self._chosen_now_ids, np.array(self._chosen_now, dtype=float)),
                ):
                    similarity, taken_id = _closest(vector, taken_ids, taken_vectors)
                    if similarity > redundancy + EQUAL_SIMILARITY_TOLERANCE:
                        redundancy, most_similar = similarity, taken_id
            self._answer_by_paper_id[paper_id] = (redundancy, most_similar)
        return self._answer_by_paper_id[paper_id]


def _closest(vector: np.ndarray, paper_ids: Sequence[str], vectors: np.ndarray) -> tuple[float, str | None]:
    """(max(0, cosine) of the closest paper, its id, of equally close papers the first); (0, None) without papers."""
    if not paper_ids:
        return 0.0, None
    similarities = np.clip(vectors @ vector.astype(float), 0.0, 1.0)
    highest = float(similarities.max())
    return highest, paper_ids[int(np.argmax(similarities >= highest - EQUAL_SIMILARITY_TOLERANCE))]


def selection_value(fused_score: float, redundancy: float, diversity: float) -> float:
    """The MMR value of one pick (module docstring)."""
    return (1.0 - diversity) * fused_score - diversity * redundancy
