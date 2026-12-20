"""The lexical relevance signal: BM25 of a paper's title and abstract against the topic's own words.

Embeddings blur exact technical terms ("Dafny", "signal temporal logic"); BM25 rewards them, weighted by how rare
they are among today's candidates. Definition, for one topic:

    query terms   the distinct match words (phrase_matching.split_into_match_words: case-folded runs of letters and
                  digits, a simple plural "s" removed) of the topic's question text, its approved phrases, and the
                  titles of its seeds
    corpus        the topic's POOL: the candidates ranked together for this topic in this run
    BM25(d)       sum over query terms t of  idf(t) * f(t,d) * (k1 + 1) / (f(t,d) + k1 * (1 - b + b * |d| / avgdl))
                  with idf(t) = ln(1 + (N - n(t) + 0.5) / (n(t) + 0.5)), k1 = 1.2, b = 0.75, N = pool size,
                  n(t) = pool documents containing t, |d| = words in d, avgdl = mean |d| over the pool
    signal(d)     BM25(d) / max BM25 over the pool, in 0-1. When no pool document contains a query term, the signal
                  is unavailable (None) for the whole pool.
A paper outside the pool (a labelled paper for the learned fusion) is scored with the pool's statistics and its
value is capped at 1. Terms are summed in sorted order, so the result does not depend on input order.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping

from paperwatch.pipeline.screening.phrase_matching import WORD_PATTERN, split_into_match_words, strip_simple_plural

BM25_TERM_SATURATION = 1.2  # k1
BM25_LENGTH_NORMALIZATION = 0.75  # b


def build_topic_query_terms(topic_texts: Iterable[str]) -> tuple[str, ...]:
    """The distinct match words of the topic's texts (question, approved phrases, seed titles), sorted."""
    return tuple(sorted({word for text in topic_texts for word in split_into_match_words(text)}))


def count_document_words(document_text: str) -> Counter[str]:
    """Counter(split_into_match_words(text)), computed per distinct word (the plural rule runs once per word)."""
    match_word_counts: Counter[str] = Counter()
    for word, count in Counter(WORD_PATTERN.findall(document_text.casefold())).items():
        match_word_counts[strip_simple_plural(word)] += count
    return match_word_counts


def compute_lexical_relevance(
    query_terms: tuple[str, ...],
    pool_word_counts: Mapping[str, Counter[str]],
    outside_word_counts: Mapping[str, Counter[str]] | None = None,
) -> dict[str, float | None]:
    """The signal for every pool paper and every outside paper ({paper id: value}); see the module docstring."""
    outside_word_counts = outside_word_counts or {}
    all_paper_ids = list(pool_word_counts) + [
        paper_id for paper_id in outside_word_counts if paper_id not in pool_word_counts
    ]
    pool_size = len(pool_word_counts)
    if pool_size == 0 or not query_terms:
        return dict.fromkeys(all_paper_ids)
    average_length = sum(sum(counts.values()) for counts in pool_word_counts.values()) / pool_size
    inverse_document_frequency = {}
    for term in query_terms:
        documents_with_term = sum(1 for counts in pool_word_counts.values() if term in counts)
        if documents_with_term:
            inverse_document_frequency[term] = math.log(
                1.0 + (pool_size - documents_with_term + 0.5) / (documents_with_term + 0.5)
            )
    if not inverse_document_frequency:
        return dict.fromkeys(all_paper_ids)

    def bm25(word_counts: Counter[str]) -> float:
        document_length = sum(word_counts.values())
        length_factor = (
            1.0 - BM25_LENGTH_NORMALIZATION + BM25_LENGTH_NORMALIZATION * document_length / max(average_length, 1e-12)
        )
        score = 0.0
        for term in sorted(inverse_document_frequency):
            frequency = word_counts.get(term, 0)
            if frequency:
                score += (
                    inverse_document_frequency[term]
                    * frequency
                    * (BM25_TERM_SATURATION + 1.0)
                    / (frequency + BM25_TERM_SATURATION * length_factor)
                )
        return score

    pool_scores = {paper_id: bm25(counts) for paper_id, counts in pool_word_counts.items()}
    best_pool_score = max(pool_scores.values())
    if best_pool_score <= 0:
        return dict.fromkeys(all_paper_ids)
    relevance: dict[str, float | None] = {paper_id: score / best_pool_score for paper_id, score in pool_scores.items()}
    for paper_id, counts in outside_word_counts.items():
        if paper_id not in relevance:
            relevance[paper_id] = min(1.0, bm25(counts) / best_pool_score)
    return relevance
