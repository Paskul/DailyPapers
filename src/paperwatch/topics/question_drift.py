"""A cheap lexical measure of whether an edited question still describes the same interest.

When an edit keeps little of the old question's content words, the edit probably describes a different interest,
and `paperwatch topic replace` (a new topic, with nothing of the old one's ratings and scores) fits better than an
edit (which re-assesses the old topic's papers against the new question). This is advice for the operator, never a
refusal.
"""

from __future__ import annotations

from paperwatch.core.text_normalization import content_words

# Below this share of shared content words (Jaccard), the two questions read like different interests.
DIFFERENT_INTEREST_WORD_OVERLAP = 0.25
# Questions this short say too little to compare.
MINIMUM_CONTENT_WORDS_TO_COMPARE = 3


def content_word_overlap(old_question: str, new_question: str) -> float:
    """Jaccard overlap of the two questions' content words (1.0 when both have none)."""
    old_words, new_words = content_words(old_question), content_words(new_question)
    if not old_words and not new_words:
        return 1.0
    return len(old_words & new_words) / len(old_words | new_words)


def reads_like_a_different_interest(old_question: str, new_question: str) -> bool:
    if (
        len(content_words(old_question)) < MINIMUM_CONTENT_WORDS_TO_COMPARE
        or len(content_words(new_question)) < MINIMUM_CONTENT_WORDS_TO_COMPARE
    ):
        return False
    return content_word_overlap(old_question, new_question) < DIFFERENT_INTEREST_WORD_OVERLAP
