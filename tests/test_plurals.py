"""Counts are printed with real plurals."""

from __future__ import annotations

import pytest

from paperwatch.core.plurals import count_noun, plural_of


@pytest.mark.parametrize(
    ("noun", "plural"),
    [("paper", "papers"), ("query", "queries"), ("category", "categories"), ("day", "days"), ("batch", "batches")],
)
def test_regular_plurals(noun, plural):
    assert plural_of(noun) == plural


def test_one_is_singular_and_every_other_count_is_plural():
    assert count_noun(1, "paper") == "1 paper"
    assert count_noun(0, "paper") == "0 papers"
    assert count_noun(2, "query") == "2 queries"
    assert count_noun(2, "index", "indices") == "2 indices"
