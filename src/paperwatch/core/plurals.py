"""Counts with their nouns in correct English ("1 paper", "2 papers", "1 query", "3 queries"), for every line a user
reads, so that no output says "paper(s)"."""

from __future__ import annotations

_VOWELS = "aeiou"


def plural_of(noun: str) -> str:
    """The regular English plural of `noun` (a lower-case common noun): query -> queries, batch -> batches, day ->
    days. Irregular nouns are given to `count_noun` as an explicit plural."""
    if noun.endswith("y") and len(noun) > 1 and noun[-2] not in _VOWELS:
        return noun[:-1] + "ies"
    if noun.endswith(("s", "x", "z", "ch", "sh")):
        return noun + "es"
    return noun + "s"


def choose_by_count(count: int, singular_form: str, plural_form: str) -> str:
    """The form of a verb or pronoun that agrees with `count`: `choose_by_count(2, "waits", "wait")` is "wait"."""
    return singular_form if count == 1 else plural_form


def count_noun(count: int, singular: str, plural: str | None = None) -> str:
    """`count` and its noun: `count_noun(1, "paper")` is "1 paper", `count_noun(0, "category", "categories")` is
    "0 categories"."""
    return f"{count} {singular if count == 1 else plural or plural_of(singular)}"
