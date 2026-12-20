"""When two records are one work: how much a claimed identifier is worth, and when metadata agrees.

Claims. A record's own identifiers are the ids its provider issues for it (and the one it was requested by); every
other identifier it states about the work is a claim. Title, authors and DOI of any published paper are public, so
whoever types a record's metadata can copy all three: metadata agreement cannot confirm a claim. What a claim is worth
depends on who made it (`claim_standing`):

  * CONFIRMING: the provider's own clustering of the work (OpenAlex lists a work's DOI and arXiv locations, Semantic
    Scholar its external ids). The provider, not a submitter, states that these identifiers are one work;
  * LIBRARY: the user's own library (Zotero, CSL JSON, the demo corpus): the user's statement about a paper;
  * SUBMITTER: typed by whoever submitted the record (the DOI field of an arXiv submission), and every provider not
    named above. Such a claim never joins two papers (storage/catalog.py has the rules).

Metadata agreement, where it still plays a part (whether a possible match is listed as corroborated, and so the
possible-copy rule of screening). Titles agree when they are the same apart from case, accents, punctuation and
spacing ("Jev-Style" and "JevStyle"), or when every word of the shorter title (at least
MINIMUM_WORDS_FOR_CONTAINED_TITLE words) occurs in the longer one in the same order and the shorter one has at least
MINIMUM_SHARE_OF_LONGER_TITLE of the longer one's words. Authors agree only when both sides list authors and either
the first authors have the same family name and first initial, or the lists share at least
MINIMUM_SHARED_FAMILY_NAMES family names (compared without case, accents, punctuation or spacing). One shared family
name ("Wang", "Smith") is not agreement, and a side that lists no authors agrees with nothing.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from enum import StrEnum

from paperwatch.core.scholarly_identifiers import OPENALEX_SCHEME, SEMANTIC_SCHOLAR_SCHEME
from paperwatch.core.seed_records import SEED_SOURCES
from paperwatch.core.text_normalization import build_title_match_key, extract_author_family_names

MINIMUM_WORDS_FOR_CONTAINED_TITLE = 4
MINIMUM_SHARE_OF_LONGER_TITLE = 0.6
MINIMUM_SHARED_FAMILY_NAMES = 2
DEMO_CORPUS_PROVIDER = "fixture"  # app/corpus_loading.py: the demo's invented library


class ClaimStanding(StrEnum):
    """What a claim of a record from one provider is worth (module docstring)."""

    CONFIRMING = "confirming"
    LIBRARY = "library"
    SUBMITTER = "submitter"


CONFIRMING_PROVIDERS = frozenset({OPENALEX_SCHEME, SEMANTIC_SCHOLAR_SCHEME})
LIBRARY_PROVIDERS = frozenset({*SEED_SOURCES, DEMO_CORPUS_PROVIDER})


def claim_standing(provider: str) -> ClaimStanding:
    """The standing of the claims a record of `provider` makes; SUBMITTER for every provider not known to be more."""
    if provider in CONFIRMING_PROVIDERS:
        return ClaimStanding.CONFIRMING
    if provider in LIBRARY_PROVIDERS:
        return ClaimStanding.LIBRARY
    return ClaimStanding.SUBMITTER


def _compact(text_key: str) -> str:
    return text_key.replace(" ", "")


def titles_agree(first_title: str, second_title: str) -> bool:
    """True if the two titles name the same work by the rule of the module docstring."""
    first_key, second_key = build_title_match_key(first_title), build_title_match_key(second_title)
    if not first_key or not second_key:
        return False
    if _compact(first_key) == _compact(second_key):
        return True
    shorter_words, longer_words = sorted((first_key.split(), second_key.split()), key=len)
    if len(shorter_words) < MINIMUM_WORDS_FOR_CONTAINED_TITLE:
        return False
    if len(shorter_words) < MINIMUM_SHARE_OF_LONGER_TITLE * len(longer_words):
        return False
    remaining_longer_words = iter(longer_words)
    return all(word in remaining_longer_words for word in shorter_words)  # in order: `in` consumes the iterator


def any_titles_agree(first_titles: Iterable[str], second_titles: Sequence[str]) -> bool:
    return any(titles_agree(first, second) for first in first_titles for second in second_titles)


def compact_family_names(author_names: Sequence[str]) -> frozenset[str]:
    return frozenset(_compact(family_name) for family_name in extract_author_family_names(tuple(author_names)))


def shared_family_names(first_authors: Sequence[str], second_authors: Sequence[str]) -> list[str]:
    return sorted(compact_family_names(first_authors) & compact_family_names(second_authors))


def first_author_key(author_names: Sequence[str]) -> str | None:
    """The first author's family name and first initial ('Lovelace, Ada' and 'Ada Lovelace' -> 'lovelace a'), or
    None when there is no first author or no given name to take an initial from."""
    for author_name in author_names:
        if "," in author_name:
            family_part, _, given_part = author_name.partition(",")
        else:
            name_parts = author_name.split()
            family_part, given_part = (name_parts[-1], " ".join(name_parts[:-1])) if name_parts else ("", "")
        family_key, given_key = _compact(build_title_match_key(family_part)), build_title_match_key(given_part)
        if not family_key:
            continue
        return f"{family_key} {given_key[0]}" if given_key else None
    return None


def authors_agree(first_authors: Sequence[str], second_authors: Sequence[str]) -> bool:
    """True if both sides list authors and their first authors match (family name and first initial) or the lists
    share at least MINIMUM_SHARED_FAMILY_NAMES family names. A side without authors agrees with nothing."""
    first_family_names, second_family_names = compact_family_names(first_authors), compact_family_names(second_authors)
    if not first_family_names or not second_family_names:
        return False
    if len(first_family_names & second_family_names) >= MINIMUM_SHARED_FAMILY_NAMES:
        return True
    first_key = first_author_key(first_authors)
    return first_key is not None and first_key == first_author_key(second_authors)


def metadata_agrees(
    first_titles: Sequence[str],
    first_authors: Sequence[str],
    second_titles: Sequence[str],
    second_authors: Sequence[str],
) -> bool:
    """The titles agree and the authors agree (module docstring). Never enough to confirm a submitter's claim."""
    return any_titles_agree(first_titles, second_titles) and authors_agree(first_authors, second_authors)


def pair_is_corroborated(
    first_titles: Sequence[str],
    first_authors: Sequence[str],
    second_titles: Sequence[str],
    second_authors: Sequence[str],
) -> bool:
    """Two catalogued papers are one work for the possible-copy rule: their metadata agrees."""
    return metadata_agrees(first_titles, first_authors, second_titles, second_authors)
