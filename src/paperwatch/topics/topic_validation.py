"""The checks on every value that defines a topic, shared by the topics file and the `paperwatch topic` command.

Public search phrases and arXiv categories are the only topic terms that may leave the machine, so their shape is
checked strictly. The private question is never checked for shape: it is never sent to a paper provider, so it may
contain anything except being unreasonably long.
"""

from __future__ import annotations

import math
import re
from datetime import date

from paperwatch.core.errors import SourceInputError, TopicChangeRejected
from paperwatch.core.scholarly_identifiers import normalize_identifier
from paperwatch.core.text_normalization import collapse_whitespace

TOPIC_KEY_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
MAXIMUM_PUBLIC_QUERY_CHARACTERS = 200
ARXIV_CATEGORY_PATTERN = re.compile(r"^[a-z][a-z-]*(\.[A-Za-z][A-Za-z-]*)?$")  # cs.RO, math.OC, hep-th, q-bio.NC
ZOTERO_COLLECTION_KEY_PATTERN = re.compile(r"^[A-Z0-9]{8}$")
MAXIMUM_SEED_FILE_PATH_CHARACTERS = 400
MAXIMUM_QUESTION_CHARACTERS = 4000
MAXIMUM_CHANGE_NOTE_CHARACTERS = 500
MAXIMUM_TOPIC_PRIORITY = 100.0


def validate_topic_key(topic_key: str) -> str:
    if not isinstance(topic_key, str) or not TOPIC_KEY_PATTERN.match(topic_key):
        raise TopicChangeRejected(
            f"topic key {topic_key!r} must match {TOPIC_KEY_PATTERN.pattern}",
            operator_hint="use lower-case letters, digits, '-' and '_', starting with a letter or digit",
        )
    return topic_key


def normalize_public_phrase(topic_key: str, raw_phrase: str) -> str:
    """The phrase as it is stored and may be sent: whitespace collapsed. Rejects anything that is not one line of
    1 to MAXIMUM_PUBLIC_QUERY_CHARACTERS printable characters."""
    if (
        not isinstance(raw_phrase, str)
        or not raw_phrase.strip()
        or len(raw_phrase) > MAXIMUM_PUBLIC_QUERY_CHARACTERS
        or any(not character.isprintable() for character in raw_phrase)
    ):
        raise TopicChangeRejected(
            f"topic '{topic_key}': public query {raw_phrase!r} must be 1-{MAXIMUM_PUBLIC_QUERY_CHARACTERS} "
            "printable characters on one line"
        )
    return collapse_whitespace(raw_phrase)


def validate_arxiv_categories(topic_key: str, arxiv_categories: tuple[str, ...]) -> tuple[str, ...]:
    for arxiv_category in arxiv_categories:
        if not ARXIV_CATEGORY_PATTERN.match(arxiv_category):
            raise TopicChangeRejected(
                f"topic '{topic_key}': '{arxiv_category}' is not an arXiv category such as cs.RO or hep-th"
            )
    return _without_duplicates(arxiv_categories)


def validate_zotero_collections(topic_key: str, collection_keys: tuple[str, ...]) -> tuple[str, ...]:
    for collection_key in collection_keys:
        if not ZOTERO_COLLECTION_KEY_PATTERN.match(collection_key):
            raise TopicChangeRejected(
                f"topic '{topic_key}': '{collection_key}' is not a Zotero collection key "
                "(8 characters A-Z / 0-9, e.g. from the collection URL)"
            )
    return _without_duplicates(collection_keys)


def validate_seed_file_paths(topic_key: str, seed_file_paths: tuple[str, ...]) -> tuple[str, ...]:
    """CSL JSON seed files are read locally by the collector; the path itself never leaves the machine."""
    for seed_file_path in seed_file_paths:
        if (
            not seed_file_path.strip()
            or len(seed_file_path) > MAXIMUM_SEED_FILE_PATH_CHARACTERS
            or any(not character.isprintable() for character in seed_file_path)
        ):
            raise TopicChangeRejected(
                f"topic '{topic_key}': CSL JSON file path {seed_file_path!r} must be "
                f"1-{MAXIMUM_SEED_FILE_PATH_CHARACTERS} printable characters"
            )
    return _without_duplicates(seed_file_paths)


def validate_question(topic_key: str, question: str) -> str:
    if len(question) > MAXIMUM_QUESTION_CHARACTERS:
        raise TopicChangeRejected(f"topic '{topic_key}': the question is longer than {MAXIMUM_QUESTION_CHARACTERS}")
    return question.strip()


def validate_priority(topic_key: str, priority: float) -> float:
    if not math.isfinite(priority) or not 0 < priority <= MAXIMUM_TOPIC_PRIORITY:
        raise TopicChangeRejected(
            f"topic '{topic_key}': priority {priority} must be greater than 0 and at most {MAXIMUM_TOPIC_PRIORITY:g}",
            operator_hint="priorities are relative: 2 gives a topic twice the share of a topic with 1",
        )
    return float(priority)


def validate_expiry_date(topic_key: str, expires_on: str) -> str:
    """A calendar date YYYY-MM-DD; the topic pauses itself on the first run after that day."""
    try:
        return date.fromisoformat(expires_on).isoformat()
    except (TypeError, ValueError):
        raise TopicChangeRejected(
            f"topic '{topic_key}': expiry {expires_on!r} must be a date such as 2027-03-31"
        ) from None


def validate_change_note(change_note: str) -> str:
    change_note = collapse_whitespace(change_note)
    if len(change_note) > MAXIMUM_CHANGE_NOTE_CHARACTERS:
        raise TopicChangeRejected(f"a change note may have at most {MAXIMUM_CHANGE_NOTE_CHARACTERS} characters")
    return change_note


def _without_duplicates(values: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


EXAMPLE_PAPER_SCHEMES = ("arxiv", "doi")
MAXIMUM_EXAMPLE_PAPERS_PER_TOPIC = 200


def normalize_example_paper_identifier(topic_key: str, identifier_text: str) -> str:
    """'arxiv:2401.01234' (any version: it is dropped) or 'doi:10.1/x', in canonical, version-free form."""
    scheme, separator, value = str(identifier_text).strip().partition(":")
    scheme = scheme.strip().lower()
    if not separator or scheme not in EXAMPLE_PAPER_SCHEMES:
        raise TopicChangeRejected(
            f"topic '{topic_key}': example paper {str(identifier_text)[:80]!r} must be 'arxiv:<id>' or 'doi:<doi>'"
        )
    try:
        return normalize_identifier(scheme, value).without_version().scheme_and_value
    except SourceInputError as invalid_identifier:
        raise TopicChangeRejected(f"topic '{topic_key}': example paper: {invalid_identifier}") from None


def validate_example_papers(topic_key: str, identifier_texts: tuple[str, ...]) -> tuple[str, ...]:
    identifiers = tuple(dict.fromkeys(normalize_example_paper_identifier(topic_key, text) for text in identifier_texts))
    if len(identifiers) > MAXIMUM_EXAMPLE_PAPERS_PER_TOPIC:
        raise TopicChangeRejected(
            f"topic '{topic_key}': at most {MAXIMUM_EXAMPLE_PAPERS_PER_TOPIC} example papers per topic"
        )
    return identifiers
