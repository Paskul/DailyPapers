"""The kind of a work (OpenAlex's work-type vocabulary) and its language (ISO 639 code), as providers state them.

Both are provider data, so untrusted: a value is kept only when it looks like what the vocabulary allows (a short
lowercase word with hyphens; a two- or three-letter code), otherwise it is unknown. Unknown always passes the
admission filter: the filter acts only on what a provider states.

Which providers state what:
    OpenAlex           `type` (the vocabulary itself) and `language` (ISO 639-1, else ISO 639-3)
    Semantic Scholar   `publicationTypes`, a list in its own vocabulary, mapped below; no language
    arXiv, fixtures    neither (every arXiv record is a preprint, but arXiv does not say it per record)

When two providers state different values for one paper, the more authoritative provider's value is kept
(WORK_KIND_PROVIDER_PRECEDENCE: OpenAlex before Semantic Scholar before anything else). An equally or less
authoritative provider never overwrites a known value; it only fills an unknown one.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

WORK_TYPE_PATTERN = re.compile(r"^[a-z][a-z0-9-]{0,39}$")
LANGUAGE_CODE_PATTERN = re.compile(r"^[a-z]{2,3}$")

# Higher wins. A provider not listed ranks 0.
WORK_KIND_PROVIDER_PRECEDENCE = {"openalex": 2, "semanticscholar": 1}

# OpenAlex work types (https://help.openalex.org/data/work-types/, read 2026-12-18) that are not a readable research
# text: data, code, framing records, reviews of one other work, corrections, notices, standards, opinion pieces and
# replies, encyclopedia entries, and the catch-all `other` (news, obituaries, whole issues). `grant` and `libguides`
# are earlier OpenAlex types, kept so older records are judged the same way.
DEFAULT_EXCLUDED_WORK_TYPES = (
    "dataset",
    "software",
    "paratext",
    "peer-review",
    "erratum",
    "retraction",
    "supplementary-materials",
    "standard",
    "editorial",
    "letter",
    "book-review",
    "reference-entry",
    "other",
    "grant",
    "libguides",
)
DEFAULT_LANGUAGES = ("en",)

# Semantic Scholar publicationTypes -> OpenAlex work types.
SEMANTIC_SCHOLAR_TYPE_MAP = {
    "JournalArticle": "article",
    "Review": "review",
    "MetaAnalysis": "review",
    "Conference": "conference-paper",
    "CaseReport": "article",
    "ClinicalTrial": "article",
    "Study": "article",
    "Book": "book",
    "BookSection": "book-chapter",
    "Dataset": "dataset",
    "Editorial": "editorial",
    "LettersAndComments": "letter",
    "News": "other",
}
# When Semantic Scholar lists several types, the most paper-like one is kept, so a journal article that is also
# tagged as an editorial is not taken for an editorial.
SEMANTIC_SCHOLAR_TYPE_PREFERENCE = ("article", "review", "conference-paper", "book-chapter", "book")


def normalize_work_type(raw_value: object) -> str | None:
    if not isinstance(raw_value, str):
        return None
    value = raw_value.strip().lower()
    return value if WORK_TYPE_PATTERN.match(value) else None


def normalize_language(raw_value: object) -> str | None:
    if not isinstance(raw_value, str):
        return None
    value = raw_value.strip().lower()
    return value if LANGUAGE_CODE_PATTERN.match(value) else None


def work_type_from_semantic_scholar(raw_types: object) -> str | None:
    if not isinstance(raw_types, list):
        return None
    mapped = [
        SEMANTIC_SCHOLAR_TYPE_MAP[raw] for raw in raw_types if isinstance(raw, str) and raw in SEMANTIC_SCHOLAR_TYPE_MAP
    ]
    if not mapped:
        return None
    for preferred in SEMANTIC_SCHOLAR_TYPE_PREFERENCE:
        if preferred in mapped:
            return preferred
    return mapped[0]


def provider_precedence(provider: str | None) -> int:
    return WORK_KIND_PROVIDER_PRECEDENCE.get(provider or "", 0)


def normalized_settings_list(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(value.strip().lower() for value in values))
