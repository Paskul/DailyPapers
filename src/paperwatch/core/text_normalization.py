"""Small, dependency-free text normalizers shared by the catalog, review inputs, and screening.

Kept in `core` so that low-level modules (paper identity in `storage`) can use them without importing higher layers.
"""

from __future__ import annotations

import re
import unicodedata

NON_ALPHANUMERIC_RUN_PATTERN = re.compile(r"[^0-9a-z]+")
TITLE_WORD_SHARE_FOR_MATCH = 0.8
MINIMUM_TITLE_WORDS_FOR_WORD_SHARE = 3
CONTENT_WORD_PATTERN = re.compile(r"[a-z][a-z-]{3,}")
STOPWORDS = frozenset(
    [
        "about",
        "above",
        "after",
        "again",
        "against",
        "also",
        "among",
        "and",
        "another",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "cannot",
        "could",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "either",
        "every",
        "from",
        "further",
        "have",
        "having",
        "here",
        "into",
        "itself",
        "just",
        "more",
        "most",
        "much",
        "must",
        "only",
        "other",
        "over",
        "same",
        "should",
        "since",
        "some",
        "such",
        "than",
        "that",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "under",
        "until",
        "upon",
        "very",
        "were",
        "what",
        "when",
        "where",
        "whether",
        "which",
        "while",
        "with",
        "within",
        "without",
        "would",
        "your",
        "paper",
        "authors",
        "results",
        "result",
        "show",
        "shows",
        "shown",
        "study",
        "studies",
        "propose",
        "proposed",
        "approach",
        "method",
        "methods",
        "using",
        "used",
        "based",
        "insufficient",
        "evidence",
    ]
)


def collapse_whitespace(text: str) -> str:
    """Unicode NFC, then every whitespace run becomes one space; leading/trailing whitespace is removed."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def build_title_match_key(title: str) -> str:
    """Accent-free, case-folded, punctuation-free title. Equal keys mark a POSSIBLE duplicate, never a merge."""
    decomposed_title = unicodedata.normalize("NFKD", title)
    accent_free_title = "".join(character for character in decomposed_title if not unicodedata.combining(character))
    return NON_ALPHANUMERIC_RUN_PATTERN.sub(" ", accent_free_title.casefold()).strip()


def extract_author_family_names(author_names: list[str] | tuple[str, ...]) -> frozenset[str]:
    """Best-effort family names: 'Lovelace, Ada' -> 'lovelace'; 'Ada Lovelace' -> 'lovelace'. For overlap checks."""
    family_names: set[str] = set()
    for author_name in author_names:
        family_part = author_name.split(",")[0] if "," in author_name else (author_name.split() or [""])[-1]
        family_key = build_title_match_key(family_part)
        if family_key:
            family_names.add(family_key)
    return frozenset(family_names)


def provider_title_matches_entry(provider_title: str, entry_text: str) -> bool:
    """True if the provider record's title is recognizably the cited entry: its whole title key occurs in the entry,
    or (for titles of 3+ words) at least TITLE_WORD_SHARE_FOR_MATCH of its words do."""
    title_key = build_title_match_key(provider_title)
    entry_key = build_title_match_key(entry_text)
    if not title_key:
        return False
    if f" {title_key} " in f" {entry_key} ":
        return True
    title_words = title_key.split()
    if len(title_words) < MINIMUM_TITLE_WORDS_FOR_WORD_SHARE:
        return False
    entry_words = set(entry_key.split())
    return sum(word in entry_words for word in title_words) / len(title_words) >= TITLE_WORD_SHARE_FOR_MATCH


def content_words(text: str) -> set[str]:
    """Lower-case content words (4+ letters, no stopwords, a plural "s" dropped) for word-overlap tests."""
    words = set()
    for word in CONTENT_WORD_PATTERN.findall(text.lower()):
        if word in STOPWORDS:
            continue
        words.add(word[:-1] if word.endswith("s") and not word.endswith("ss") else word)
    return words


def build_screening_document_text(title: str, abstract: str | None) -> str:
    """The text a paper or seed is embedded and phrase-matched on: "title. abstract", or the title alone."""
    title_text = collapse_whitespace(title or "")
    abstract_text = collapse_whitespace(abstract or "")
    return f"{title_text}. {abstract_text}" if abstract_text else title_text
