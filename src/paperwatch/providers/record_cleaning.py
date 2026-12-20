"""Shared helpers that turn untrusted provider fields into bounded, clean values for a CollectedPaperRecord.

Provider text (titles, abstracts, author names) is untrusted: it is bounded in length, its whitespace
and control characters are collapsed, and it is only ever stored and later escaped, never executed or used to build
a request. XML is parsed only after a first pass of the same expat parser over the whole document has found no
document type declaration and no entity declaration, whatever the encoding and wherever it stands; a document
without a DOCTYPE cannot declare entities, so the only entities left are XML's five predefined ones and numeric
character references, which do not expand.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import NoReturn
from xml.etree import ElementTree
from xml.parsers import expat

from paperwatch.core.errors import SourceInputError, SourceResponseRejected
from paperwatch.core.paper_records import RawIdentifier
from paperwatch.core.scholarly_identifiers import normalize_identifier
from paperwatch.core.text_normalization import collapse_whitespace

MAXIMUM_TITLE_CHARACTERS = 1_000
MAXIMUM_ABSTRACT_CHARACTERS = 20_000
MAXIMUM_AUTHOR_NAME_CHARACTERS = 200
MAXIMUM_AUTHORS_PER_RECORD = 100
MAXIMUM_CITATION_COUNT = 10_000_000  # far above any real count; a larger number is a provider error


def clean_provider_text(raw_value: object, maximum_characters: int) -> str | None:
    """Collapse whitespace (control characters included) and bound the length; None if nothing printable is left."""
    if not isinstance(raw_value, str):
        return None
    printable_text = "".join(character if character.isprintable() else " " for character in raw_value)
    cleaned_text = collapse_whitespace(printable_text)[:maximum_characters].strip()
    return cleaned_text or None


def read_citation_count(raw_value: object) -> int | None:
    """A provider's citation count if it is a plausible whole number; None otherwise."""
    if isinstance(raw_value, bool) or not isinstance(raw_value, int):
        return None
    return raw_value if 0 <= raw_value <= MAXIMUM_CITATION_COUNT else None


def clean_author_names(raw_author_names: Iterable[object]) -> tuple[str, ...]:
    cleaned_names = []
    for raw_author_name in raw_author_names:
        cleaned_name = clean_provider_text(raw_author_name, MAXIMUM_AUTHOR_NAME_CHARACTERS)
        if cleaned_name:
            cleaned_names.append(cleaned_name)
        if len(cleaned_names) == MAXIMUM_AUTHORS_PER_RECORD:
            break
    return tuple(cleaned_names)


def keep_valid_identifiers(candidate_identifiers: Iterable[RawIdentifier]) -> tuple[RawIdentifier, ...]:
    """Drop linked identifiers that do not normalize, so one odd link never costs the whole record."""
    valid_identifiers: list[RawIdentifier] = []
    seen_normalized_forms: set[str] = set()
    for candidate_identifier in candidate_identifiers:
        try:
            normalized_form = normalize_identifier(candidate_identifier.scheme, candidate_identifier.value)
        except SourceInputError:
            continue
        if normalized_form.scheme_and_value not in seen_normalized_forms:
            seen_normalized_forms.add(normalized_form.scheme_and_value)
            valid_identifiers.append(candidate_identifier)
    return tuple(valid_identifiers)


class _DeclarationFound(Exception):
    """Raised from inside the expat scan as soon as a document type or entity declaration starts."""


def _refuse_declaration(*_arguments: object) -> NoReturn:
    raise _DeclarationFound


def xml_declares_document_type_or_entities(body_bytes: bytes) -> bool:
    """True if the document contains a DOCTYPE or an entity declaration anywhere, in any encoding expat reads.

    The scan stops at the first declaration, before any entity can be defined, so it never expands anything. A
    document that is not well-formed returns False here and is refused by the parse that follows."""
    scanner = expat.ParserCreate()
    scanner.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
    scanner.StartDoctypeDeclHandler = _refuse_declaration
    scanner.EntityDeclHandler = _refuse_declaration
    scanner.UnparsedEntityDeclHandler = _refuse_declaration
    scanner.ExternalEntityRefHandler = _refuse_declaration
    try:
        scanner.Parse(body_bytes, True)
    except _DeclarationFound:
        return True
    except expat.ExpatError:
        return False
    return False


def parse_untrusted_xml(body_bytes: bytes, source_label: str) -> ElementTree.Element:
    """Parse a provider's XML response; refuse any DOCTYPE or entity declaration (no expansion, no external
    references), wherever it stands and however the document is encoded."""
    if xml_declares_document_type_or_entities(body_bytes):
        raise SourceResponseRejected(f"{source_label}: response declares a document type or entities; refused")
    try:
        return ElementTree.fromstring(body_bytes)  # noqa: S314  # the same expat found no DOCTYPE or ENTITY above
    except ElementTree.ParseError as parse_error:
        raise SourceResponseRejected(f"{source_label}: response is not well-formed XML ({parse_error})") from None
