"""Make untrusted text (titles, abstracts, model output) inert inside Markdown.

Neutralises HTML tags, links/images, Obsidian embeds ([[...]] and ![[...]]), emphasis, headings, tables, and code
spans, and collapses newlines for inline use. Control characters and the format characters that reorder or hide text
(bidirectional overrides, zero-width characters) become spaces, so `cat` of a report runs no escape sequence and a
reader sees the characters in the order they are stored. Every web address is defanged ("https[:]//", "www[.]")
whatever stands before it, and so is every e-mail address ("name[@]host"), so no Markdown viewer makes them links. A
second "%" in a row is written as a character reference, so untrusted text cannot open an Obsidian comment ("%%")
and hide what follows. External URLs are never taken from paper or model text: they are built from trusted provider
identifiers only.
"""

from __future__ import annotations

import re
import urllib.parse

from paperwatch.core.scholarly_identifiers import ARXIV_SCHEME, DOI_SCHEME, OPENALEX_SCHEME, is_canonical_identifier

MARKDOWN_SPECIAL_CHARACTERS_PATTERN = re.compile(r"([\\`*_{}\[\]()#+!|~>])")
# The ":" of "://" after any scheme character (https://, ftp://, file://): no word boundary in front, since GFM
# autolinks a scheme after "_", "*", "~" or "(" too, and laxer linkifiers after anything. Only the one character
# before the ":" is looked at, so the time is linear in the text (a scheme pattern scanned back over a long run of
# letters from every start, quadratic); "1://" is defanged too, which is harmless.
URL_SCHEME_SEPARATOR_PATTERN = re.compile(r"(?i)(?<=[a-z0-9+.-]):(?=//)")
WWW_PREFIX_PATTERN = re.compile(r"(?i)(www)\.")
# A GFM extended e-mail autolink: local part, "@", and a domain with at least one dot.
EMAIL_ADDRESS_PATTERN = re.compile(r"([A-Za-z0-9._+-])@([A-Za-z0-9_-]+\.[A-Za-z0-9_.-])")
OBSIDIAN_COMMENT_CONTINUATION_PATTERN = re.compile(r"(?<=%)%")
TRUSTED_LINK_SCHEMES = (ARXIV_SCHEME, DOI_SCHEME, OPENALEX_SCHEME)


def escape_untrusted_inline_text(untrusted_text: str | None) -> str:
    if not untrusted_text:
        return ""
    single_line_text = " ".join(replace_unprintable_characters(untrusted_text).split())
    single_line_text = defang_web_addresses(single_line_text)
    html_neutralised_text = single_line_text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    markdown_escaped_text = MARKDOWN_SPECIAL_CHARACTERS_PATTERN.sub(r"\\\1", html_neutralised_text)
    return OBSIDIAN_COMMENT_CONTINUATION_PATTERN.sub("&#37;", markdown_escaped_text)


def replace_unprintable_characters(untrusted_text: str) -> str:
    """Every character that is not printable (controls, bidirectional and zero-width format characters, line and
    paragraph separators) becomes a space, as provider text already is (providers/record_cleaning.py)."""
    return "".join(character if character.isprintable() else " " for character in untrusted_text)


def defang_web_addresses(untrusted_text: str) -> str:
    """'https://x.example' -> 'https[:]//x.example', 'www.x.example' -> 'www[.]x.example', 'a@b.example' ->
    'a[@]b.example': readable, not clickable, whatever character stands in front."""
    defanged_text = URL_SCHEME_SEPARATOR_PATTERN.sub("[:]", untrusted_text)
    defanged_text = WWW_PREFIX_PATTERN.sub(r"\1[.]", defanged_text)
    return EMAIL_ADDRESS_PATTERN.sub(r"\1[@]\2", defanged_text)


def build_trusted_source_url(provider: str, provider_paper_id: str) -> str | None:
    """Construct an external link from a canonical identifier, or return None if it is not one we trust.

    Aliases are stored normalized (paperwatch.core.scholarly_identifiers), and only canonical forms get a link.
    """
    if provider not in TRUSTED_LINK_SCHEMES or not is_canonical_identifier(provider, provider_paper_id):
        return None
    if provider == ARXIV_SCHEME:
        return f"https://arxiv.org/abs/{provider_paper_id}"
    if provider == DOI_SCHEME:
        return f"https://doi.org/{urllib.parse.quote(provider_paper_id, safe='/')}"
    return f"https://openalex.org/{provider_paper_id}"
