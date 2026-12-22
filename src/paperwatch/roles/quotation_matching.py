"""When a quotation counts as the passage's own words.

A model writes the quotation and a PDF extractor wrote the passage, so a faithful copy may differ in spacing,
hyphenation and the codes of its signs. The two are compared by their letters, their digits and the signs that can
change what a sentence says:

  * Ignored: case, accents, spacing, quotation marks, parentheses and ordinary punctuation, hyphens and dashes that
    do not stand before a number, table bars, markup and footnote marks. "94.2±0.3%" quotes "94.2 ± 0.3%", "f(x)"
    quotes "f (x)", and "well-known monitor" quotes "wellknown moni- tor".
  * The same sign in another code or spelling: ligatures, "×" and "x", "≤" and "<=", "10⁶" and "10^6", every kind of
    dash, ".05" and "0.05", and a thousands separator ("10,000", "10, 000", "10 000", "10000").
  * Compared: a decimal point between digits ("9.42" is not "94.2"), a minus or range dash before a number, the gap
    between two numbers ("3 7" is not "37"), square brackets, and every sign not named above (%, ±, <, =, ^, /, ...).
  * A citation mark ("[12]", "[3, 5-7]") may be left out: every one, or none. Brackets that hold anything but whole
    numbers from 1 up ("[0.1, 0.9]"), or that the sentence needs ("in [1, 10]", "= [2, 5]", "x[3]"), may not.
  * A superscript the extraction flattened may be restored: "10^6" quotes "106". Never the reverse: "106" does not
    quote "10^6".
  * A quotation holds whole words and whole numbers: "able to" does not quote "unable to", "linear" does not quote
    "non-linear", "4.2%" does not quote "94.2%", and "3.2 points" does not quote "−3.2 points".
"""

from __future__ import annotations

import re
import unicodedata
from functools import cached_property

# Two marks put into the compared text. Neither can come from the texts: both count as whitespace there.
GAP_BETWEEN_NUMBERS = "\x1f"  # compared: two numbers stand here, not one
POSSIBLE_THOUSANDS_GAP = "\x1e"  # ignored: "1, 281" is a list, or 1,281 as pdftotext prints LaTeX's $1,281$

SLASH_THROUGH_A_SIGN = "\u0338"  # "≠" is "=" with this mark; the only combining mark that changes a meaning
SAME_SIGN = str.maketrans(
    {
        **dict.fromkeys((chr(code) for code in range(0x300, 0x370) if chr(code) != SLASH_THROUGH_A_SIGN), ""),
        **dict.fromkeys('‘’‚‛“”„‟′"`', "'"),
        **dict.fromkeys("‐‑−", "-"),  # hyphens and the minus sign
        **dict.fromkeys("‒—―", "–"),  # the longer dashes, which do not join two words into one
        **dict.fromkeys("×✕⨯", "x"),
        **dict.fromkeys("≤⩽≦", "<="),
        **dict.fromkeys("≥⩾≧", ">="),
        **dict.fromkeys("·⋅", "."),  # "0·05"; between words it is ignored like a full stop
        **dict.fromkeys("∗⋆", "*"),
        **dict.fromkeys("ˆˇ", ""),  # accents the extraction prints beside their letter, as NFKD does not split them
        "∼": "~",
        "⁄": "/",  # NFKD writes "½" with it
        "ı": "i",  # pdftotext prints "naïve" as "na¨ıve"
        "\u00ad": "",  # soft hyphen
    }
)
SUPERSCRIPT_PATTERN = re.compile("[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+")
SLASH_BEFORE_ITS_SIGN_PATTERN = re.compile(SLASH_THROUGH_A_SIGN + r"\s?([=∈])")  # pdftotext prints "≠" as "̸="
LEADING_POINT_PATTERN = re.compile(r"(?<![\w.])\.(?=\d)")
# What may separate thousands: one to three digits before it (no decimals), exactly three after it.
THOUSANDS_SEPARATOR_PATTERN = re.compile(r"(?<=\d)(?<![\d.]\d{3})(?<!\.\d)(?<!\.\d\d)(?:, |,| )(?=\d{3}(?!\d))")
POINT_OUTSIDE_A_DECIMAL_PATTERN = re.compile(r"(?<!\d)\.|\.(?!\d)")
DASH_BEFORE_A_NUMBER_PATTERN = re.compile(r"[-–](?=\s?\d)")
IGNORED_SIGNS = " ,;:?'(){}|_*$\\•†‡¶-–"
SIGNS_BETWEEN_NUMBERS_PATTERN = re.compile(r"(?<=\d)[" + re.escape(IGNORED_SIGNS) + r"]+(?=\d)")
WITHOUT_IGNORED_SIGNS = str.maketrans("", "", IGNORED_SIGNS + POSSIBLE_THOUSANDS_GAP)

# "[12]", "[3, 14]", "[5-7]". Not after a number ("12 [10-15]" is a range of values), a one-letter name ("x[3]"), or a
# word or sign that needs what follows ("in the range [1, 10]").
CITATION_MARK_PATTERN = re.compile(
    r"(?<!\d)(?<!\d )(?<!\b\w)(?<![=∈<>])(?<![=∈<>] )"
    r"(?<!\bin )(?<!\bof )(?<!\bby )(?<!\bto )(?<!\bfrom )(?<!\bover )(?<!\brange )(?<!\bbetween )(?<!\binterval )"
    r"\[\s?[1-9]\d{0,3}(?:\s?[,;–-]\s?[1-9]\d{0,3})*\s?\]"
)

# What stands before the first or after the last compared sign when it lies inside a word or a number. A letter next
# to a digit is not inside a word: the extraction glues footnote numbers to words ("accuracy2").
WORD_GOES_ON_BEFORE_PATTERN = re.compile(r"[^\W\d_]-?$")
WORD_GOES_ON_AFTER_PATTERN = re.compile(r"-?[^\W\d_]")
NUMBER_GOES_ON_BEFORE_PATTERN = re.compile(r"(?:\d\.?|[\u2212^])$")
NUMBER_GOES_ON_AFTER_PATTERN = re.compile(r"\d|\.\d|\u2212\d|\^")


def quotation_occurs_in(quotation: str, passage_text: str) -> bool:
    """True if `quotation` is one unbroken stretch of the passage (see the module doc for what may differ)."""
    return QuotableText(passage_text).holds(quotation)


class QuotableText:
    """A text to look for quotations in, prepared once: a whole paper can be asked about many of them."""

    def __init__(self, text: str) -> None:
        compared_text = _comparable_text(text)
        forms = {compared_text, CITATION_MARK_PATTERN.sub(" ", compared_text)}
        self._forms = [_ComparedForm(_mark_numbers(form)) for form in forms]

    def holds(self, quotation: str) -> bool:
        """True if `quotation` is one unbroken stretch of the text (see the module doc for what may differ)."""
        quoted_text = _comparable_text(quotation)
        quoted_forms = [_mark_numbers(form) for form in {quoted_text, quoted_text.replace("^", "")}]
        return any(form.holds_as_whole_words(quoted_form) for form in self._forms for quoted_form in quoted_forms)


class _ComparedForm:
    """One comparable form of a text, and where in it each compared sign stands."""

    def __init__(self, marked_text: str) -> None:
        self._text = marked_text
        self._signs = marked_text.translate(WITHOUT_IGNORED_SIGNS)

    @cached_property
    def _positions(self) -> list[int]:
        return [position for position, sign in enumerate(self._text) if ord(sign) not in WITHOUT_IGNORED_SIGNS]

    def holds_as_whole_words(self, quoted_text: str) -> bool:
        quoted_signs = quoted_text.translate(WITHOUT_IGNORED_SIGNS)
        found_at = self._signs.find(quoted_signs) if quoted_signs else -1
        while found_at != -1:
            first, last = self._positions[found_at], self._positions[found_at + len(quoted_signs) - 1]
            if not _cuts_a_word_or_number(self._text, first, last):
                return True
            found_at = self._signs.find(quoted_signs, found_at + 1)
        return False


def count_quoted_words(quotation: str) -> int:
    """The words of `quotation` that are compared: "( ) ," holds none."""
    return sum(bool(word.translate(WITHOUT_IGNORED_SIGNS)) for word in quotation.split())


def _comparable_text(text: str) -> str:
    """`text` with every sign in one code, lower case, single spaces; nothing the comparison ignores is gone yet."""
    text = SUPERSCRIPT_PATTERN.sub(lambda superscript: "^" + superscript.group(), text)
    text = unicodedata.normalize("NFKD", text).translate(SAME_SIGN).casefold()
    text = " ".join(text.split()).replace("!=", "=" + SLASH_THROUGH_A_SIGN)
    return SLASH_BEFORE_ITS_SIGN_PATTERN.sub(r"\1" + SLASH_THROUGH_A_SIGN, text)


def _mark_numbers(text: str) -> str:
    """A comparable text whose numbers read alike: thousands joined, decimal points and the dashes before numbers told
    from ordinary punctuation, and the gap between two numbers marked."""
    text = LEADING_POINT_PATTERN.sub("0.", text)
    text = THOUSANDS_SEPARATOR_PATTERN.sub(_join_thousands, text)
    text = POINT_OUTSIDE_A_DECIMAL_PATTERN.sub(",", text)
    text = DASH_BEFORE_A_NUMBER_PATTERN.sub("\u2212", text)
    return SIGNS_BETWEEN_NUMBERS_PATTERN.sub(lambda signs: signs.group() + GAP_BETWEEN_NUMBERS, text)


def _join_thousands(separator: re.Match[str]) -> str:
    """Nothing where the digits are one number for certain (a comma without a space, a group that starts with 0)."""
    is_certain = separator.group() == "," or separator.string[separator.end()] == "0"
    return "" if is_certain else POSSIBLE_THOUSANDS_GAP


def _cuts_a_word_or_number(text: str, first: int, last: int) -> bool:
    """True if the stretch of `text` from `first` to `last` begins or ends inside a word, a hyphenated word or a
    number, or leaves out the minus of its first number."""
    before, after = text[max(0, first - 2) : first], text[last + 1 : last + 3]
    return bool(
        (text[first].isalpha() and WORD_GOES_ON_BEFORE_PATTERN.search(before))
        or (text[first].isdigit() and NUMBER_GOES_ON_BEFORE_PATTERN.search(before))
        or (text[last].isalpha() and WORD_GOES_ON_AFTER_PATTERN.match(after))
        or (text[last].isdigit() and NUMBER_GOES_ON_AFTER_PATTERN.match(after))
    )
