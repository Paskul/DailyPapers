"""The numbers a text states, however it writes them. Claims and passages are read by the same rules; evidence_checks
decides which number of a passage backs which number of a claim.

  * A number is read whole: "3.5x", "1.5B" and "12.5ms" are 3.5, 1.5 and 12.5, never their integer part. A range states
    both its ends ("3-5x", "7B-13B"), a size each of its sides ("224x224").
  * Spelling does not matter: ".05" is 0.05; "10,000", "10 000" and "10, 000" (how pdftotext prints LaTeX's $10,000$)
    are 10000; "1 × 10−4", "10^-4", "10^{-4}", "10⁻⁴", "1e-4" and "1e − 4" are 0.0001.
  * Some digits can be read in two ways: "1, 281" (a list, or one number), "10-12" and "10 −4" (two numbers, or a
    power of ten). Both readings are given, the less plain one marked (`is_certain` is False).
  * pdftotext loses superscripts: 10^6 becomes "106", 3 × 10^5 becomes "3 × 105". That power is a second reading of
    such digits, marked as a restored one (`superscript_is_lost`).
  * A label names a thing and states no value: a whole number of up to three digits directly after a label word, with
    no sign, unit or percent sign. REFERENCE_WORDS point into the paper ("Table 3", "Eq. (4)", "page 7", and "Section
    3.1" with its numbering), and so does a citation mark ("[27]"). NUMBERED_THING_WORDS name one of several things
    ("Case 3", "step 2") but may as well stand before a value ("noise level 0.1"): such a number carries the thing it
    may name ("level 5") as a label key.
  * Not numbers, because they name a thing: digits glued to a word ("Qwen3", "v2", "GPT-6", "Llama-3", "COVID-19",
    "top-5", "3D", "2nd"), the exponent of a variable or unit ("n2", "n²", "n^2", "s^{-1}"), a whole number with a unit
    glued after a hyphenated name ("Qwen2.5-7B"), and version strings ("1.2.3").

A number is read only within bounds (at most 40 characters of digits; an exponent of at most three digits and 400 in
size), so reading costs little time and memory whatever a paper or an answer writes. A number outside them is
unreadable (`is_unreadable_number`).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass, replace
from decimal import Context, Decimal, InvalidOperation
from enum import StrEnum

# A number is read only within these bounds, so reading it costs little time and memory whatever the text says: at
# most MAXIMUM_NUMBER_DIGIT_CHARACTERS characters of digits (separators and the point included) and an exponent of at
# most MAXIMUM_EXPONENT_DIGITS digits and MAXIMUM_EXPONENT in size. A token outside them is an unreadable number: it
# backs nothing, and a claim that states one fails the check.
MAXIMUM_NUMBER_DIGIT_CHARACTERS = 40
MAXIMUM_EXPONENT_DIGITS = 3
MAXIMUM_EXPONENT = 400
UNREADABLE_NUMBER_SHOWN_CHARACTERS = 24
UNREADABLE_NUMBER_MARKER = "…"  # ends the key of an unreadable number; no readable key contains it
# Exact for every readable number: 40 significant digits, rescaled by 100, stay far inside these limits.
NUMBER_ARITHMETIC = Context(prec=60, Emax=1000, Emin=-1000, traps=[InvalidOperation])

# Where a number may start: not glued to a word before it ("Qwen3" and "x2" are names).
NUMBER_START_PATTERN = re.compile(r"(?<![\w.])(?=[-+−]?\.?\d)")
# Thousands: a comma, thin space, narrow no-break space or no-break space before three digits. With an ordinary space
# the digits are one number for certain only when the group starts with 0, as no number does ("10, 000", "10 000").
DIGIT_GROUP_SEPARATORS = ",\u2009\u202f\u00a0"
# The digits are read in one piece (an atomic group), so a unit glued after them cannot make the pattern fall back to
# the integer part of a decimal. Letters glued after the digits are captured as the unit; whether the token is then a
# number or a name is decided by `_read_plain_number`. "1e − 4" is how pdftotext prints LaTeX's $1e-4$.
NUMBER_PATTERN = re.compile(
    r"(?P<sign>[-+−])?"
    r"(?>(?P<digits>\d+(?:(?:[" + DIGIT_GROUP_SEPARATORS + r"]|,? (?=0))\d{3}(?!\d))*(?:\.\d+)?|\.\d+)"
    r"(?P<exponent>[eE](?:\s?[-+−]\s?)?\d+)?)"
    r"(?P<unit>[^\W\d_]+|×)?"
    r"(?![\w])(?!\.\d)"
)
# "1, 281" and "12 810" as one number. It may be a list or a row of cells instead, so no other number may stand next to
# it, and with a space alone a word must follow ("12 810 documents").
POSSIBLE_THOUSANDS_PATTERN = re.compile(
    r"[1-9]\d{0,2}(?:(?:, \d{3}(?!\d))+(?!,?(?: and| or| to)? ?\d)|(?: \d{3}(?!\d))+(?= [a-z]))(?!\.\d)"
)
SIZE_PATTERN = re.compile(r"[1-9]\d{0,4}(?:[xX][1-9]\d{0,4})+(?![\w])(?!\.\d)")  # "224x224"
# A power of ten: `raised` keeps its exponent marked ("10^-4", "10^{-4}", "10**6"), as `superscript` does ("10⁻⁴"); in
# plain text it came down ("10−4", "10 −4") and, without a minus, joined the 10 (`lost`: "106", "10 6").
POWER_OF_TEN_PATTERN = re.compile(
    r"(?P<sign>[-+−])?"
    r"(?:(?P<mantissa>\d{1,20}(?:\.\d{1,20})?|\.\d{1,20})\s?(?:[x×·⋅∙*∗]|\\times|\\cdot)\s?)?10(?:"
    r"\s?(?:\^|\*\*)\s?[{(]?\s?(?P<raised>[-+−–]?\s?(?>\d+))(?!\.\d)[})]?"
    r"|(?P<superscript>[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)"
    r"|(?P<lowered>\s?(?P<dash>[-−–])\s?[1-9]\d{0,2})(?![\w])(?!\.\d)"
    r"|(?P<lost>\s?[1-9]\d?)(?![\w×])(?![.,]\d)(?!\s?[x×%])"
    r")"
)
MANTISSA_BEFORE_PATTERN = re.compile(r"\d\s?[x×·⋅∙*∗]\s?$")
# Hyphens between more than two numbers are no minus signs: "80-10-10", "10-4-2021".
HYPHEN_AND_NUMBER_PATTERN = re.compile(r"-\d")
NUMBER_AND_HYPHEN_PATTERN = re.compile(r"\d-$")
# "10-12" may be a range; an exponent up to 10 cannot be one ("10-4" would run downwards).
LARGEST_EXPONENT_THAT_IS_NO_RANGE = 10
MULTIPLIER_EXPONENTS = frozenset(["3", "6", "9", "12"])  # thousand, million, billion, trillion
SMALLEST_EXPONENT_OF_A_POWER_KEY = 2  # "10^1" and "10^-4" are compared by their value alone
POWER_KEY_PATTERN = re.compile(r"(?P<sign>[-+]?)(?:(?P<mantissa>[\d.]+)×)?10\^(?P<exponent>\d+)(?P<percent>%?)")
# Units that may be glued to a whole number without making it a name ("7B", "100k", "40ms", "3x"); any other letters
# glued to a whole number name a thing ("3D", "2nd", "5G"). After a decimal any letters are a unit ("2.5d").
UNITS_AFTER_A_WHOLE_NUMBER = frozenset(
    [
        "x",
        "×",
        "k",
        "m",
        "b",
        "bn",
        "t",
        "ms",
        "s",
        "sec",
        "us",
        "µs",
        "μs",
        "ns",
        "h",
        "hr",
        "hrs",
        "min",
        "mins",
        "gb",
        "mb",
        "kb",
        "tb",
        "gib",
        "mib",
        "hz",
        "khz",
        "mhz",
        "ghz",
        "w",
        "kw",
        "kwh",
        "wh",
        "mah",
        "v",
        "mv",
        "pp",
        "db",
        "mm",
        "cm",
        "km",
        "kg",
        "px",
        "fps",
    ]
)
PERCENT_UNITS = frozenset({"pp"})
# A percentage marker written after the number: "45%", "45 %", "45 percent", "3.2 percentage points", "3.2 pp".
PERCENT_AFTER_NUMBER_PATTERN = re.compile(r"(?i)\s?(?:%|percent\b|per cent\b|percentage points?\b|pp\b|p\.p\.)")
# What a hyphen joins a number to. After a word it is part of a name: "GPT-6", "top-5"; so is a size after a name that
# holds digits itself: "Qwen2.5-7B", "Llama-3-8B". After a number, with or without a unit, it is the end of a range:
# "3-5x", "7B-13B".
HYPHENS = "-‐‑"
NAME_BEFORE_HYPHEN_PATTERN = re.compile(r"(?<![\w.-])[^\W\d_][\w.-]{0,40}[-‐‑]$")
NUMBER_BEFORE_HYPHEN_PATTERN = re.compile(r"(?<![\w.-])\d{1,20}(?:\.\d{1,20})?(?P<unit>[^\W\d_]{1,3})[-‐‑]$")
HYPHENATED_WORD_LOOKBACK_CHARACTERS = 45
EXPONENT_OF_A_NAME_PATTERN = re.compile(r"[^\W\d_]\^\{?[-+−]?$")  # before the 2 of "n^2" and the 1 of "s^{-1}"

# Words that make the number directly after them a label, singular and plural. Words that name what a value counts
# ("tasks", "settings", "conditions") are not here: "tasks 99.7%" states a value.
REFERENCE_WORDS = {  # they point into the paper
    "table": "tables",
    "tab.": "tabs.",
    "figure": "figures",
    "fig.": "figs.",
    "section": "sections",
    "sec.": "secs.",
    "§": "§§",
    "equation": "equations",
    "eq.": "eqs.",
    "eqn.": "eqns.",
    "theorem": "theorems",
    "lemma": "lemmas",
    "corollary": "corollaries",
    "definition": "definitions",
    "proposition": "propositions",
    "appendix": "appendices",
    "algorithm": "algorithms",
    "alg.": "algs.",
    "chapter": "chapters",
    "line": "lines",
    "page": "pages",
    "p.": "pp.",
    "reference": "references",
    "ref.": "refs.",
}
NUMBERED_THING_WORDS = {  # they name one of several things, but may as well stand before a value
    "case": "cases",
    "criterion": "criteria",
    "experiment": "experiments",
    "exp.": "exps.",
    "hypothesis": "hypotheses",
    "level": "levels",
    "phase": "phases",
    "question": "questions",
    "requirement": "requirements",
    "round": "rounds",
    "rule": "rules",
    "scenario": "scenarios",
    "stage": "stages",
    "step": "steps",
    "tier": "tiers",
    "variant": "variants",
}
LABEL_NUMBER_PATTERN = re.compile(r"\d{1,3}")
NUMBERING_PATTERN = re.compile(r"\d{1,3}|[1-9]\d?\.[1-9]\d?")  # "Section 3.1", "Theorem 2.10"; never "0.9"
REFERENCE_WORDS_WITHOUT_NUMBERING = frozenset(["line", "page", "p.", "reference", "ref."])  # whole numbers only
# The word directly before a number ("level 5", "Eq. (4)"), whether an "of" stands between ("a level of 0.05"), and the
# word before that.
WORDS_BEFORE_NUMBER_PATTERN = re.compile(
    r"(?:\b(?P<before>\w+)\s)?(?<![\w.])(?P<word>[^\W\d_]{1,12}\.?|§§?)(?P<of>\s(?:of|=))?\s{0,2}\(?$"
)
LABEL_WORD_LOOKBACK_CHARACTERS = 40  # longer than two such words with their spaces
# After these a singular word may be complete, and the number that follows a count: "in this case 3 robots".
WORDS_THAT_COMPLETE_A_THING = frozenset(
    [
        "any",
        "average",
        "best",
        "each",
        "every",
        "final",
        "first",
        "last",
        "next",
        "one",
        "other",
        "our",
        "per",
        "previous",
        "same",
        "second",
        "single",
        "that",
        "their",
        "third",
        "this",
        "worst",
    ]
)
UNIT_WORD_AFTER_NUMBER_PATTERN = re.compile(
    r"(?i)\s(?:" + "|".join(sorted(unit for unit in UNITS_AFTER_A_WHOLE_NUMBER if len(unit) > 1)) + r"|x|×)(?!\w)"
)
# What leads from one number of a list of labels to the next: "levels 1, 2 and 5", "Tables 2-4", "cases 1 to 5".
LABEL_LIST_GOES_ON_PATTERN = re.compile(
    r"\)?\s?(?:,|(?:,\s?)?(?:and|or|&)|(?P<range>to|through|[-–—−]))\s?\(?(?=\d)", re.IGNORECASE
)
LONGEST_LABEL_RANGE = 50
CITATION_MARK_PATTERN = re.compile(r"\[[1-9]\d{0,2}\]")
# Number words a passage may use for a small count the model writes in digits ("three baselines" backs "3
# baselines"). Only counts: no "half", "twice", "hundred", whose value depends on what they modify.
NUMBER_WORD_VALUES = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
    "single": 1,
}
# A number word stated as a count: not glued to a word or hyphen on either side ("zero-shot", "twenty-one").
NUMBER_WORD_PATTERN = re.compile(r"(?i)(?<![\w-])(" + "|".join(NUMBER_WORD_VALUES) + r")(?![\w-])")
PERCENT_SCALE = Decimal(100)
PERCENT_SUFFIX = "%"  # how a number stated as a percentage is written in a normalized number


@dataclass(frozen=True)
class StatedNumber:
    """One number as a text states it: where, its normalized value with the sign as written ('-3', '0.05'), and how
    it is written."""

    start: int
    end: int
    value_text: str
    is_percentage: bool = False
    written_with_a_point: bool = False  # "0.87", ".5", "1.0": a fraction may back a percentage
    power_text: str = ""  # "10^6", "-3×10^5": written as a power of ten, the exponent 2 or more
    superscript_is_lost: bool = False  # "106" read as 10^6
    is_certain: bool = True  # False: a second reading of the text, which a passage backs and a claim does not state
    is_label: bool = False  # "Table 1", "Section 3.2", "step 2": names a thing, states no value
    label_keys: tuple[str, ...] = ()  # "level 5": the numbered things it names or may name, its own last
    label_word: str = ""  # "level" in "level 5" and in "noise level 0.1": this text numbers its levels

    @property
    def key(self) -> str:
        """The normalized number a claim must back: '92.4%' for a percentage, '0.924' otherwise, '10^6' for a power,
        'step 500' for a label that needs evidence."""
        if self.is_label and self.label_keys:
            return self.label_keys[-1]
        return (self.power_text or self.value_text) + (PERCENT_SUFFIX if self.is_percentage else "")

    @property
    def is_checked_as_label_only(self) -> bool:
        """A reference, or a label of one digit: it needs no evidence, but a passage may contradict the second."""
        return self.is_label and (not self.label_keys or len(self.value_text) == 1)


@dataclass(frozen=True)
class _LabelWord:
    singular: str
    is_plural: bool
    is_reference: bool


class _Link(StrEnum):
    """How a number follows a label word."""

    LABEL = "level 5"
    VALUE = "a level of 5"
    UNCLEAR = "in this case 3 robots"  # it may have nothing to do with the word


@dataclass(frozen=True)
class _LabelList:
    """A list of labels that goes on after a number: "levels 1, 2 and 5", "Tables 2-4"."""

    word: _LabelWord
    next_start: int  # where its next number stands
    range_start: int | None  # "levels 1 to 5": the number the range starts with


CITATION_MARK = _LabelWord("[", is_plural=False, is_reference=True)
LABEL_WORDS = {
    form: _LabelWord(singular, is_plural, is_reference)
    for words, is_reference in ((REFERENCE_WORDS, True), (NUMBERED_THING_WORDS, False))
    for singular, plural in words.items()
    for form, is_plural in ((singular, False), (plural, True))
}


def iterate_stated_numbers(text: str) -> Iterator[StatedNumber]:
    """Every number `text` states in digits, in order, labels included and marked (`is_label`). Where the text can be
    read in two ways, the second reading comes too, marked (`is_certain` is False)."""
    position = 0
    previous_end = -1
    label_list: _LabelList | None = None
    while start_match := NUMBER_START_PATTERN.search(text, position):
        start = start_match.start()
        if _is_joined_to_a_word(text, start):
            position = start + 1
            continue
        power = _read_power_of_ten(text, start)
        if power is not None and power.is_certain:
            yield power
            yield from _read_as_multiplied(power)
            position = previous_end = power.end
            continue
        if size_match := SIZE_PATTERN.match(text, start):
            for side_match in re.finditer(r"\d+", size_match.group()):
                yield StatedNumber(start + side_match.start(), start + side_match.end(), side_match.group())
            position = previous_end = size_match.end()
            continue
        number_match = NUMBER_PATTERN.match(text, start)
        if number_match is None:
            position = start + 1
            continue
        position = number_match.end()
        number = _read_plain_number(number_match, text)
        if number is None:
            continue
        number, label_list = _read_label(number, text, label_list)
        if not number.is_label:
            if power is not None:
                yield power
            thousands_match = POSSIBLE_THOUSANDS_PATTERN.match(text, start)
            stands_in_a_row = previous_end >= 0 and text[previous_end:start].strip(" ,;") in ("", "and", "or", "to")
            if thousands_match and not stands_in_a_row:
                yield _plain_number(start, thousands_match.end(), thousands_match.group(), text, is_certain=False)
        yield number
        previous_end = number.end


def _is_joined_to_a_word(text: str, start: int) -> bool:
    """True for the 6 of "GPT-6" and the 2 of "n^2"; False for the 13 of "7B-13B"."""
    if EXPONENT_OF_A_NAME_PATTERN.search(text, max(0, start - 4), start):
        return True
    if start < 2 or text[start - 1] not in HYPHENS or not text[start - 2].isalpha():
        return False
    number_match = NUMBER_BEFORE_HYPHEN_PATTERN.search(text, max(0, start - HYPHENATED_WORD_LOOKBACK_CHARACTERS), start)
    return number_match is None or number_match["unit"].casefold() not in UNITS_AFTER_A_WHOLE_NUMBER


def _read_power_of_ten(text: str, start: int) -> StatedNumber | None:
    """The power of ten at `start`, or None. It is certain when its exponent is marked, or can be nothing else."""
    power_match = POWER_OF_TEN_PATTERN.match(text, start)
    if power_match is None:
        return None
    mantissa, dash, lowered = power_match["mantissa"], power_match["dash"], power_match["lowered"]
    written_exponent = power_match["raised"] or power_match["superscript"] or lowered or power_match["lost"]
    exponent = re.sub(r"[−–]", "-", re.sub(r"\s", "", unicodedata.normalize("NFKC", written_exponent)))
    is_certain = power_match["lost"] is None
    if lowered is not None:
        if dash == "-" and (
            HYPHEN_AND_NUMBER_PATTERN.match(text, power_match.end())
            or NUMBER_AND_HYPHEN_PATTERN.search(text, max(0, start - 2), start)
        ):
            return None
        is_no_range = -int(exponent) <= LARGEST_EXPONENT_THAT_IS_NO_RANGE
        is_certain = (is_no_range or dash == "−") if mantissa else (is_no_range and " " not in lowered)
    if not is_certain and mantissa is None and MANTISSA_BEFORE_PATTERN.search(text, max(0, start - 4), start):
        return None
    return _stated_power(
        power_match.start(),
        power_match.end(),
        (power_match["sign"] or "").replace("−", "-"),
        mantissa or "1",
        exponent,
        text,
        is_certain=is_certain,
        superscript_is_lost=power_match["lost"] is not None,
    )


def _read_as_multiplied(power: StatedNumber) -> Iterator[StatedNumber]:
    """The 3 of "3 × 10^6 steps", which a claim may call 3 million: like every multiplier, that one is not compared."""
    mantissa_text, _, exponent = power.power_text.partition("×10^")
    if exponent in MULTIPLIER_EXPONENTS:
        yield StatedNumber(power.start, power.end, mantissa_text, is_certain=False)


def _stated_power(
    start: int,
    end: int,
    sign: str,
    mantissa: str,
    exponent: str,
    text: str,
    *,
    is_certain: bool = True,
    superscript_is_lost: bool = False,
) -> StatedNumber:
    value_text = normalize_number_text(f"{mantissa}e{exponent}")
    power_text = ""
    if not is_unreadable_number(value_text) and int(exponent) >= SMALLEST_EXPONENT_OF_A_POWER_KEY:
        mantissa_text = normalize_number_text(mantissa)
        power_text = f"{sign}{'' if mantissa_text == '1' else mantissa_text + '×'}10^{int(exponent)}"
    return StatedNumber(
        start,
        end,
        sign + value_text,
        is_percentage=PERCENT_AFTER_NUMBER_PATTERN.match(text, end) is not None,
        written_with_a_point="." in mantissa or "." in value_text,
        power_text=power_text,
        superscript_is_lost=superscript_is_lost,
        is_certain=is_certain,
    )


def _read_plain_number(number_match: re.Match[str], text: str) -> StatedNumber | None:
    """The number a NUMBER_PATTERN match states, or None when the token names a thing ("3D", "Qwen2.5-7B")."""
    start, end = number_match.span()
    digits, exponent, unit = number_match["digits"], number_match["exponent"], number_match["unit"]
    if unit is not None and exponent is None and "." not in digits:
        if unit.casefold() not in UNITS_AFTER_A_WHOLE_NUMBER:
            return None
        if NAME_BEFORE_HYPHEN_PATTERN.search(text, max(0, start - HYPHENATED_WORD_LOOKBACK_CHARACTERS), start):
            return None  # the size in a model name: "Qwen2.5-7B", "Llama-3-8B"
    sign = (number_match["sign"] or "").replace("−", "-")
    if exponent is not None:
        return _stated_power(start, end, sign, digits, re.sub(r"[\seE]", "", exponent).replace("−", "-"), text)
    is_percent_unit = unit is not None and unit.casefold() in PERCENT_UNITS
    return _plain_number(start, end, sign + digits, text, is_percentage=is_percent_unit, may_have_percent=unit is None)


def _plain_number(
    start: int,
    end: int,
    number_text: str,
    text: str,
    *,
    is_percentage: bool = False,
    may_have_percent: bool = True,
    is_certain: bool = True,
) -> StatedNumber:
    return StatedNumber(
        start,
        end,
        normalize_number_text(number_text),
        is_percentage=is_percentage or (may_have_percent and PERCENT_AFTER_NUMBER_PATTERN.match(text, end) is not None),
        written_with_a_point="." in number_text,
        is_certain=is_certain,
    )


def _read_label(
    number: StatedNumber, text: str, open_list: _LabelList | None
) -> tuple[StatedNumber, _LabelList | None]:
    """`number` with what it names, if a label word stands before it or `open_list` goes on with it; and the list of
    labels that goes on after it."""
    list_match = LABEL_LIST_GOES_ON_PATTERN.match(text, number.end)
    range_start = None
    if open_list is not None and open_list.next_start == number.start:
        word, range_start = open_list.word, open_list.range_start
        link = _Link.LABEL if word.is_reference else _Link.UNCLEAR  # "Cases 1 and 4": the 4 may be a count
    else:
        found_word = _find_label_word(text, number.start)
        if found_word is None:
            return number, None
        word, link = found_word
        if word.is_plural and not word.is_reference and list_match is None:
            return number, None  # "the reported cases 45"
    has_numbering = word.is_reference and word.singular not in REFERENCE_WORDS_WITHOUT_NUMBERING
    shape = NUMBERING_PATTERN if has_numbering else LABEL_NUMBER_PATTERN
    may_be_label = (
        not number.is_percentage
        and shape.fullmatch(text, number.start, number.end) is not None
        and UNIT_WORD_AFTER_NUMBER_PATTERN.match(text, number.end) is None
    )
    if not word.is_reference:
        number = replace(
            number,
            label_keys=_label_keys(word, number.value_text, range_start) if may_be_label else (),
            label_word="" if link is _Link.UNCLEAR else word.singular,
        )
    next_list = None
    if list_match is not None and (word.is_plural or not word.is_reference):
        starts_range = list_match["range"] is not None and number.value_text.isdigit()
        next_list = _LabelList(word, list_match.end(), int(number.value_text) if starts_range else None)
    return replace(number, is_label=may_be_label and link is _Link.LABEL), next_list


def _find_label_word(text: str, number_start: int) -> tuple[_LabelWord, _Link] | None:
    """The label word a number belongs to, and how it follows that word."""
    if CITATION_MARK_PATTERN.match(text, max(0, number_start - 1)):
        return CITATION_MARK, _Link.LABEL
    words_match = WORDS_BEFORE_NUMBER_PATTERN.search(
        text, max(0, number_start - LABEL_WORD_LOOKBACK_CHARACTERS), number_start
    )
    word = LABEL_WORDS.get(words_match["word"].casefold()) if words_match else None
    if words_match is None or word is None:
        return None
    word_before = (words_match["before"] or "").casefold()
    if word_before.isdigit() or (word.is_plural and words_match["of"]):
        return None  # "in 40 cases 3 robots", "in steps of 5"
    if words_match["of"]:
        return word, _Link.VALUE
    is_unclear = not word.is_plural and word_before in WORDS_THAT_COMPLETE_A_THING
    return word, _Link.UNCLEAR if is_unclear else _Link.LABEL


def _label_keys(word: _LabelWord, value_text: str, range_start: int | None) -> tuple[str, ...]:
    """What a number after a label word names: "level 5"; at the end of "levels 1 to 5" also the levels between."""
    if range_start is not None and value_text.isdigit() and 0 < int(value_text) - range_start <= LONGEST_LABEL_RANGE:
        return tuple(f"{word.singular} {number}" for number in range(range_start + 1, int(value_text) + 1))
    return (f"{word.singular} {value_text}",)


def iterate_number_words(text: str) -> Iterator[StatedNumber]:
    """Every small count `text` states in words ("three" -> '3'), labels included and marked ("level three")."""
    for word_match in NUMBER_WORD_PATTERN.finditer(text):
        if PERCENT_AFTER_NUMBER_PATTERN.match(text, word_match.end()) is not None:
            continue
        count = StatedNumber(word_match.start(), word_match.end(), str(NUMBER_WORD_VALUES[word_match[1].lower()]))
        word, link = _find_label_word(text, count.start) or (None, _Link.UNCLEAR)
        if word is not None and link is _Link.LABEL and word.is_reference:
            count = replace(count, is_label=True)
        elif word is not None and link is _Link.LABEL and not word.is_plural:
            label_keys = _label_keys(word, count.value_text, None)
            count = replace(count, is_label=True, label_keys=label_keys, label_word=word.singular)
        yield count


def is_unreadable_number(number: str) -> bool:
    """True for the key of a number outside the reading bounds ('1e4000000…'): no passage backs it."""
    return number.endswith(UNREADABLE_NUMBER_MARKER)


def normalize_number_text(number_text: str) -> str:
    """The comparable form of a number as written: '1,000' and '1, 000' -> '1000', '−3' -> '-3', '2.50' -> '2.5',
    '.05' -> '0.05', '2.5e-3' -> '0.0025'. A number outside the reading bounds (too many digits, or an
    exponent too long or too large) is not expanded: its key is its first characters followed by
    UNREADABLE_NUMBER_MARKER ('1e400000000' -> '1e400000000…'), so the result is short for any input."""
    normalized_number = number_text.replace("−", "-")
    for separator in DIGIT_GROUP_SEPARATORS + " ":
        normalized_number = normalized_number.replace(separator, "")
    sign = normalized_number[:1] if normalized_number[:1] in "+-" else ""
    normalized_number = normalized_number.removeprefix(sign)
    _, exponent_marker, exponent_text = normalized_number.casefold().partition("e")
    if not _is_within_reading_bounds(number_text, exponent_text if exponent_marker else None):
        return sign + normalized_number[:UNREADABLE_NUMBER_SHOWN_CHARACTERS] + UNREADABLE_NUMBER_MARKER
    if exponent_marker:
        try:
            normalized_number = format(NUMBER_ARITHMETIC.create_decimal(normalized_number), "f")
        except InvalidOperation:
            return sign + normalized_number
    if normalized_number.startswith("."):
        normalized_number = "0" + normalized_number
    return sign + strip_trailing_zeros(normalized_number)


def _is_within_reading_bounds(number_text: str, exponent_text: str | None) -> bool:
    """True if a number as written is short enough to read (see MAXIMUM_NUMBER_DIGIT_CHARACTERS)."""
    unsigned_text = number_text.lstrip("+-−")
    digit_characters = len(unsigned_text) - (0 if exponent_text is None else len(exponent_text) + 1)
    if digit_characters > MAXIMUM_NUMBER_DIGIT_CHARACTERS:
        return False
    if exponent_text is None:
        return True
    exponent_digits = exponent_text.lstrip("+-")
    return (
        0 < len(exponent_digits) <= MAXIMUM_EXPONENT_DIGITS
        and exponent_digits.isdigit()
        and int(exponent_digits) <= MAXIMUM_EXPONENT
    )


def strip_trailing_zeros(number_text: str) -> str:
    """'2.50' -> '2.5', '3.0' -> '3'; a whole number is unchanged."""
    if "." not in number_text:
        return number_text
    return number_text.rstrip("0").rstrip(".") or "0"
