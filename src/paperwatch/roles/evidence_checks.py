"""Host-side evidence checks for the reviewer roles. Run before any review is committed.

Every rule returns readable problems (an empty list means the answer passes):
  * a cited passage id must be one of the passages the model was given (ids outside the packet are rejected);
  * a finding's excerpt must be a short, contiguous quotation of its cited passage. Matching ignores case,
    whitespace, ligatures, quote and dash styles, quotation marks around the whole excerpt, a hyphen between two
    letters (the extraction joins "well-" and "known" at a line end into "wellknown"), a thin or no-break space
    between groups of digits, and a leading zero before a decimal point (".05" is "0.05"), but nothing else;
  * every number in a claim, its conditions, or a statement must be stated by a passage it cites (so an invented
    metric such as "97.3% accuracy" is rejected unless the cited evidence says 97.3). See "Numbers" below.
  * a finding (a quotation) may name extra passages for the numbers of its claim (`number_passage_ids`): a results
    table is often a separate passage from the sentence that discusses it.
Exact matching checks attribution: it shows the words are in the paper. It cannot show the interpretation is sound;
the note says so, and ambiguous passages are flagged by the reviewer itself.

Numbers. The rule below is the one rule for "the cited passage states this number". The reviewer, section reader,
topic assessor, comparison and writer checks use it, and so do the host's own corrections: the citation correction
(answer_salvage.choose_passages_for_numbers) and the quotation the host adds for a number (keyed_evidence), so the
host never cites or quotes a passage for a number that would not pass this check.
  * A number is read whole: "3.5x", "1.5B" and "12.5ms" are 3.5, 1.5 and 12.5, never their integer part, and a unit
    written differently on the two sides is the same number ("3.5x", "3.5×" and "3.5 x"; "12.5ms" and "12.5 ms";
    "1.5B" and "1.5 billion"). The unit is not compared, and a multiplier is not applied (an "M" may be a million or
    a metre), so "1,500M" does not back "1.5B". A different number with the same unit never matches. Also read as
    numbers: ".05" (0.05), thousands written with commas or with thin or no-break spaces ("10 000"), and scientific
    notation ("2.5e-3" is 0.0025).
  * A value 100 times larger or smaller counts only between a percentage ("%", "percent", "percentage points",
    "pp") and a fraction the passage writes as a decimal with digits: "0.87" backs "87%", "1.0" backs "100%", "92.4%"
    backs "0.924". A whole number never does ("1" never backs "100%", "100%" never backs "1"), and "5" never backs
    "500".
  * A number word backs only a small count stated as a count: "three baselines" backs 3, "a single node" backs 1.
    Never a percentage, never through the hundredfold rule, never when it is part of a compound ("zero-shot",
    "one-stage") or followed by a percent sign; "half", "twice", "hundred" and the like back nothing.
  * A label is not a stated value: a word of LABEL_WORDS ("Table", "Figure", "Section", "Eq.", "Appendix", "step",
    "page", ...) directly followed by a label-shaped number (up to three digits, optionally one point and up to two
    more, with no sign, unit or percent sign: "Table 1", "Section 3.2", "page 7"). In a passage a label backs
    nothing; in a claim it needs no backing. Any other number after any other word is a value ("tasks 99.7%",
    "settings 12.5x").
  * Exempt on both sides, because they name a thing rather than state a value: digits glued to a word ("Qwen3",
    "x2", "v2", "GPT-6", "Llama-3", "COVID-19", "top-5", "3D", "2nd"), a whole number with a unit glued after a
    hyphenated name ("Qwen2.5-7B"), version strings ("1.2.3"), and the markers of an enumerated list ("(1) ...
    (2) ...").

A number is read only within bounds (at most 40 characters of digits; an exponent of at most three digits and 400 in
size), so reading costs little time and memory whatever a paper or an answer writes. A number outside them is
unreadable: it backs nothing, and a claim that states one fails the check ("a number too long or too large to
check").
"""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_left
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from decimal import Context, Decimal, InvalidOperation

from paperwatch.core.plurals import choose_by_count, count_noun

MINIMUM_EXCERPT_WORDS = 3
MAXIMUM_EXCERPT_WORDS = 60
# A number not glued to a word before it: "Qwen3" and "x2" are names; "GPT-6" (a letter, a hyphen, digits) is one too.
# The digits are read in one piece (an atomic group), so a unit glued after them cannot make the pattern fall back to
# the integer part of a decimal. Letters glued after the digits are captured as the unit; whether the token is then a
# number or a name is decided by `_stated_number_from_match`.
DIGIT_GROUP_SEPARATORS = ",\u2009\u202f\u00a0"  # comma, thin space, narrow no-break space, no-break space
# A number is read only within these bounds, so reading it costs little time and memory whatever the text says: at
# most MAXIMUM_NUMBER_DIGIT_CHARACTERS characters of digits (separators and the point included) and an exponent of at
# most MAXIMUM_EXPONENT_DIGITS digits and MAXIMUM_EXPONENT in size. A token outside them is an unreadable number: it
# backs nothing, and a claim that states one fails the check (see "Numbers" in the module doc).
MAXIMUM_NUMBER_DIGIT_CHARACTERS = 40
MAXIMUM_EXPONENT_DIGITS = 3
MAXIMUM_EXPONENT = 400
UNREADABLE_NUMBER_SHOWN_CHARACTERS = 24
UNREADABLE_NUMBER_MARKER = "…"  # ends the key of an unreadable number; no readable key contains it
# Exact for every readable number: 40 significant digits, rescaled by 100, stay far inside these limits.
NUMBER_ARITHMETIC = Context(prec=60, Emax=1000, Emin=-1000, traps=[InvalidOperation])
NUMBER_PATTERN = re.compile(
    r"(?<![\w.])(?<![^\W\d_]-)"
    r"(?P<sign>[-+−])?"
    r"(?>(?P<digits>\d+(?:[" + DIGIT_GROUP_SEPARATORS + r"]\d{3})*(?:\.\d+)?|\.\d+)"
    r"(?P<exponent>[eE][-+−]?\d+)?)"
    r"(?P<unit>[^\W\d_]+|×)?"
    r"(?![\w])(?!\.\d)"
)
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
    ]
)
PERCENT_UNITS = frozenset({"pp"})
# A percentage marker written after the number: "45%", "45 %", "45 percent", "3.2 percentage points", "3.2 pp".
PERCENT_AFTER_NUMBER_PATTERN = re.compile(r"(?i)\s?(?:%|percent\b|per cent\b|percentage points?\b|pp\b|p\.p\.)")
# The closed list of words that make the number directly after them a label ("Table 2", "Section 3.2", "Eq. 4", "Case
# 3", "page 7"), when that number is label-shaped (LABEL_SHAPED_NUMBER_PATTERN). Words that name what a value counts
# ("tasks", "settings", "conditions") are not here: "tasks 99.7%" states a value.
LABEL_WORDS_BEFORE_NUMBER_PATTERN = re.compile(
    r"(?i)(?<![\w.])(?:table|tab\.|figure|fig\.|section|sec\.|§|eq\.|equation|eqn\.|theorem|lemma|corollary|"
    r"definition|proposition|appendix|algorithm|alg\.|line|step|chapter|page|p\.|pp\.|ref\.|reference|"
    r"cases?|levels?|rules?|phases?|stages?|scenarios?|experiments?|exp\.|rounds?|tiers?|variants?|"
    r"hypothes[ie]s|questions?|requirements?|criteri(?:on|a))\s{0,2}\(?$"
)
LABEL_SHAPED_NUMBER_PATTERN = re.compile(r"\d{1,3}(?:\.\d{1,2})?")
LABEL_WORD_LOOKBACK_CHARACTERS = 20  # longer than every label word with its space and parenthesis
PASSAGE_ID_TOKEN_PATTERN = re.compile(r"\b[APT]\d{1,5}\b")
# "(1)" or "1)" numbering the parts of a statement. Only a run that starts at 1 and has no gap counts ("(1) ... (2)"),
# so a count in parentheses such as "plan structure (81)" is still a stated number.
ENUMERATION_MARKER_PATTERN = re.compile(r"(?<![\w.])\(?(\d{1,2})\)")
MINIMUM_ENUMERATION_MARKERS = 2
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
CHARACTER_EQUIVALENTS = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "‚": "'",
        # Double quotes count as single ones: a model writing JSON often turns the paper's "oracle" into 'oracle'.
        '"': "'",
        "“": "'",
        "”": "'",
        "„": "'",
        "–": "-",
        "—": "-",
        "−": "-",
        "‐": "-",
        "‑": "-",
        "·": ".",
        " ": " ",
    }
)


# A thin or no-break space between digit groups ("10 000"); NFKC would turn it into an ordinary space.
DIGIT_GROUP_SPACE_PATTERN = re.compile(r"(?<=\d)[\u2009\u202f\u00a0](?=\d{3}(?!\d))")
# The extraction joins a compound broken at a line end ("well-" + "known" -> "wellknown"), so a hyphen between two
# letters is dropped on both sides of the comparison.
HYPHEN_BETWEEN_LETTERS_PATTERN = re.compile(r"(?<=[^\W\d_])-\s*(?=[^\W\d_])")
LEADING_DOT_DECIMAL_PATTERN = re.compile(r"(?<![\w.])\.(?=\d)")  # ".05" -> "0.05"
QUOTE_MARKS_AROUND_EXCERPT = " '"  # after normalization every quotation mark is a straight single quote


def normalize_for_matching(text: str) -> str:
    """Comparison form: NFKC, unified quotes and dashes, hyphenated line breaks and hyphens between letters dropped,
    digit groups joined, a leading zero added to a bare decimal, lowercase, one space."""
    normalized_text = DIGIT_GROUP_SPACE_PATTERN.sub("", text)
    normalized_text = unicodedata.normalize("NFKC", normalized_text).translate(CHARACTER_EQUIVALENTS).replace("­", "")
    normalized_text = re.sub(r"(\w)-\s+(\w)", r"\1\2", normalized_text)  # "moni- tor" -> "monitor"
    normalized_text = HYPHEN_BETWEEN_LETTERS_PATTERN.sub("", normalized_text)
    normalized_text = LEADING_DOT_DECIMAL_PATTERN.sub("0.", normalized_text)
    return " ".join(normalized_text.casefold().split())


def normalize_excerpt_for_matching(excerpt: str) -> str:
    """The comparison form of a quotation, without the quotation marks a model may put around it (straight or
    curly)."""
    return normalize_for_matching(excerpt).strip(QUOTE_MARKS_AROUND_EXCERPT)


PassageTextById = Mapping[str, str]  # passage id -> passage text, exactly as the model was given it


def find_unknown_passage_ids(
    cited_passage_ids: Iterable[str], passage_text_by_id: PassageTextById, where: str
) -> list[str]:
    return [
        f"{where}: passage id {passage_id!r} is not in the input packet"
        for passage_id in dict.fromkeys(cited_passage_ids)
        if passage_id not in passage_text_by_id
    ]


def check_excerpt_matches_passage(excerpt: str, passage_id: str, passage_text: str, where: str) -> list[str]:
    excerpt_word_count = len(excerpt.split())
    if excerpt_word_count < MINIMUM_EXCERPT_WORDS:
        return [f"{where}: excerpt must quote at least {MINIMUM_EXCERPT_WORDS} words of passage {passage_id}"]
    if excerpt_word_count > MAXIMUM_EXCERPT_WORDS:
        return [f"{where}: excerpt is {excerpt_word_count} words; quote at most {MAXIMUM_EXCERPT_WORDS}"]
    if "..." in excerpt or "…" in excerpt:
        return [f"{where}: excerpt must be one contiguous quotation without '...'"]
    if normalize_excerpt_for_matching(excerpt) not in normalize_for_matching(passage_text):
        return [f"{where}: excerpt does not occur in passage {passage_id}"]
    return []


@dataclass(frozen=True)
class StatedNumber:
    """One number as a text states it: where, its normalized value with the sign as written ('-3', '0.05'), and
    whether it is written as a percentage."""

    start: int
    end: int
    value_text: str
    is_percentage: bool
    written_with_a_point: bool = False  # "0.87", ".5", "1.0": a fraction may back a percentage
    is_label: bool = False  # "Table 1", "Section 3.2": names a thing, states no value

    @property
    def key(self) -> str:
        """The normalized number a claim must back: '92.4%' for a percentage, '0.924' otherwise."""
        return self.value_text + (PERCENT_SUFFIX if self.is_percentage else "")

    def backed_keys(self) -> set[str]:
        """The claim numbers this statement backs (see "Numbers" in the module doc); none for a label."""
        if self.is_label:
            return set()
        return _keys_backed_by_value(self.value_text, self.is_percentage, rescale=self.written_with_a_point)


def iterate_stated_numbers(text: str) -> Iterator[StatedNumber]:
    """Every number `text` states in digits, in order, labels included and marked (`is_label`)."""
    for number_match in NUMBER_PATTERN.finditer(text):
        stated_number = _stated_number_from_match(number_match, text)
        if stated_number is not None:
            yield stated_number


def _stated_number_from_match(number_match: re.Match[str], text: str) -> StatedNumber | None:
    """The number a NUMBER_PATTERN match states, or None when the token names a thing ("3D", "Qwen2.5-7B")."""
    digits, exponent, unit = number_match["digits"], number_match["exponent"], number_match["unit"]
    is_whole_number = "." not in digits and exponent is None
    if unit is not None and is_whole_number:
        if unit.casefold() not in UNITS_AFTER_A_WHOLE_NUMBER:
            return None
        start = number_match.start()
        if start >= 2 and text[start - 1] == "-" and text[start - 2].isalnum():
            return None  # the size in a model name: "Qwen2.5-7B", "Llama-3-8B"
    value_text = normalize_number_text(digits + (exponent or ""))
    sign = (number_match["sign"] or "").replace("−", "-")
    is_percentage = (unit is not None and unit.casefold() in PERCENT_UNITS) or (
        unit is None and PERCENT_AFTER_NUMBER_PATTERN.match(text, number_match.end()) is not None
    )
    is_label = (
        not is_percentage
        and unit is None
        and not sign
        and LABEL_SHAPED_NUMBER_PATTERN.fullmatch(digits) is not None
        and LABEL_WORDS_BEFORE_NUMBER_PATTERN.search(
            text, max(0, number_match.start() - LABEL_WORD_LOOKBACK_CHARACTERS), number_match.start()
        )
        is not None
    )
    return StatedNumber(
        number_match.start(),
        number_match.end(),
        sign + value_text,
        is_percentage,
        written_with_a_point="." in digits,
        is_label=is_label,
    )


def _keys_backed_by_value(value_text: str, is_percentage: bool, *, rescale: bool) -> set[str]:
    """The claim numbers a stated value backs: the same value with or without its sign, written as a percentage or
    not; and, with `rescale` (the value is written with a point, or is a percentage), the same quantity rescaled
    between a fraction no larger than 1 and a percentage when the fraction is not a whole number (0.924 <-> 92.4%,
    1.0 -> 100%; never 1 <-> 100%)."""
    unsigned_value_text = value_text.lstrip("+-")
    if is_unreadable_number(unsigned_value_text):
        return set()
    backed_keys = {unsigned_value_text, unsigned_value_text + PERCENT_SUFFIX}
    try:
        value = NUMBER_ARITHMETIC.create_decimal(unsigned_value_text)
    except InvalidOperation:
        return backed_keys
    if is_percentage and value <= PERCENT_SCALE:
        fraction = value.scaleb(-2, NUMBER_ARITHMETIC)
        if fraction != fraction.to_integral_value():
            backed_keys.add(_strip_trailing_zeros(format(fraction, "f")))
    if rescale and not is_percentage and value <= 1:
        backed_keys.add(_strip_trailing_zeros(format(value.scaleb(2, NUMBER_ARITHMETIC), "f")) + PERCENT_SUFFIX)
    signed_keys = {value_text[0] + key for key in backed_keys} if value_text[:1] in "+-" and value_text else set()
    return backed_keys | signed_keys


def find_numbers_needing_evidence(text: str) -> list[str]:
    """Numbers stated in `text` that must be supported, normalized ('1,000' -> '1000', '−3' -> '-3', '.5' -> '0.5',
    '45 %' -> '45%')."""
    text_without_passage_ids = _blank_enumeration_markers(PASSAGE_ID_TOKEN_PATTERN.sub(" ", text))
    numbers: list[str] = []
    for stated_number in iterate_stated_numbers(text_without_passage_ids):
        if not stated_number.is_label:
            numbers.append(stated_number.key)
    return list(dict.fromkeys(numbers))


def number_is_backed(number: str, backed_numbers: set[str]) -> bool:
    """True if the claim number `number` (from find_numbers_needing_evidence) is among `backed_numbers` (from
    find_numbers_backed_by_passage), with or without its sign."""
    return number in backed_numbers or number.lstrip("+-") in backed_numbers


def is_unreadable_number(number: str) -> bool:
    """True for the key of a number outside the reading bounds ('1e4000000…'): no passage backs it."""
    return number.endswith(UNREADABLE_NUMBER_MARKER)


def number_value_text(number: str) -> str:
    """The digits of a normalized number, without its sign or percent sign: '-92.4%' -> '92.4'."""
    return number.lstrip("+-").removesuffix(PERCENT_SUFFIX)


def text_states_any_of(text: str, numbers: Iterable[str]) -> bool:
    """True if `text` states, in digits, a value that backs one of the claim numbers `numbers`."""
    return find_first_position_stating_any_of(text, numbers) is not None


def find_first_position_stating_any_of(text: str, numbers: Iterable[str]) -> int | None:
    """Where `text` first states, in digits, a value that backs one of the claim numbers `numbers`."""
    wanted_numbers = set(numbers)
    for stated_number in iterate_stated_numbers(text):
        backed_keys = stated_number.backed_keys()
        if any(number_is_backed(number, backed_keys) for number in wanted_numbers):
            return stated_number.start
    return None


def _blank_enumeration_markers(text: str) -> str:
    """`text` with the markers of an enumerated list ("(1) ... (2) ...") replaced by spaces; other numbers stay."""
    marker_values = {int(marker_match.group(1)) for marker_match in ENUMERATION_MARKER_PATTERN.finditer(text)}
    run_length = 0
    while run_length + 1 in marker_values:
        run_length += 1
    if run_length < MINIMUM_ENUMERATION_MARKERS:
        return text
    return ENUMERATION_MARKER_PATTERN.sub(
        lambda marker_match: " " if int(marker_match.group(1)) <= run_length else marker_match.group(0), text
    )


def check_numbers_occur_in_passages(
    stated_text: str, cited_passage_ids: list[str], passage_text_by_id: PassageTextById, where: str
) -> list[str]:
    """Each number in `stated_text` must be stated by at least one cited passage (ids are assumed known)."""
    stated_numbers = find_numbers_needing_evidence(stated_text)
    if not stated_numbers:
        return []
    if not cited_passage_ids:
        return [f"{where}: states {', '.join(stated_numbers)} but cites no passage"]
    evidence_numbers: set[str] = set()
    for passage_id in cited_passage_ids:
        evidence_numbers |= find_numbers_backed_by_passage(passage_text_by_id[passage_id])
    unreadable_numbers = [number for number in stated_numbers if is_unreadable_number(number)]
    if unreadable_numbers:
        return [f"{where}: states {', '.join(unreadable_numbers)}, a number too long or too large to check"]
    unsupported_numbers = [number for number in stated_numbers if not number_is_backed(number, evidence_numbers)]
    if unsupported_numbers:
        return [
            (
                f"{where}: {count_noun(len(unsupported_numbers), 'number')} {', '.join(unsupported_numbers)} {choose_by_count(len(unsupported_numbers), 'does', 'do')} not occur in the cited {'passage' if len(cited_passage_ids) == 1 else 'passages'} "
                f"{', '.join(cited_passage_ids)}"
            )
        ]
    return []


def find_numbers_backed_by_passage(passage_text: str) -> set[str]:
    """Every claim number the passage backs (see "Numbers" in the module doc): the values it states in digits, each
    with and without its sign, rescaled between a decimal fraction and a percentage; and the small counts it states
    in number words, as that count only. Labels back nothing."""
    backed_numbers: set[str] = set()
    for stated_number in iterate_stated_numbers(passage_text):
        backed_numbers |= stated_number.backed_keys()
    for word_match in NUMBER_WORD_PATTERN.finditer(passage_text):
        if PERCENT_AFTER_NUMBER_PATTERN.match(passage_text, word_match.end()) is None:
            backed_numbers.add(str(NUMBER_WORD_VALUES[word_match.group(1).lower()]))
    return backed_numbers


CONTEXT_WORD_PATTERN = re.compile(r"[^\W\d_]{3,}")  # a word of three or more letters
CONTEXT_STOP_WORDS = frozenset(
    [
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "are",
        "was",
        "were",
        "from",
        "than",
        "which",
        "into",
        "over",
        "per",
        "our",
        "their",
        "its",
        "has",
        "have",
        "had",
        "not",
        "all",
        "each",
        "also",
        "only",
        "both",
        "such",
        "these",
        "those",
        "when",
        "where",
        "while",
        "using",
        "used",
    ]
)


def find_words_around_number(text: str, number: str, window_words: int) -> set[str]:
    """The lower-case words (three or more letters, common words left out) within `window_words` words of every
    place `text` states, in digits, a value that backs `number`: what the number counts or measures there ("18 total
    flights")."""
    word_matches = list(CONTEXT_WORD_PATTERN.finditer(text))
    word_positions = [word_match.start() for word_match in word_matches]
    words = [word_match.group().casefold() for word_match in word_matches]
    nearby_words: set[str] = set()
    for stated_number in iterate_stated_numbers(text):
        if not number_is_backed(number, stated_number.backed_keys()):
            continue
        first_word_after = bisect_left(word_positions, stated_number.end)
        first_word_at_number = bisect_left(word_positions, stated_number.start)
        nearby_words.update(words[max(0, first_word_at_number - window_words) : first_word_at_number])
        nearby_words.update(words[first_word_after : first_word_after + window_words])
    return nearby_words - CONTEXT_STOP_WORDS


def check_cited_statement(
    statement_text: str, cited_passage_ids: list[str], passage_text_by_id: PassageTextById, where: str
) -> list[str]:
    """Known ids, and numbers backed by the cited passages (for statements without an excerpt)."""
    problems = find_unknown_passage_ids(cited_passage_ids, passage_text_by_id, where)
    if problems:
        return problems
    return check_numbers_occur_in_passages(statement_text, cited_passage_ids, passage_text_by_id, where)


def check_quoted_finding(
    claim_text: str,
    passage_id: str,
    excerpt: str,
    passage_text_by_id: PassageTextById,
    where: str,
    number_passage_ids: Iterable[str] = (),
) -> list[str]:
    """A finding {claim, passage_id, excerpt, number_passage_ids?}: known ids, an excerpt that matches its passage, and
    numbers backed by that passage or by one of the passages named for the numbers."""
    if passage_id not in passage_text_by_id:
        return [f"{where}: passage id {passage_id!r} is not in the input packet"]
    number_passage_ids = list(dict.fromkeys(number_passage_ids))
    unknown_number_passages = find_unknown_passage_ids(number_passage_ids, passage_text_by_id, where)
    if unknown_number_passages:
        return unknown_number_passages
    return check_excerpt_matches_passage(
        excerpt, passage_id, passage_text_by_id[passage_id], where
    ) + check_numbers_occur_in_passages(
        claim_text, list(dict.fromkeys([passage_id, *number_passage_ids])), passage_text_by_id, where
    )


def normalize_number_text(number_text: str) -> str:
    """The comparable form of a number as written: '1,000' -> '1000', '10 000' (thin space) -> '10000', '−3' -> '-3',
    '2.50' -> '2.5', '.05' -> '0.05', '2.5e-3' -> '0.0025'. A number outside the reading bounds (too many digits, or an
    exponent too long or too large) is not expanded: its key is its first characters followed by
    UNREADABLE_NUMBER_MARKER ('1e400000000' -> '1e400000000…'), so the result is short for any input."""
    normalized_number = number_text.replace("−", "-")
    for separator in DIGIT_GROUP_SEPARATORS:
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
    return sign + _strip_trailing_zeros(normalized_number)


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


def _strip_trailing_zeros(number_text: str) -> str:
    """'2.50' -> '2.5', '3.0' -> '3'; a whole number is unchanged."""
    if "." not in number_text:
        return number_text
    return number_text.rstrip("0").rstrip(".") or "0"
