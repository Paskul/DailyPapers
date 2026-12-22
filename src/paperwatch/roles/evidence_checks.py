"""Host-side evidence checks for the reviewer roles. Run before any review is committed.

Every rule returns readable problems (an empty list means the answer passes):
  * a cited passage id must be one of the passages the model was given (ids outside the packet are rejected);
  * a finding's excerpt must be a short, contiguous quotation of its cited passage. quotation_matching defines what may
    differ (spacing, hyphenation, a left-out citation mark, ...) and what may not;
  * every number in a claim, its conditions, or a statement must be stated by a passage it cites (so an invented
    metric such as "97.3% accuracy" is rejected unless the cited evidence says 97.3). See "Numbers" below.
  * a finding (a quotation) may name extra passages for the numbers of its claim (`number_passage_ids`): a results
    table is often a separate passage from the sentence that discusses it.
Exact matching checks attribution: it shows the words are in the paper. It cannot show the interpretation is sound;
the note says so, and ambiguous passages are flagged by the reviewer itself.

Numbers. The rule below is the one rule for "the cited passage states this number". The reviewer, section reader,
topic assessor, comparison and writer checks use it, and so do the host's own corrections: the citation correction
(answer_salvage.choose_passages_for_numbers) and the quotation the host adds for a number (keyed_evidence), so the
host never cites or quotes a passage for a number that would not pass this check. stated_numbers defines what counts
as a number and how its spellings are read; the same reading serves the claim and the passage.
  * The value must be the same. The unit is not compared ("3.5x", "3.5×" and "3.5 x"; "1.5B" and "1.5 billion"), nor is
    a percent sign, which tables often leave out ("92.4" backs "92.4%"). A multiplier is not applied (an "M" may be a
    million or a metre), so "1,500M" does not back "1.5B".
  * Signs must not contradict: "+3.2" is not "−3.2". A number without a sign agrees with either ("drops by 3.2").
  * Where a passage can be read in two ways ("1, 281", "10-12"), it backs both readings; a claim is held to the plain
    one.
  * "106" also backs 10^6, whose superscript pdftotext loses, but only for a claim that writes it as a power ("10^6",
    "10⁶", "1e6"), never for 1,000,000. A power whose digits the passage does not have is refused.
  * A value 100 times larger or smaller counts only between a percentage ("%", "percent", "percentage points",
    "pp") and a fraction the passage writes as a decimal with digits: "0.87" backs "87%", "1.0" backs "100%", "92.4%"
    backs "0.924". A whole number never does ("1" never backs "100%", "100%" never backs "1"), and "5" never backs
    "500".
  * A number word backs only a small count stated as a count: "three baselines" backs 3, "a single node" backs 1.
    Never a percentage, never through the hundredfold rule, never when it is part of a compound ("zero-shot",
    "one-stage") or followed by a percent sign; "half", "twice", "hundred" and the like back nothing.
  * A label in a passage backs no value: "Scenario 12" is not 12 scenarios. In a claim it depends on the word:
      - A reference ("Table 3", "Section 3.1", "[27]") is not checked. Neither are the markers of an enumerated list
        ("(1) ... (2) ...").
      - A numbered thing of two or three digits ("step 500") needs evidence like any number: the same label, or the
        value. One digit ("level 5") is wrong where the cited passages number the same word but never so, and is not
        checked where they number no level at all.
A number too long or too large to read backs nothing, and a claim that states one fails the check.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections.abc import Iterable, Iterator, Mapping
from collections.abc import Set as AbstractSet
from decimal import InvalidOperation

from paperwatch.core.plurals import choose_by_count, count_noun
from paperwatch.roles.quotation_matching import count_quoted_words, quotation_occurs_in
from paperwatch.roles.stated_numbers import (
    NUMBER_ARITHMETIC,
    PERCENT_SCALE,
    PERCENT_SUFFIX,
    POWER_KEY_PATTERN,
    StatedNumber,
    is_unreadable_number,
    iterate_number_words,
    iterate_stated_numbers,
    normalize_number_text,
    strip_trailing_zeros,
)

MINIMUM_EXCERPT_WORDS = 3
MAXIMUM_EXCERPT_WORDS = 60
PASSAGE_ID_TOKEN_PATTERN = re.compile(r"\b[APT]\d{1,5}\b")
# "(1)" or "1)" numbering the parts of a statement. Only a run that starts at 1 and has no gap counts ("(1) ... (2)"),
# so a count in parentheses such as "plan structure (81)" is still a stated number.
ENUMERATION_MARKER_PATTERN = re.compile(r"(?<![\w.])\(?(\d{1,2})\)")
MINIMUM_ENUMERATION_MARKERS = 2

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
    if count_quoted_words(excerpt) < MINIMUM_EXCERPT_WORDS:
        return [f"{where}: excerpt must quote at least {MINIMUM_EXCERPT_WORDS} words of passage {passage_id}"]
    if excerpt_word_count > MAXIMUM_EXCERPT_WORDS:
        return [f"{where}: excerpt is {excerpt_word_count} words; quote at most {MAXIMUM_EXCERPT_WORDS}"]
    if quotation_occurs_in(excerpt, passage_text):  # the passage may itself say "robots 1, 2, ..., N"
        return []
    if "..." in excerpt or "…" in excerpt:
        return [f"{where}: excerpt must be one contiguous quotation without '...'"]
    return [f"{where}: excerpt does not occur in passage {passage_id}"]


def _keys_backed_by(number: StatedNumber) -> set[str]:
    """The claim numbers a number of a passage backs (see "Numbers" in the module doc); a label backs only itself."""
    if number.is_label:
        return set(number.label_keys)
    if number.superscript_is_lost:
        return {number.power_text}
    backed_keys = _keys_backed_by_value(number.value_text, number.is_percentage, rescale=number.written_with_a_point)
    if number.label_word:
        backed_keys.add(f"{number.label_word} {number.value_text}")  # "a level of 5 dB" backs "level 5"
    return backed_keys.union(number.label_keys)


def _keys_backed_by_value(value_text: str, is_percentage: bool, *, rescale: bool) -> set[str]:
    """The claim numbers a stated value backs, each with the sign the value is stated with: the same value, written as
    a percentage or not; and, with `rescale` (the value is written with a point, or is a percentage), the same
    quantity rescaled between a fraction no larger than 1 and a percentage when the fraction is not a whole number
    (0.924 <-> 92.4%, 1.0 -> 100%; never 1 <-> 100%)."""
    unsigned_value_text = value_text.lstrip("+-")
    if is_unreadable_number(unsigned_value_text):
        return set()
    sign = value_text.removesuffix(unsigned_value_text)
    backed_keys = {unsigned_value_text, unsigned_value_text + PERCENT_SUFFIX}
    try:
        value = NUMBER_ARITHMETIC.create_decimal(unsigned_value_text)
    except InvalidOperation:
        return {sign + key for key in backed_keys}
    if is_percentage and value <= PERCENT_SCALE:
        fraction = value.scaleb(-2, NUMBER_ARITHMETIC)
        if fraction != fraction.to_integral_value():
            backed_keys.add(strip_trailing_zeros(format(fraction, "f")))
    if rescale and not is_percentage and value <= 1:
        backed_keys.add(strip_trailing_zeros(format(value.scaleb(2, NUMBER_ARITHMETIC), "f")) + PERCENT_SUFFIX)
    return {sign + key for key in backed_keys}


def _iterate_claim_numbers(text: str) -> Iterator[StatedNumber]:
    """The numbers and labels of a claim, each in its plain reading; passage ids and list markers are left out."""
    text_without_markers = _blank_enumeration_markers(PASSAGE_ID_TOKEN_PATTERN.sub(" ", text))
    return (number for number in iterate_stated_numbers(text_without_markers) if number.is_certain)


def find_numbers_needing_evidence(text: str) -> list[str]:
    """Numbers stated in `text` that must be supported, normalized ('1,000' -> '1000', '−3' -> '-3', '.5' -> '0.5',
    '45 %' -> '45%', '1e-4' -> '0.0001', '1e6' -> '10^6'); a label of two or three digits with its word ('step 500')."""
    return list(
        dict.fromkeys(number.key for number in _iterate_claim_numbers(text) if not number.is_checked_as_label_only)
    )


def find_unbacked_numbers(stated_text: str, backed_numbers: AbstractSet[str]) -> list[str]:
    """The numbers of a claim that its cited passages do not state, normalized as find_numbers_needing_evidence does;
    `backed_numbers` holds what those passages back (find_numbers_backed_by_passage). A one-digit label ("level 5")
    is among them when the passages number the same word, but never so."""
    unbacked_numbers: list[str] = []
    for number in _iterate_claim_numbers(stated_text):
        if number.label_keys and number.label_keys[-1] in backed_numbers:
            continue
        if number.is_checked_as_label_only:
            is_unbacked = number.label_word in backed_numbers
        else:
            is_unbacked = not number_is_backed(number.key, backed_numbers)
        if is_unbacked:
            unbacked_numbers.append(number.key)
    return list(dict.fromkeys(unbacked_numbers))


def number_is_backed(number: str, backed_numbers: AbstractSet[str]) -> bool:
    """True if the claim number `number` (from find_numbers_needing_evidence) is among `backed_numbers` (from
    find_numbers_backed_by_passage). Their signs must not contradict: a number without one agrees with either."""
    unsigned_number = number.lstrip("+-")
    same_numbers = (number, unsigned_number) if number != unsigned_number else (number, f"+{number}", f"-{number}")
    if any(same_number in backed_numbers for same_number in same_numbers):
        return True
    label_word, _, label_number = number.rpartition(" ")
    if label_word:
        return len(label_number) > 1 and number_is_backed(label_number, backed_numbers)
    expanded_number = _expand_power(number)
    return expanded_number != number and number_is_backed(expanded_number, backed_numbers)


def _expand_power(number: str) -> str:
    """'3×10^5' -> '300000', '-10^6%' -> '-1000000%'; any other number unchanged."""
    power_match = POWER_KEY_PATTERN.fullmatch(number)
    if power_match is None:
        return number
    value_text = normalize_number_text(f"{power_match['mantissa'] or '1'}e{power_match['exponent']}")
    return power_match["sign"] + value_text + power_match["percent"]


def number_value_text(number: str) -> str:
    """The digits of a normalized number, without its sign, percent sign or label word, a power written out:
    '-92.4%' -> '92.4', '10^6' -> '1000000', 'step 500' -> '500'."""
    return _expand_power(number.rpartition(" ")[2]).lstrip("+-").removesuffix(PERCENT_SUFFIX)


def find_first_position_stating_any_of(text: str, numbers: Iterable[str]) -> int | None:
    """Where `text` first states, in digits, a value that backs one of the claim numbers `numbers`."""
    wanted_numbers = set(numbers)
    for stated_number in iterate_stated_numbers(text):
        backed_keys = _keys_backed_by(stated_number)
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
    if next(_iterate_claim_numbers(stated_text), None) is None:
        return []
    stated_numbers = find_numbers_needing_evidence(stated_text)
    if stated_numbers and not cited_passage_ids:
        return [f"{where}: states {', '.join(stated_numbers)} but cites no passage"]
    unreadable_numbers = [number for number in stated_numbers if is_unreadable_number(number)]
    if unreadable_numbers:
        return [f"{where}: states {', '.join(unreadable_numbers)}, a number too long or too large to check"]
    evidence_numbers: set[str] = set()
    for passage_id in cited_passage_ids:
        evidence_numbers |= find_numbers_backed_by_passage(passage_text_by_id[passage_id])
    unsupported_numbers = find_unbacked_numbers(stated_text, evidence_numbers)
    if unsupported_numbers:
        return [
            (
                f"{where}: {count_noun(len(unsupported_numbers), 'number')} {', '.join(unsupported_numbers)} {choose_by_count(len(unsupported_numbers), 'does', 'do')} not occur in the cited {'passage' if len(cited_passage_ids) == 1 else 'passages'} "
                f"{', '.join(cited_passage_ids)}"
            )
        ]
    return []


def find_numbers_backed_by_passage(passage_text: str) -> set[str]:
    """Every claim number the passage backs (see "Numbers" in the module doc): the values it states in digits, in each
    way they can be read and rescaled between a decimal fraction and a percentage; the small counts it states in
    number words, as that count only; and the things it numbers ('level 5'), with their word alone ('level') as the
    sign that it numbers them."""
    backed_numbers: set[str] = set()
    for stated_number in iterate_stated_numbers(passage_text):
        backed_numbers |= _keys_backed_by(stated_number)
        backed_numbers.add(stated_number.label_word)
    for count in iterate_number_words(passage_text):
        backed_numbers.update(count.label_keys if count.is_label else (count.value_text,))
        backed_numbers.add(count.label_word)
    return backed_numbers - {""}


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
        if not number_is_backed(number, _keys_backed_by(stated_number)):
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
