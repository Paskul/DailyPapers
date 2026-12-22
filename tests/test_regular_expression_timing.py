"""Regular expressions over untrusted text run in linear time.

A seed item's note or extra field and the text escaped into Markdown are chosen by others (a shared library, a
paper's authors, a model). A pattern that rescans the text from every start position turns a long run of newlines or
letters into minutes of work, so these inputs must finish quickly and still give the same results as before. The same
holds for the numbers and quotations the evidence checks read in a paper and in an answer.
"""

from __future__ import annotations

import json
import sys
import time

import pytest

from paperwatch.core.seed_records import find_arxiv_id, find_doi
from paperwatch.roles.evidence_checks import check_numbers_occur_in_passages
from paperwatch.roles.quotation_matching import quotation_occurs_in
from paperwatch.security.markdown_safety import defang_web_addresses, escape_untrusted_inline_text
from paperwatch.topics.seeds.csl_json_items import parse_csl_json_export

# A pattern that rescans takes minutes. The linear ones take up to 0.3 s, and 1.3 s was seen on a busy machine. Coverage
# on Python 3.12 traces every line, which makes the same work several times slower.
TIME_BUDGET_SECONDS = 2.0 if sys.gettrace() is None else 5.0


def seconds_taken(function, *arguments) -> float:
    started = time.process_time()  # processor time: other programs on a busy machine do not count
    function(*arguments)
    return time.process_time() - started


@pytest.mark.parametrize("newline_count", [40_000, 400_000])
def test_a_seed_note_of_many_newlines_is_scanned_quickly(newline_count):
    export = json.dumps([{"id": "x", "title": "A paper", "note": "\n" * newline_count + "DOI: 10.1234/abc"}]).encode()
    assert seconds_taken(parse_csl_json_export, export, "file") < TIME_BUDGET_SECONDS
    assert seconds_taken(find_doi, None, "\n \n" * newline_count) < TIME_BUDGET_SECONDS


@pytest.mark.parametrize(
    ("note", "doi", "arxiv_id"),
    [
        ("DOI: 10.1234/abc", "10.1234/abc", None),
        ("  doi : 10.1234/abc  \r\nArXiv ID: 2401.01234v2\r\n", "10.1234/abc", "2401.01234v2"),
        ("first line\n\tarXiv: 2401.01234\nlast line", None, "2401.01234"),
        ("text DOI: 10.1234/abc in a sentence", None, None),
    ],
)
def test_identifier_lines_are_read_as_before(note, doi, arxiv_id):
    assert find_doi(None, note) == doi
    assert find_arxiv_id(note) == arxiv_id


@pytest.mark.parametrize("token_length", [50_000, 500_000])
def test_a_long_token_is_defanged_and_escaped_quickly(token_length):
    for token in ("a" * token_length, "a1" * (token_length // 2), "a" * token_length + "://x"):
        assert seconds_taken(escape_untrusted_inline_text, token) < TIME_BUDGET_SECONDS


@pytest.mark.parametrize(
    ("text", "defanged"),
    [
        ("see https://x.example now", "see https[:]//x.example now"),
        ("_ftp://x_ and (file:///etc)", "_ftp[:]//x_ and (file[:]///etc)"),
        ("1https://x", "1https[:]//x"),
        ("git+ssh://host", "git+ssh[:]//host"),
        ("ratio 3:1 and a: //b", "ratio 3:1 and a: //b"),
        ("visit www.x.example or a@b.example", "visit www[.]x.example or a[@]b.example"),
    ],
)
def test_every_web_address_is_still_defanged(text, defanged):
    assert defang_web_addresses(text) == defanged


@pytest.mark.parametrize(
    "piece",
    ["1", "1 ", "1,", "1, 000", "1.", "1x", "1e", "1e - ", "10 ", "10^", "10-", "1 × 10", "⁰", "[1", "[1,", "a-"]
    + ["level ", "level 1 to ", "levels 1 to 50, ", " ", "'", "^", "̸ "],
)
def test_a_long_run_of_number_like_text_is_checked_quickly(piece):
    text = piece * (30_000 // len(piece))
    assert seconds_taken(check_numbers_occur_in_passages, text, ["P1"], {"P1": text}, "claim") < TIME_BUDGET_SECONDS
    assert seconds_taken(quotation_occurs_in, "some quoted words", text) < TIME_BUDGET_SECONDS
    assert seconds_taken(quotation_occurs_in, text, f"{text} and more") < TIME_BUDGET_SECONDS
