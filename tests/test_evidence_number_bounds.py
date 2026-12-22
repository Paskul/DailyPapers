"""Reading a number costs little time and memory whatever the text says.

A paper's text and a model's answer choose the numbers the evidence checks read. A number with too many digits or an
exponent too long or too large is not expanded: it backs nothing, and a claim that states one fails the check with a
reason instead of passing or stopping the job.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

from paperwatch.roles.answer_salvage import NumberSources, split_joined_passage_ids
from paperwatch.roles.evidence_checks import (
    check_numbers_occur_in_passages,
    find_numbers_backed_by_passage,
    find_numbers_needing_evidence,
)
from paperwatch.roles.keyed_evidence import quote_stating_numbers
from paperwatch.roles.stated_numbers import normalize_number_text

HOSTILE_NUMBER_TEXTS = [
    "the error was 1e400000000 and 2e400000000",
    "tiny 1e-400000000",
    "a value of 1e9000000000 here",
    "a value of 1e+400000000 or 1E400000000 or 1e\u2212400000000",
    "a run of " + "9" * 100_000 + " digits",
    "a run of 1" + ",000" * 20_000 + " grouped digits",
]

# Runs in a child process so that a regression costs that process, not the test run: on Linux the address space
# is limited, everywhere the time. The texts reach the child on its standard input: together they are longer than
# the 128 KiB that Linux allows for one command-line argument.
BOUNDED_READING_SCRIPT = textwrap.dedent(
    """
    import json, resource, sys, time, tracemalloc
    try:
        resource.setrlimit(resource.RLIMIT_AS, (1 << 30, resource.RLIM_INFINITY))
    except (ValueError, OSError):
        pass
    from paperwatch.roles.answer_salvage import NumberSources
    from paperwatch.roles.evidence_checks import (
        check_numbers_occur_in_passages, find_numbers_backed_by_passage, find_numbers_needing_evidence,
    )
    from paperwatch.roles.keyed_evidence import quote_stating_numbers
    texts = json.loads(sys.stdin.read())
    tracemalloc.start()
    started = time.perf_counter()
    for text in texts:
        find_numbers_backed_by_passage(text)
        find_numbers_needing_evidence(text)
        check_numbers_occur_in_passages(text, ["P1"], {"P1": text}, "claim")
        NumberSources.from_input({"P1": text}, {}).missing_numbers(text, ["P1"])
        quote_stating_numbers(text, ["1"])
    elapsed = time.perf_counter() - started
    print(json.dumps({"seconds": elapsed, "peak_bytes": tracemalloc.get_traced_memory()[1]}))
    """
)


def test_hostile_numbers_are_read_within_a_time_and_memory_budget():
    import json

    completed = subprocess.run(
        [sys.executable, "-c", BOUNDED_READING_SCRIPT],
        input=json.dumps(HOSTILE_NUMBER_TEXTS),
        capture_output=True,
        text=True,
        timeout=60,
        env=os.environ.copy(),
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    measurement = json.loads(completed.stdout)
    assert measurement["seconds"] < 2.0
    assert measurement["peak_bytes"] < 16 * 2**20


@pytest.mark.parametrize("text", HOSTILE_NUMBER_TEXTS)
def test_a_number_outside_the_reading_bounds_backs_nothing(text):
    backed = find_numbers_backed_by_passage(text)
    assert all(len(key) < 64 for key in backed)
    assert not any(key.lstrip("+-").startswith(("1e", "2e", "999", "1000")) for key in backed)


@pytest.mark.parametrize("text", HOSTILE_NUMBER_TEXTS)
def test_a_claim_stating_a_number_outside_the_reading_bounds_fails_even_against_its_own_words(text):
    problems = check_numbers_occur_in_passages(text, ["P1"], {"P1": text}, "claim")
    assert problems
    assert "too long or too large to check" in problems[0]
    assert len(problems[0]) < 300


def test_the_citation_correction_never_cites_a_passage_for_an_unreadable_number():
    claim = "the error was 1e400000000"
    sources = NumberSources.from_input({"P1": claim, "P2": "nothing here"}, {})
    missing = sources.missing_numbers(claim, ["P2"])
    assert missing
    assert not any(sources.states(passage_id, number) for passage_id in ("P1", "P2") for number in missing)
    assert quote_stating_numbers(claim + " and more words follow.", missing) is None


@pytest.mark.parametrize(
    ("number_text", "normalized"),
    [
        ("2.5e-3", "0.0025"),
        ("1e3", "1000"),
        ("1e-300", "0." + "0" * 299 + "1"),
        ("1" * 40, "1" * 40),
        ("0.1234567890123456789012345678901234567", "0.1234567890123456789012345678901234567"),
    ],
)
def test_numbers_within_the_reading_bounds_are_read_exactly(number_text, normalized):
    assert normalize_number_text(number_text) == normalized


def test_a_long_fraction_backs_its_percentage_exactly():
    fraction = "0.1234567890123456789012345678901234567"
    assert "12.34567890123456789012345678901234567%" in find_numbers_backed_by_passage(f"recall {fraction}")
    assert find_numbers_needing_evidence("recall 12.34567890123456789012345678901234567%") == [
        "12.34567890123456789012345678901234567%"
    ]


def test_a_passage_id_range_with_a_huge_number_is_not_a_citation():
    assert split_joined_passage_ids("P1-P" + "9" * 5000, {"P1": "text"}) is None
