"""A claim's number is compared by its value, whatever spelling it has on either side, and a label is no value.

PDF extraction prints 10,000 as "10, 000", loses the superscript of 10^6 ("106") and writes a minus sign as "−"; a
model writes "1e-4" for "1 × 10−4". Such a number is found. A changed digit, a moved decimal point, a swapped sign, or
a number that only a label of the passage has ("Table 7", "step 500") is not. See stated_numbers and "Numbers" in
evidence_checks.
"""

from __future__ import annotations

import pytest

from paperwatch.roles.answer_salvage import CorrectionLog, NumberSources, fix_statement_citations
from paperwatch.roles.evidence_checks import (
    check_numbers_occur_in_passages,
    find_numbers_needing_evidence,
    number_value_text,
)
from paperwatch.roles.keyed_evidence import quote_stating_numbers


def is_backed(claim: str, *passages: str) -> bool:
    passage_text_by_id = {f"P{number}": passage for number, passage in enumerate(passages, start=1)}
    return check_numbers_occur_in_passages(claim, list(passage_text_by_id), passage_text_by_id, "claim") == []


ONE_TEN_THOUSANDTH = ["1e-4", "10^-4", "10^{-4}", "10⁻⁴", "1 × 10−4", "1 x 10^-4", "1 \\times 10^{-4}", "0.0001"]


@pytest.mark.parametrize("passage_spelling", [*ONE_TEN_THOUSANDTH, "10−4", "10 −4", "1 · 10−4", "1e − 4", "0.01%"])
@pytest.mark.parametrize("claim_spelling", ONE_TEN_THOUSANDTH)
def test_a_power_of_ten_is_the_same_number_in_every_spelling(claim_spelling, passage_spelling):
    assert is_backed(f"a rate of {claim_spelling} is used", f"We use a rate of {passage_spelling} in all runs.")


@pytest.mark.parametrize("passage_spelling", [*ONE_TEN_THOUSANDTH, "10−4"])
@pytest.mark.parametrize("claim_spelling", ["1e-5", "1e-3", "1e4", "10^4", "3e-4", "-4", "104", "0.001"])
def test_another_power_of_ten_is_refused(claim_spelling, passage_spelling):
    assert not is_backed(f"a rate of {claim_spelling} is used", f"We use a rate of {passage_spelling} in all runs.")


@pytest.mark.parametrize(
    ("claim", "passage"),
    [
        ("10,000 images", "We train on 10, 000 images."),
        ("10,000 images", "We train on 10 000 images."),
        ("1,281 pairs", "We label 1, 281 pairs."),
        ("1,024,768 pairs", "We label 1, 024, 768 pairs."),
        ("12,810 documents", "The corpus holds 12 810 documents."),
        ("up to 5x faster", "Our method gives a 3-5x speedup."),
        ("at least 3x faster", "Our method gives a 3–5× speedup."),
        ("models of 7B to 13B", "We use models of 7B-13B parameters."),
        ("images of 224 pixels", "We use images of 224x224 pixels."),
        ("a gain of 3.2 points", "It changes by −3.2 points."),
        ("a gain of +3.2 points", "It improves by 3.2 points."),
        ("3 million steps", "We train for 3 × 10^6 steps."),
        ("batch sizes of 16 and 64", "We try batch sizes [16, 32, 64]."),
        ("runs in O(n^2) time at 3 m s^{-1}", "It runs in O(n2 ) time at 3 m s−1."),
    ],
)
def test_the_same_number_in_the_spelling_of_a_pdf_is_found(claim, passage):
    assert is_backed(claim, passage)


@pytest.mark.parametrize(
    ("passage", "backed_claims", "refused_claim"),
    [
        ("Loss at 10 −4 dB", ["10 runs", "−4 dB", "a loss of 1e-4"], "14 dB"),
        ("From 10-12 runs", ["10 runs", "12 runs", "a loss of 1e-12"], "11 runs"),
        ("Sizes 1, 281", ["1 pair", "281 pairs", "1,281 pairs"], "128 pairs"),
    ],
)
def test_a_text_that_can_be_read_in_two_ways_backs_both_readings(passage, backed_claims, refused_claim):
    assert all(is_backed(claim, passage) for claim in backed_claims)
    assert not is_backed(refused_claim, passage)


@pytest.mark.parametrize(
    ("claim", "passage"),
    [
        ("an accuracy of 94.3%", "The accuracy is 94.2%."),  # a changed digit
        ("an accuracy of 9.42%", "The accuracy is 94.2%."),  # a moved point
        ("an accuracy of 942%", "The accuracy is 94.2%."),
        ("a change of +3.2 points", "It changes by −3.2 points."),  # a swapped sign
        ("a change of −3.2 points", "It changes by +3.2 points."),
        ("100,000 images", "We train on 10, 000 images."),
        ("1,000 images", "We train on 10, 000 images."),
        ("10 images", "We train on 10, 000 images."),
        ("35x faster", "Our method gives a 3-5x speedup."),
        ("4x faster", "Our method gives a 3-5x speedup."),
        ("images of 256 pixels", "We use images of 224x224 pixels."),
        ("27 robots", "Earlier work [27] uses robots."),
        ("2 robots", "The search runs in O(n^2) time."),
        ("2^10 robots", "We use 210 robots."),
    ],
)
def test_a_changed_number_is_refused_in_every_spelling(claim, passage):
    assert not is_backed(claim, passage)


@pytest.mark.parametrize(
    ("claim", "passage", "is_accepted"),
    [
        ("10^6 steps", "We train for 106 steps.", True),
        ("10⁶ steps", "We train for 106 steps.", True),
        ("1e6 steps", "We train for 106 steps.", True),
        ("3 × 10^5 steps", "We train for 3 × 105 steps.", True),
        ("106 steps", "We train for 106 steps.", True),
        ("1,000,000 steps", "We train for 106 steps.", False),  # the claim does not write the power it restores
        ("10^5 steps", "We train for 106 steps.", False),
        ("10^6 steps", "We train for 1060 steps.", False),
        ("10^6 steps", "We train for 2106 steps.", False),
        ("10^6 steps", "We train for 10.6 steps.", False),
        ("10^5 steps", "We train for 3 × 105 steps.", False),
        ("2 × 10^5 steps", "We train for 3 × 105 steps.", False),
    ],
)
def test_a_superscript_the_extraction_lost_may_be_restored_as_that_power_only(claim, passage, is_accepted):
    assert is_backed(claim, passage) is is_accepted


@pytest.mark.parametrize(
    ("claim", "passage"),
    [
        ("Robust up to noise level 0.9.", "We train at noise level 0.1."),
        ("Significant at level 0.01.", "We test at a significance level of 0.05."),
        ("The target is reached at step 12.5.", "Accuracy rose in every round."),
        ("It converges in phase 95.5.", "The policy converges after a long phase."),
        ("It converges at step 600.", "The loss is flat at step 500."),
        ("At level 5 the robot stops.", "At level 3 the robot stops."),
        ("Case 7 is easy.", "Cases 1 to 5 are easy."),
        ("At level 4 the robot stops.", "The robot stops at level three."),
        ("At level 5 the robot stops.", "We add noise of level 0.1."),
        ("Stage 1% of runs", "Stage 1 of the runs"),
        ("The gain in round 2.5", "The gain in round 2"),
    ],
)
def test_a_number_after_a_label_word_is_refused_when_the_passage_has_another(claim, passage):
    assert not is_backed(claim, passage)


@pytest.mark.parametrize(
    ("claim", "passage"),
    [
        ("We use 7 robots.", "Table 7 lists the robots."),
        ("It takes 3.1 seconds.", "Section 3.1 gives the time in seconds."),
        ("We test 12 scenarios.", "Scenario 12 is the hardest one."),
        ("It takes 500 seconds.", "The loss is flat at step 500."),
        ("We test 4 robots.", "Levels 2 to 6 use robots."),
        ("We use 2 robots.", "Phase two uses robots."),
        ("We use 3 robots.", "Section three describes the robots."),
    ],
)
def test_a_label_of_the_passage_never_backs_a_value(claim, passage):
    assert not is_backed(claim, passage)


@pytest.mark.parametrize(
    ("claim", "passage"),
    [
        ("Tested at a significance level of 0.05.", "We test at significance level 0.05."),
        ("Tested at significance level 0.05.", "We test at a significance level of 0.05."),
        ("The loss is flat at step 500.", "At step 500 the loss is flat."),
        ("The loss is flat at step 500.", "The loss is flat after 500 steps."),
        ("At level 3 the robot stops.", "The robot stops at level three."),
        ("Case 3 is easy.", "Cases 1 to 5 are easy."),
        ("Level 2 is easy.", "Levels 1, 2 and 3 are easy."),
        ("At level 5 the robot stops.", "At a noise level of 5 dB the robot stops."),
        ("3 robots fail.", "In this case 3 robots fail."),
        ("3 robots fail.", "In this case three robots fail."),
        ("3 robots fail.", "In all cases three robots fail."),
        ("Table 3, Eq. (4) and Section 3.1 show it.", "Nothing is numbered here."),
        ("Step 2 is slow.", "Nothing is numbered here."),
        ("Case 1 is slow.", "In this case 3 robots fail."),
    ],
)
def test_a_true_label_and_a_value_after_a_label_word_pass(claim, passage):
    assert is_backed(claim, passage)


def test_a_claim_of_labels_alone_needs_no_citation():
    assert check_numbers_occur_in_passages("Step 2 is shown in Table 3.", [], {}, "claim") == []
    assert check_numbers_occur_in_passages("It ends at step 500.", [], {}, "claim")


@pytest.mark.parametrize(
    ("stated_text", "expected_numbers", "expected_values"),
    [
        ("trained for 1e6 steps at 1e-4", ["10^6", "0.0001"], ["1000000", "0.0001"]),
        ("a change of −3 × 10^5", ["-3×10^5"], ["300000"]),
        ("flat at step 500 of phase 2", ["step 500"], ["500"]),
        ("Section 3.1 and level 0.5", ["0.5"], ["0.5"]),
        ("split 80-10-10 on 10-4-2021", ["80", "10", "4", "2021"], ["80", "10", "4", "2021"]),
    ],
)
def test_the_numbers_of_a_claim_are_named_as_it_writes_them(stated_text, expected_numbers, expected_values):
    numbers = find_numbers_needing_evidence(stated_text)
    assert numbers == expected_numbers
    assert [number_value_text(number) for number in numbers] == expected_values


def test_the_citation_correction_finds_the_passage_with_the_label_or_the_other_spelling():
    passage_text_by_id = {
        "P1": "We test three robots at levels 1 to 3 of the course.",
        "P2": "At level 5 of the course the robots stop in all runs.",
        "P3": "The corpus of the course holds 10, 000 documents.",
    }
    sources = NumberSources.from_input(passage_text_by_id, {})
    for statement, expected_passage_id in (
        ("The robots stop at level 5.", "P2"),
        ("The corpus holds 10,000 documents.", "P3"),
    ):
        assert sources.missing_numbers(statement, ["P1"])
        corrected_statement = fix_statement_citations(
            {"statement": statement, "evidence_status": "supported", "supporting_passage_ids": ["P1"]},
            "assumptions[1]",
            6,
            passage_text_by_id,
            sources,
            CorrectionLog(),
        )
        assert corrected_statement["supporting_passage_ids"] == ["P1", expected_passage_id]


def test_the_host_quotes_the_part_of_a_long_sentence_that_states_a_number_with_a_space_in_it():
    sentence = "The corpus " + "of long and tedious words " * 10 + "holds 10, 000 documents in total."
    quotation = quote_stating_numbers(sentence, ["10000"])
    assert quotation is not None
    assert "10, 000 documents" in quotation
