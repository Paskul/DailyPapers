"""A quotation counts when it holds the passage's own words, however the PDF extraction and the model spelled them.

Spacing, hyphenation, ligatures, the code of a sign and a left-out citation mark may differ. Whatever changes the
meaning may not: a digit, a decimal point, a minus, a missing "not", a bracket that is no citation, or a quotation
that starts or ends inside a word or a number.
"""

from __future__ import annotations

import pytest

from paperwatch.roles.answer_salvage import CorrectionLog, NumberSources, fix_finding_citations
from paperwatch.roles.evidence_checks import check_excerpt_matches_passage
from paperwatch.roles.quotation_matching import count_quoted_words, quotation_occurs_in


@pytest.mark.parametrize(
    ("quotation", "passage"),
    [
        # Spacing
        ("reaches 94.2±0.3% on the test set", "Our model reaches 94.2 ± 0.3% on the test set."),
        ("the value f(x) grows with depth", "Here the value f (x) grows with depth."),
        ("costs O(n^2) time per step", "The search costs O(n2 ) time per step."),
        ("we train on 10,000 images", "In total we train on 10, 000 images."),
        ("we train on 10000 images", "In total we train on 10 000 images."),
        ("uses 1,281 labelled pairs", "The set uses 1, 281 labelled pairs."),
        # Hyphenation, ligatures, accents
        ("a different method works well", "We show that a differ- ent method works well."),
        ("a well-known method works", "We show that a wellknown method works."),
        ("the final efficiency is high", "Overall the ﬁnal eﬃciency is high."),
        ("a naïve baseline by Poincaré", "We use a na¨ıve baseline by Poincare´ here."),
        # The same sign in another code
        ("a rate of 1 x 10^-4 is used", "In all runs a rate of 1 × 10−4 is used."),
        ("holds for x <= 5 and y >= 3", "The bound holds for x ≤ 5 and y ≥ 3 only."),
        ("a change of -3.2 points", "We see a change of −3.2 points."),
        ("scores of 3-5 are common", "Overall scores of 3–5 are common."),
        ("we train for 10^6 steps", "Then we train for 106 steps."),
        # Citation marks
        ("the approach of Smith et al. is faster", "We find the approach of Smith et al. [12] is faster."),
        ("both methods fail on long inputs", "As both methods [3, 14] fail on long inputs [5-7], we stop."),
        ("both methods [3, 14] fail", "As both methods [3, 14] fail on long inputs, we stop."),
        # Dots the passage itself has
        ("for robots 1, 2, ..., N the plan is checked", "Here, for robots 1, 2, ..., N the plan is checked."),
        # A footnote number glued to the last word
        ("this improves the accuracy", "We see that this improves the accuracy2 of all models."),
    ],
)
def test_a_quotation_may_differ_in_what_extraction_and_typing_change(quotation, passage):
    assert check_excerpt_matches_passage(quotation, "P1", passage, "results[1]") == []


@pytest.mark.parametrize(
    ("quotation", "passage"),
    [
        # Digits, points and signs
        ("reaches 94.3% on the test set", "Our model reaches 94.2% on the test set."),
        ("reaches 9.42% on the test set", "Our model reaches 94.2% on the test set."),
        ("reaches 942% on the test set", "Our model reaches 94.2% on the test set."),
        ("reaches 94.2 on the test set", "Our model reaches 94.2% on the test set."),
        ("a change of 3.2 points", "We see a change of −3.2 points."),
        ("a change of -3.2 points", "We see a change of 3.2 points."),
        ("a rate of 1 × 10^4 is used", "In all runs a rate of 1 × 10−4 is used."),
        ("we train for 106 steps", "Then we train for 10^6 steps."),
        ("we compare 37 and 5 runs", "Here we compare 3 7 and 5 runs."),
        ("runs 1 281 and 768 pairs", "The set runs 1281768 pairs."),
        ("holds for a < b and c", "The bound holds for a > b and c."),
        ("where p = 0.05 is the level", "We test where p ≠ 0.05 is the level."),
        # Words
        ("it does improve the loss", "We find it does not improve the loss."),
        ("the loss is flat", "We find the loss is not flat."),
        # Brackets the sentence needs
        ("values in are drawn at random", "The values in [0.1, 0.9] are drawn at random."),
        ("drawn from the range at random", "They are drawn from the range [1, 10] at random."),
        ("the approach of Smith [13] is faster", "We find the approach of Smith [12] is faster."),
        # Cut words and numbers
        ("able to solve the task", "The model is unable to solve the task."),
        ("linear models of the data", "We fit non-linear models of the data."),
        ("4.2% on the test set", "Our model reaches 94.2% on the test set."),
        ("2% on the test set", "Our model reaches 94.2% on the test set."),
        ("3.2 points on the test set", "It changes by −3.2 points on the test set."),
        ("a learning rate of 10", "We use a learning rate of 10−4 here."),
        ("our model reaches 94", "Here our model reaches 94.2% on the test set."),
    ],
)
def test_a_quotation_with_another_meaning_is_rejected(quotation, passage):
    (problem,) = check_excerpt_matches_passage(quotation, "P1", passage, "results[1]")
    assert "does not occur in passage P1" in problem


def test_a_quotation_that_leaves_words_out_is_told_to_be_contiguous():
    (problem,) = check_excerpt_matches_passage(
        "the loss ... is flat", "P1", "We find the loss of the model is flat.", "results[1]"
    )
    assert "one contiguous quotation" in problem


def test_a_later_whole_occurrence_counts_when_the_first_one_is_cut():
    passage = "It is unable to solve the task alone, but able to solve the task with help."
    assert quotation_occurs_in("able to solve the task with help", passage)
    assert quotation_occurs_in("able to solve the task", passage)


def test_signs_without_words_are_no_quotation():
    assert count_quoted_words("( ) , - ;") == 0
    assert not quotation_occurs_in("( ) , -", "a ( ) , - b")
    assert check_excerpt_matches_passage("loss ( ) , -", "P1", "the loss ( ) , - is flat", "results[1]")


def test_a_quotation_with_other_spacing_moves_to_the_passage_that_holds_it():
    passage_text_by_id = {
        "P1": "We describe the training procedure for the monitor in detail below.",
        "P2": "Our model reaches 94.2 ± 0.3% on the test set [12] of the benchmark.",
    }
    finding = {
        "claim": "The model reaches 94.2%.",
        "conditions": "",
        "passage_id": "P1",
        "excerpt": "reaches 94.2±0.3% on the test set of the benchmark",
    }
    corrected_finding = fix_finding_citations(
        finding, "results[1]", passage_text_by_id, NumberSources.from_input(passage_text_by_id, {}), CorrectionLog()
    )
    assert corrected_finding["passage_id"] == "P2"
