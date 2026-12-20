"""What the evidence checks accept as "the cited passage states this number" and "this excerpt quotes the passage".

A number is backed only by a passage that states that number: a decimal is never cut to its integer part, a unit
written differently is the same number, a different number with the same unit is not, and a value 100 times larger
or smaller counts only between a percentage and a fraction. The citation correction never backs a number with a
passage these rules, or the small-number rule, would reject. A faithful quotation is accepted despite the ways
extraction and JSON change its spelling.
"""

from __future__ import annotations

import pytest

from paperwatch.pipeline.fulltext.passages import build_abstract_passages
from paperwatch.roles.answer_salvage import (
    CorrectionLog,
    NumberSources,
    choose_passages_for_numbers,
    fix_finding_citations,
    fix_statement_citations,
)
from paperwatch.roles.evidence_checks import (
    check_excerpt_matches_passage,
    check_numbers_occur_in_passages,
    find_numbers_needing_evidence,
)
from paperwatch.roles.evidence_fields import check_finding
from paperwatch.roles.keyed_evidence import KeyedEvidenceCorrections


def number_problems(claim: str, passage: str) -> list[str]:
    return check_numbers_occur_in_passages(claim, ["P1"], {"P1": passage}, "claim")


@pytest.mark.parametrize(
    ("claim", "passage"),
    [
        ("a model with 1.5B parameters", "our model has 1.2B parameters"),
        ("a latency of 12.5ms", "the latency is 12.9ms on average"),
        ("a 3.5x speedup", "achieves a 3.9x speedup over the baseline"),
        ("a learning rate of 2.5e-3", "a learning rate of 2.5e-4"),
        ("trained on 500 GPUs", "we use 5 nodes"),
        ("an accuracy of 5", "an accuracy of 500"),
        ("an accuracy of 92.4", "an accuracy of 0.924"),
        ("a gain of 3.2 points", "a gain of 0.032"),
    ],
)
def test_a_different_number_is_rejected_even_with_a_unit_or_a_hundredfold_scale(claim, passage):
    assert number_problems(claim, passage)


@pytest.mark.parametrize(
    ("claim", "passage"),
    [
        ("a 3.5x speedup", "achieves a 3.5× speedup over the baseline"),
        ("a 3.5× speedup", "achieves a 3.5 x speedup over the baseline"),
        ("a latency of 12.5 ms", "the latency is 12.5ms on average"),
        ("a model with 1.5B parameters", "a model of 1.5 billion parameters"),
        ("an accuracy of 92.4%", "an accuracy of 0.924"),
        ("an accuracy of 0.924", "an accuracy of 92.4%"),
        ("an accuracy of 92.4 percent", "an accuracy of 0.924"),
        ("a gain of 3.2 percentage points", "a gain of 0.032"),
        ("an accuracy of 92.4%", "an accuracy of 92.4 in Table 3"),
        ("p < 0.05", "significant (p<.05)"),
        ("an accuracy of 0.5", "an accuracy of .5 overall"),
        ("10,000 images", "10\u2009000 images"),
        ("10,000 images", "10\u00a0000 images"),
        ("a learning rate of 0.001", "a learning rate of 1e-3"),
        ("three baselines", "3 baselines"),
        ("3 baselines", "three baselines"),
    ],
)
def test_the_same_number_written_another_way_is_accepted(claim, passage):
    assert number_problems(claim, passage) == []


@pytest.mark.parametrize(
    ("stated_text", "expected_numbers"),
    [
        ("Qwen2.5-7B and Llama-3-8B", []),
        ("a 3D scene took 2nd place", []),
        ("version 1.2.3 of the tool", []),
        ("the 7B model", ["7"]),
        ("1.5B parameters", ["1.5"]),
        ("45 % of runs", ["45%"]),
    ],
)
def test_names_versions_and_units_are_read_as_written(stated_text, expected_numbers):
    assert find_numbers_needing_evidence(stated_text) == expected_numbers


CORRECTION_PASSAGES = {
    "P1": "We describe the training procedure for the monitor in detail below.",
    "P2": "Each configuration was run with 5 random seeds on a single node.",
    "P3": "The final model has 1.2B parameters and was trained for two weeks.",
    "P4": "The study recruited 60 participants from two universities.",
}


def test_the_citation_correction_does_not_back_a_number_with_a_passage_that_states_another():
    sources = NumberSources.from_input(CORRECTION_PASSAGES, {})
    corrections = CorrectionLog()
    statement = {
        "statement": "The authors train 500 monitor models.",
        "evidence_status": "supported",
        "supporting_passage_ids": ["P1"],
    }
    corrected_statement = fix_statement_citations(
        statement, "assumptions[1]", 6, CORRECTION_PASSAGES, sources, corrections
    )
    finding = {
        "claim": "The model has 1.5B parameters.",
        "conditions": "",
        "passage_id": "P1",
        "excerpt": "describe the training procedure",
    }
    corrected_finding = fix_finding_citations(finding, "results[1]", CORRECTION_PASSAGES, sources, corrections)
    assert corrected_statement["supporting_passage_ids"] == ["P1"]
    assert "number_passage_ids" not in corrected_finding
    assert corrections.added_citations == []
    assert check_finding(corrected_finding, CORRECTION_PASSAGES, "results[1]")


def test_a_lone_passage_stating_a_small_number_in_another_sense_is_not_cited():
    sources = NumberSources.from_input(CORRECTION_PASSAGES, {})
    assert choose_passages_for_numbers(["60"], "The monitor was trained for 60 epochs.", ["P1"], sources, 3) is None
    assert choose_passages_for_numbers(["60"], "The study had 60 participants.", ["P1"], sources, 3) == ["P4"]


def test_the_writer_correction_does_not_quote_a_passage_that_states_another_number():
    passage_text_by_key = {
        "r_1#P1": "We describe the training procedure for the monitor in detail below.",
        "r_1#P3": "The final model has 1.2B parameters and was trained for two weeks.",
    }
    corrections = KeyedEvidenceCorrections(passage_text_by_key, ["r_1"], maximum_evidence_per_statement=3)
    evidence = [{"review_id": "r_1", "passage_id": "P1", "excerpt": "describe the training procedure"}]
    claim = "The model has 1.5B parameters."
    corrected_evidence = corrections.add_number_evidence(claim, evidence, "reasons[1]", {"r_1"})
    assert corrected_evidence == evidence
    assert corrections.claim_problem(claim, corrected_evidence, "reasons[1]", 400)


def excerpt_problems(excerpt: str, passage: str) -> list[str]:
    return check_excerpt_matches_passage(excerpt, "P1", passage, "results[1]")


@pytest.mark.parametrize(
    ("excerpt", "passage"),
    [
        ("a well-known state-of-the-art method", "We use a wellknown state-of-theart method and monitor results."),
        ("“the monitor rejected all 37 plans”", "In 200 episodes the monitor rejected all 37 plans that blocked."),
        ("‘the monitor rejected all 37 plans’", "In 200 episodes the monitor rejected all 37 plans that blocked."),
        ("the so-called 'oracle' setting is used", 'We call this the so-called "oracle" setting is used here.'),
        ("the so-called “oracle” setting is used", 'We call this the so-called "oracle" setting is used here.'),
        ("the difference is significant (p<0.05)", "Overall the difference is significant (p<.05) for all runs."),
        ("we collect 10,000 images", "In total we collect 10,000 images."),
        ("we collect 10\u2009000 images", "In total we collect 10000 images."),
    ],
)
def test_a_faithful_quotation_is_accepted(excerpt, passage):
    assert excerpt_problems(excerpt, passage) == []


@pytest.mark.parametrize(
    ("excerpt", "passage"),
    [
        ("the monitor rejected all 38 plans", "In 200 episodes the monitor rejected all 37 plans that blocked."),
        ("we collect 1,000 images", "In total we collect 10,000 images."),
        ("the monitor accepted all plans", "In 200 episodes the monitor rejected all 37 plans that blocked."),
        ("runs 1020 in total", "We report runs 10-20 in total for each setting."),
    ],
)
def test_a_changed_quotation_is_still_rejected(excerpt, passage):
    assert excerpt_problems(excerpt, passage)


def test_a_passage_keeps_a_thousands_group_split_by_a_thin_space_as_one_number():
    (passage,) = build_abstract_passages("A title", "We collect 10\u2009000 images and 2\u00a0500 labels.")
    assert passage.text == "We collect 10000 images and 2500 labels."
    assert number_problems("10,000 images and 2,500 labels", passage.text) == []


@pytest.mark.parametrize(
    ("claim", "passage"),
    [
        ("The model reaches 100% recall on the benchmark.", "We evaluate one retrieval model on the benchmark."),
        ("The method has 0% failure rate.", "We report zero-shot results."),
        ("Accuracy is 100%.", "Results are shown in Table 1."),
        ("Accuracy is 100%.", "We ran the method once with 1 seed."),
        ("Error is reduced by 50%.", "Half of the samples were used."),
        ("The method is 2x faster.", "The method is twice as fast."),
        ("It uses 100 samples.", "It uses hundreds of samples."),
        ("Accuracy is 30%.", "Accuracy is thirty percent."),
        ("We use 3 models.", "Section 3 describes the models."),
        ("We use 7 pages.", "See page 7 for the models."),
        ("The model has 1 layer.", "The model reaches 100% accuracy."),
    ],
)
def test_a_number_word_a_whole_number_or_a_label_never_backs_another_value(claim, passage):
    assert number_problems(claim, passage)


@pytest.mark.parametrize(
    "statement",
    [
        "Recall across all tasks 99.7% and settings 12.5x faster",
        "It beats the baseline by v 45 points.",
        "The accuracy under conditions 97.3% holds.",
    ],
)
def test_only_real_labels_are_exempt_on_the_claim_side(statement):
    assert number_problems(statement, "We evaluate the method.")


@pytest.mark.parametrize(
    ("claim", "passage"),
    [
        ("an accuracy of 87%", "an accuracy of 0.87 on the test set"),
        ("a success rate of 100%", "a success rate of 1.0 across runs"),
        ("an accuracy of 0.87", "an accuracy of 87% on the test set"),
        ("evaluated on 3 benchmarks", "evaluated on three benchmarks"),
        ("trained on a 1 node cluster", "trained on a single node"),
        ("As Table 2 shows, accuracy is 91.2%", "Accuracy is 91.2% (Table 2)."),
        ("Accuracy is 91.2% in Table 2", "Table 2: accuracy 91.2 on the benchmark"),
    ],
)
def test_decimal_fractions_small_counts_and_labels_with_their_values_still_pass(claim, passage):
    assert number_problems(claim, passage) == []


def test_the_host_never_quotes_a_passage_for_a_number_it_only_states_through_a_word_or_a_label():
    texts = {
        "r_a#P1": "The study recruited participants. Recall was measured on the benchmark for one model.",
        "r_a#P2": "Results for recall are in Table 1 and Section 100.",
        "r_b#P1": "Background on retrieval systems and their history.",
    }
    corrections = KeyedEvidenceCorrections(texts, ["r_a", "r_b"], 3)
    evidence = [{"review_id": "r_b", "passage_id": "P1", "excerpt": "Background on retrieval systems"}]
    claim = "The model reaches 100% recall on the benchmark."
    assert corrections.add_number_evidence(claim, evidence, "overview", {"r_a", "r_b"}) == evidence
    assert corrections.added_citations == []
    assert corrections.claim_problem(claim, evidence, "overview", 1600)


def test_a_host_quotation_states_the_number_it_is_attached_to():
    texts = {
        "r_a#P1": "Intro words here. Recall reached 0.87 on the held-out benchmark set.",
        "r_b#P1": "Background on retrieval systems and their history.",
    }
    corrections = KeyedEvidenceCorrections(texts, ["r_a", "r_b"], 3)
    evidence = [{"review_id": "r_b", "passage_id": "P1", "excerpt": "Background on retrieval systems"}]
    claim = "Recall reached 87% on the benchmark."
    corrected = corrections.add_number_evidence(claim, evidence, "overview", {"r_a", "r_b"})
    assert [item["passage_id"] for item in corrected] == ["P1", "P1"]
    assert "0.87" in corrected[1]["excerpt"]
    assert corrections.claim_problem(claim, corrected, "overview", 1600) == ""
