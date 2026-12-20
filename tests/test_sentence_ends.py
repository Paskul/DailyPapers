"""A renderer ends a sentence after untrusted text only where the text does not already end one."""

from __future__ import annotations

import pytest

from paperwatch.rendering.notes import SelectedReview, _render_finding
from paperwatch.rendering.sentence_ends import sentence_terminator


@pytest.mark.parametrize(
    ("raw_text", "terminator"),
    [
        ("three of nine trained annotators", "."),
        ("three of nine trained annotators.", ""),
        ("three of nine trained annotators. ", ""),
        ("is the guarantee sound?", ""),
        ("it holds!", ""),
        ("as stated (see Table 2).", ""),
        ("as stated (see Table 2)", "."),
        ("the authors call it “sound.”", ""),
        ("and so on…", ""),
        ("version 1.2", "."),
    ],
)
def test_a_full_stop_is_added_only_where_the_text_does_not_end_a_sentence(raw_text, terminator):
    assert sentence_terminator(raw_text) == terminator


def selected_review_without_passages() -> SelectedReview:
    return SelectedReview(
        rank=1,
        paper={},  # type: ignore[arg-type]  # only the evidence passages are read here
        review={},  # type: ignore[arg-type]
        review_content={},
        paper_aliases=[],
        topic_assessments=[],
    )


@pytest.mark.parametrize(
    "conditions",
    ["Each label was produced by three of nine trained annotators.", "Each label was produced by three annotators"],
)
def test_a_result_note_never_prints_two_full_stops_after_its_conditions(conditions):
    finding = {"claim": "Agreement was high.", "conditions": conditions, "passage_id": "P29", "excerpt": "e f g"}
    line = _render_finding(finding, selected_review_without_passages())
    assert ".." not in line
    assert "annotators. `P29`" in line
