"""A paper is recorded as read in full only when the reading covered it, and a direct reading respects its limit.

* headings that were not recognized (all but "References") leave the structure unknown: every section is required,
  and a reading that leaves sections unread is partial_text, with the reasons in the record and the note;
* front matter is optional only up to FRONT_MATTER_MAXIMUM_CHARACTERS;
* the reviewer reads the passages directly only when the whole readable text is within the single-pass limit;
* a text with no readable passage never reaches a model: the abstract is read instead, with the reason recorded.
"""

from __future__ import annotations

import json

from conftest import build_in_process_app
from test_evidence_reading import PARAGRAPH_FILLER, add_paper, drain

from paperwatch.pipeline.fulltext.passages import Passage, SectionKind
from paperwatch.pipeline.reading.reading_plan import (
    COVERAGE_FULL_TEXT,
    COVERAGE_PARTIAL_TEXT,
    FRONT_MATTER_MAXIMUM_CHARACTERS,
    ReadingCapacity,
    plan_full_text_reading,
)

TWO_SECTION_LIMITS = {
    "section_max_characters = 24000": "section_max_characters = 1500",
    "passage_max_characters = 1500": "passage_max_characters = 700",
    "max_sections_per_paper = 10": "max_sections_per_paper = 2",
    "retry_delay_seconds = 600": "retry_delay_seconds = 0",
}


def paper_with_unrecognized_headings() -> str:
    parts = ["Runtime Monitoring of Joint Robot Plans\nA. Example"]
    for heading in (
        "Problem Setting and Our Proposed Monitor",
        "Warehouse Experiments and Their Outcomes",
        "What the Monitor Cannot Guarantee",
        "Closing Remarks",
    ):
        parts += [heading, "In 200 warehouse episodes the monitor rejected all 37 plans. " + PARAGRAPH_FILLER * 4]
        parts.append(PARAGRAPH_FILLER * 4)
    parts.append("References\n\n[1] A. Author. A cited paper. 2020.")
    return "\n\n".join(parts)


def test_a_paper_whose_body_headings_were_not_recognized_is_partial_when_sections_stay_unread(tmp_path):
    app = build_in_process_app(tmp_path / "home", config_replacements=TWO_SECTION_LIMITS)
    try:
        paper_id = add_paper(
            app, "2611.00009v1", "Unrecognized headings (synthetic)", extracted_text=paper_with_unrecognized_headings()
        )
        drain(app)
        review_row = app.connection.execute(
            "SELECT review_id, coverage, reading_record_json FROM reviews WHERE paper_id = ?", (paper_id,)
        ).fetchone()
        reading_record = json.loads(review_row["reading_record_json"])
        note_text = (app.config.paper_notes_dir / paper_id / f"{review_row['review_id']}.md").read_text()
    finally:
        app.close()
    assert reading_record["sections_not_read"]
    assert review_row["coverage"] == COVERAGE_PARTIAL_TEXT
    assert any("not read" in reason for reason in reading_record["partial_reasons"])
    assert any("heading of the paper's body" in reason for reason in reading_record["partial_reasons"])
    assert "coverage **partial_text** (partially read)" in note_text
    assert "- Partial because: " in note_text


def passage(passage_id: str, kind: SectionKind, text: str, title: str = "") -> Passage:
    return Passage(passage_id, None, title or kind.value, kind, text)


def structured_paper(front_matter_characters: int) -> tuple[Passage, ...]:
    return (
        passage("P1", SectionKind.FRONT_MATTER, "x" * front_matter_characters, "Front matter"),
        passage("P2", SectionKind.METHOD, "The method. " * 100, "2 Method"),
        passage("P3", SectionKind.RESULTS, "The results. " * 100, "3 Results"),
        passage("P4", SectionKind.CONCLUSION, "The end. " * 50, "4 Conclusion"),
    )


def test_short_front_matter_is_optional_and_long_front_matter_is_required():
    short_front_plan = plan_full_text_reading(
        structured_paper(FRONT_MATTER_MAXIMUM_CHARACTERS), section_max_characters=6100, max_sections_per_paper=1
    )
    long_front_plan = plan_full_text_reading(
        structured_paper(FRONT_MATTER_MAXIMUM_CHARACTERS + 1), section_max_characters=6100, max_sections_per_paper=1
    )
    assert short_front_plan.unread_sections and long_front_plan.unread_sections  # the front matter is not read
    assert short_front_plan.coverage == COVERAGE_FULL_TEXT
    assert long_front_plan.coverage == COVERAGE_PARTIAL_TEXT
    assert "1 reading section with substantive content not read" in long_front_plan.partial_reasons[0]


def ten_paragraph_paper() -> tuple[Passage, ...]:
    body = tuple(
        passage(f"P{index}", SectionKind.RESULTS, "A result sentence. " * 100, "3 Results") for index in range(10)
    )
    return (*body, passage("P10", SectionKind.CONCLUSION, "The end.", "4 Conclusion"))


def test_a_single_section_longer_than_the_single_pass_limit_is_read_in_section_notes():
    capacity = ReadingCapacity(
        section_reader_characters=200_000, reviewer_characters=200_000, single_pass_max_characters=5000
    )
    plan = plan_full_text_reading(
        ten_paragraph_paper(), section_max_characters=24000, max_sections_per_paper=10, capacity=capacity
    )
    assert len(plan.sections_to_read) == 1
    assert not plan.is_single_pass


def test_reading_one_section_of_a_long_paper_is_not_a_direct_reading():
    plan = plan_full_text_reading(ten_paragraph_paper(), section_max_characters=4000, max_sections_per_paper=1)
    assert len(plan.sections_to_read) == 1 and len(plan.all_sections) > 1
    assert not plan.is_single_pass
    assert plan.coverage == COVERAGE_PARTIAL_TEXT


def test_a_text_within_the_single_pass_limit_is_read_directly():
    plan = plan_full_text_reading(ten_paragraph_paper(), section_max_characters=24000, max_sections_per_paper=10)
    assert plan.is_single_pass and plan.coverage == COVERAGE_FULL_TEXT


def test_a_text_without_readable_passages_falls_back_to_the_abstract_without_a_model_call(tmp_path):
    app = build_in_process_app(tmp_path / "home", config_replacements=TWO_SECTION_LIMITS)
    try:
        paper_id = add_paper(
            app,
            "2611.00010v1",
            "Only references (synthetic)",
            extracted_text="References\n\n"
            + "\n\n".join(
                f"[{index}] A. Author. A cited paper on robot plans, part {index}. 2020." for index in range(40)
            ),
        )
        drain(app)
        review_rows = app.connection.execute(
            "SELECT coverage, reading_record_json FROM reviews WHERE paper_id = ?", (paper_id,)
        ).fetchall()
        text_row = app.connection.execute(
            "SELECT extraction_status, last_error FROM edition_source_texts WHERE paper_id = ?", (paper_id,)
        ).fetchone()
        section_reader_calls = app.connection.execute(
            "SELECT COUNT(*) FROM model_calls WHERE role_name = 'section_reader'"
        ).fetchone()[0]
    finally:
        app.close()
    assert [row["coverage"] for row in review_rows] == ["abstract_only"]
    assert section_reader_calls == 0
    assert "holds no readable passages" in (text_row["last_error"] or "")
