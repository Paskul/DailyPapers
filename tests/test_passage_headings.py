"""The headings, section numbers and page numbers of a PDF, as pdftotext prints them for common LaTeX styles.

* Small capitals come out split ("I NTRODUCTION", "IV. E XPERIMENTS", "R EFERENCES"). An ICLR or IEEE style paper is
  cut into the same sections as the same paper in plain type, so its references are not sent to the model and a full
  reading is not recorded as partial. A real one-letter word ("A METHOD FOR ...") stays a word.
* A section number that stands alone above its heading is joined to it; a tick of an axis or a table cell is not.
* A lone number is removed only where it is a page number: at the edge of a page, in step with the pages.
"""

from __future__ import annotations

import pytest

from paperwatch.pipeline.fulltext.passages import Passage, SectionKind, segment_extracted_text
from paperwatch.pipeline.reading.reading_plan import COVERAGE_FULL_TEXT, ReadingCapacity, plan_full_text_reading

LINE = "The impact of training is measured on joint plans across every ablation of the monitor."
PARAGRAPH = "\n".join([LINE] * 4)
REFERENCE_LIST = "\n".join(f"[{number}] A. Author and B. Author. A cited paper. 2020." for number in range(1, 5))
CAPACITY = ReadingCapacity(
    section_reader_characters=60_000, reviewer_characters=60_000, single_pass_max_characters=60_000
)


def segment(extracted_text: str) -> tuple[Passage, ...]:
    return segment_extracted_text(extracted_text, passage_max_characters=700, passage_min_characters=1)


def sections_of(extracted_text: str) -> list[tuple[str, SectionKind, str]]:
    """(title in lower case, kind, text) of each section, in document order."""
    sections: list[tuple[str, SectionKind, str]] = []
    for passage in segment(extracted_text):
        title = passage.section_title.casefold()
        if sections and sections[-1][0] == title:
            sections[-1] = (title, passage.section_kind, f"{sections[-1][2]} {passage.text}")
        else:
            sections.append((title, passage.section_kind, passage.text))
    return sections


def whole_text(extracted_text: str) -> str:
    return " ".join(passage.text for passage in segment(extracted_text))


def iclr_paper(*headings: str) -> str:
    """Headings are blocks of their own; the section number stands above its heading or ends the block before it."""
    introduction, related_work, plans, impact, experiments, references, appendix = headings
    return (
        f"Runtime Monitoring\n\n1\n\n{introduction}\n\n{PARAGRAPH}\n\n2\n\n{related_work}\n\n{PARAGRAPH}\n\n"
        f"3\n\n{plans}\n\n{PARAGRAPH}\n3.1\n\n{impact}\n\n{PARAGRAPH}\n\n4\n\n{experiments}\n\n{PARAGRAPH}\n\n"
        f"{references}\n{REFERENCE_LIST}\n\nA\n\n{appendix}\n\n{PARAGRAPH}"
    )


def ieee_paper(*headings: str) -> str:
    """Two columns: a heading is a line inside the block of the paragraphs around it."""
    introduction, related_work, plans, experiments, appendix, references = headings
    return (
        f"Runtime Monitoring\n\n{introduction}\n{PARAGRAPH}\n{related_work}\n{PARAGRAPH}\n{plans}\n{PARAGRAPH}\n"
        f"{experiments}\n{PARAGRAPH}\nTABLE I\nC HECK TIMES\n{appendix}\n{PARAGRAPH}\n{references}\n{REFERENCE_LIST}"
    )


def test_an_iclr_style_paper_has_the_sections_of_the_same_paper_in_plain_type():
    plain = iclr_paper(
        "Introduction",
        "Related Work",
        "Monitoring Joint Plans",
        "The Impact of Training",
        "Experiments",
        "References",
        "Proof of the Main Theorem",
    )
    small_capitals = iclr_paper(
        "I NTRODUCTION",
        "R ELATED W ORK",
        "M ONITORING J OINT P LANS",
        "T HE I MPACT OF T RAINING",
        "E XPERIMENTS",
        "R EFERENCES",
        "P ROOF OF THE M AIN T HEOREM",
    )
    sections = sections_of(small_capitals + "\n\nMonitoring is a proof of the main idea, not a theorem.")
    assert [(title, kind) for title, kind, _ in sections] == [
        ("front matter", SectionKind.FRONT_MATTER),
        ("1 introduction", SectionKind.INTRODUCTION),
        ("2 related work", SectionKind.BACKGROUND),
        ("3 monitoring joint plans", SectionKind.OTHER),
        ("3.1 the impact of training", SectionKind.OTHER),
        ("4 experiments", SectionKind.RESULTS),
        ("references", SectionKind.REFERENCES),
    ]
    assert [(title, kind) for title, kind, _ in sections_of(plain)] == [(title, kind) for title, kind, _ in sections]

    plan = plan_full_text_reading(
        segment(small_capitals), section_max_characters=24_000, max_sections_per_paper=10, capacity=CAPACITY
    )
    assert plan.coverage == COVERAGE_FULL_TEXT
    assert plan.skipped_section_titles == ("REFERENCES",)


def test_an_ieee_style_paper_has_its_sections_although_its_headings_stand_inside_blocks():
    sections = sections_of(
        ieee_paper(
            "I. I NTRODUCTION",
            "II. R ELATED W ORK",
            "III. M ONITORING J OINT P LANS",
            "IV. E XPERIMENTS",
            "A PPENDIX",
            "R EFERENCES",
        )
        + "\nMonitoring needs time to check."
    )
    assert [(title, kind) for title, kind, _ in sections] == [
        ("front matter", SectionKind.FRONT_MATTER),
        ("i. introduction", SectionKind.INTRODUCTION),
        ("ii. related work", SectionKind.BACKGROUND),
        ("iii. monitoring joint plans", SectionKind.OTHER),
        ("iv. experiments", SectionKind.RESULTS),
        ("appendix", SectionKind.APPENDIX),
        ("references", SectionKind.REFERENCES),
    ]
    assert sections[4][2].endswith("TABLE I CHECK TIMES")  # a caption is repaired, but it is no heading


@pytest.mark.parametrize(
    ("heading", "title", "kind"),
    [
        ("5 E XPERIMENTS", "5 EXPERIMENTS", SectionKind.RESULTS),
        ("IV. E XPERIMENTS", "IV. EXPERIMENTS", SectionKind.RESULTS),
        ("A PPENDIX", "APPENDIX", SectionKind.APPENDIX),
        ("A PPENDIX B", "APPENDIX B", SectionKind.APPENDIX),
        ("A CKNOWLEDGMENTS", "ACKNOWLEDGMENTS", SectionKind.ACKNOWLEDGMENTS),
        ("C ONCLUSION AND F UTURE W ORK", "CONCLUSION AND FUTURE WORK", SectionKind.CONCLUSION),
        # "ablation" and "impact" stand elsewhere in the paper, "blation" and "mpact" do not.
        ("4 A BLATION OF THE I MPACT", "4 ABLATION OF THE IMPACT", SectionKind.OTHER),
        # "warehouse" stands nowhere else, but "I MPACT" shows that the line is set in small capitals.
        ("4 I MPACT ON W AREHOUSES", "4 IMPACT ON WAREHOUSES", SectionKind.OTHER),
        ("3 S ELF -S UPERVISED P RE -T RAINING", "3 SELF-SUPERVISED PRE-TRAINING", SectionKind.OTHER),
        # Real one-letter words: "amethod" is no word of the paper, and "cross" stands in it by itself.
        ("3 A METHOD FOR JOINT PLANS", "3 A METHOD FOR JOINT PLANS", SectionKind.METHOD),
        ("3 WHO AM I AM I A ROBOT", "3 WHO AM I AM I A ROBOT", SectionKind.OTHER),
        ("3 A CROSS CHECK", "3 A CROSS CHECK", SectionKind.OTHER),
        ("3 PLAN B MONITORS", "3 PLAN B MONITORS", SectionKind.OTHER),
    ],
)
def test_split_capitals_are_joined_only_with_evidence(heading, title, kind):
    words = "A self-supervised monitor with pre-training checks a cross road."
    passages = segment(f"{words}\n{PARAGRAPH}\n\n{heading}\n\n{PARAGRAPH}")
    assert (passages[-1].section_title, passages[-1].section_kind) == (title, kind)


def test_capitals_in_running_text_and_marked_headings_are_left_alone():
    sentence = "We compare O UR M ETHOD with plan B OF the team."
    assert whole_text(f"{sentence}\n\n{PARAGRAPH}").startswith(sentence)
    marked = segment(f"## Method\n\n3\n\nRobots\n\n{LINE}")  # XML text marks its headings: nothing to repair
    assert {passage.section_title for passage in marked} == {"Method"}
    assert " ".join(passage.text for passage in marked) == f"3 Robots {LINE}"


# --------------------------------------------------------------------------------------------------------------------
# Section numbers and page numbers
# --------------------------------------------------------------------------------------------------------------------


def test_a_lone_number_above_a_numbered_heading_is_not_its_section_number():
    exponent_line = f"III. Method\n\n{PARAGRAPH}\n6\n\nA. Corridor model\n{PARAGRAPH}"  # "10^6", printed on two lines
    assert [title for title, _, _ in sections_of(exponent_line)] == ["iii. method", "a. corridor model"]


def test_lone_numbers_that_are_not_section_numbers_make_no_heading():
    axis = "0.5\n\n20\n\nTraining Steps\n\nFigure 1: Accuracy over training steps for each of the models."
    table = "Robots\n12\n\nEpisodes\n\n200"
    text = f"2 Method\n\n{PARAGRAPH}\n\n{axis}\n\n{table}\n\n{PARAGRAPH}"
    assert {passage.section_title for passage in segment(text)} == {"2 Method"}
    assert "0.5 20 Training Steps Figure 1" in whole_text(text)
    assert "Robots 12 Episodes 200" in whole_text(text)


def test_the_sum_sign_of_an_equation_is_no_heading():
    equation = "L =\n\n1 X\nl(xi ) + r\nN i=1"  # (1/N) times a sum, as pdftotext prints it
    text = f"2 Method\n\n{PARAGRAPH}\n\n{equation}\n\n{PARAGRAPH}"
    assert {passage.section_title for passage in segment(text)} == {"2 Method"}


def test_table_cells_stay_and_only_page_numbers_go():
    table = "Table 1: Episodes\n\nRobots\n\n3\n\nEpisodes\n\n200\n\nRuns\n\n5"
    pages = [f"{PARAGRAPH}\n\n{table}\n\n{PARAGRAPH}\n\n{number}\n\n(4)\n" for number in range(1, 5)]
    text = whole_text("\f".join(pages))
    assert text.count("Table 1: Episodes Robots 3 Episodes 200 Runs 5 The impact") == 4
    assert text.count("monitor. (4)") == 4  # the page number went, the number of an equation after it stayed


def test_page_numbers_are_found_at_the_top_and_when_a_journal_continues_its_numbering():
    pages = [f"{number}\n\nExample Journal\n\n{PARAGRAPH}\n\n7" for number in range(1311, 1315)]
    assert whole_text("\f".join(pages)) == " ".join(
        f"Example Journal {' '.join([LINE] * 4)} 7" for _ in pages
    )  # the cells "7" at the bottom keep no step with the pages


def test_a_section_number_at_the_top_of_the_page_with_the_same_number_is_kept():
    pages = [f"{PARAGRAPH}\n{number}\n" for number in range(1, 4)] + [f"4\n\nExperiments\n\n{PARAGRAPH}\n4\n"]
    passages = segment("\f".join(pages))
    assert (passages[-1].section_title, passages[-1].page_number) == ("4 Experiments", 4)
    assert all(passage.text.endswith("monitor.") for passage in passages)  # the last line of each page went


def test_a_section_number_near_the_end_of_the_page_with_the_same_number_is_kept():
    pages = [f"{number}\n\nA. Author\n\n{PARAGRAPH}" for number in range(1, 4)]
    pages.append(f"4\n\nA. Author\n\n{PARAGRAPH}\n\n4\n\nExperiments\n\n{PARAGRAPH}")
    assert segment("\f".join(pages))[-1].section_title == "4 Experiments"


def test_a_number_out_of_step_or_without_pages_is_text():
    out_of_step = "\f".join([f"{PARAGRAPH}\n\n200", PARAGRAPH, f"{PARAGRAPH}\n\n64"])
    assert whole_text(out_of_step).endswith("monitor. 64") and " 200 " in whole_text(out_of_step)
    assert whole_text(f"{PARAGRAPH}\n\n1").endswith("monitor. 1")
    assert whole_text(f"{PARAGRAPH}\n\nPage 1 of 1\f").endswith("monitor.")  # one page with its own number
