"""arXiv's HTML version of a paper as text: sections, tables, formulas, and what makes a page unusable.

The text is what a full reading works on, so a table row keeps its columns, a power of ten keeps its exponent, the
references are recognized, and nothing of the page around the paper gets in.
"""

from __future__ import annotations

import time
from html.parser import HTMLParser

import pytest
from fake_arxiv_html import (
    TEXT_LINE,
    arxiv_html_page,
    arxiv_html_paper,
    bibliography,
    captioned,
    equation,
    footnote,
    formula,
    long_paragraph,
    paragraph,
    section,
    table,
    table_row,
)

from paperwatch.pipeline.fulltext import arxiv_html, html_page
from paperwatch.pipeline.fulltext.arxiv_html import read_arxiv_html
from paperwatch.pipeline.fulltext.html_page import KEPT_ATTRIBUTES, UnusableHtmlPage, parse_html_page
from paperwatch.pipeline.fulltext.parser_recovery import assess_parser_recovery
from paperwatch.pipeline.fulltext.passages import SectionKind, segment_extracted_text
from paperwatch.pipeline.reading.reading_plan import COVERAGE_FULL_TEXT, ReadingCapacity, plan_full_text_reading

FIRST_SECTION = section("Background", long_paragraph(45))  # makes every page below long enough to be a paper
CAPACITY = ReadingCapacity(
    section_reader_characters=60_000, reviewer_characters=60_000, single_pass_max_characters=60_000
)


def blocks_of_page(*parts: str) -> list[str]:
    """The blocks the reader writes for `parts`, which follow a long first section."""
    text = read_arxiv_html(arxiv_html_page(FIRST_SECTION, *parts))
    first_heading, first_paragraph, *blocks = text.removesuffix("\n").split("\n\n")
    assert first_heading == "## Background" and first_paragraph == (TEXT_LINE * 45).strip()
    return blocks


# --------------------------------------------------------------------------------------------------------------------
# Sections and paragraphs
# --------------------------------------------------------------------------------------------------------------------


def test_sections_become_marked_headings_with_their_numbers_and_levels():
    assert blocks_of_page(
        section(
            "Method",
            paragraph("One."),
            section(
                "Monitor design",
                paragraph("Two."),
                section("Signals", paragraph("Three."), number="2.1.1", level="subsubsection"),
                number="2.1",
                level="subsection",
            ),
            number="2",
        ),
        section("Results", paragraph("Four."), number="IV"),
        section("Acknowledgements", paragraph("Five.")),
        bibliography("A. Author. A cited paper.", "B. Author. Another."),
        section(
            "Proofs",
            section("Lemma 1", paragraph("Six."), number="A.1", level="subsection"),
            number="A",
            level="appendix",
        ),
        section("Author contributions", paragraph("Seven."), level="appendix"),
    ) == [
        "## 2 Method",
        "One.",
        "### 2.1 Monitor design",
        "Two.",
        "#### 2.1.1 Signals",
        "Three.",
        "## IV. Results",
        "Four.",
        "## Acknowledgements",
        "Five.",
        "## References",
        "[1] A. Author. A cited paper.",
        "[2] B. Author. Another.",
        "## Appendix A Proofs",
        "### A.1 Lemma 1",
        "Six.",
        "## Appendix: Author contributions",
        "Seven.",
    ]


def test_paragraph_names_lists_formulas_and_footnotes_stand_where_the_paper_has_them():
    named_paragraph = (
        '<section class="ltx_paragraph"><h5 class="ltx_title ltx_title_paragraph">Datasets</h5>'
        + paragraph("We use two.")
        + "</section>"
    )
    theorem = (
        '<div class="ltx_theorem"><h6 class="ltx_title ltx_runin ltx_title_theorem">'
        '<span class="ltx_tag ltx_tag_theorem"><span class="ltx_text">Theorem 1</span></span>'
        '<span class="ltx_text">.</span></h6>' + paragraph("It stops.") + "</div>"
    )
    item = '<ul class="ltx_itemize"><li class="ltx_item"><span class="ltx_tag ltx_tag_item">•</span>{}</li></ul>'
    with_formula = (
        '<div class="ltx_para"><p class="ltx_p">We minimize</p>'
        + equation(r"L(x)=\sum_{i}x_{i}^{2}", "1")
        + f'<p class="ltx_p">where {formula("x")} is a plan {footnote("Plans are short.")}. It is small.</p></div>'
    )
    assert blocks_of_page(
        section("Method", named_paragraph, theorem, item.format(paragraph("Plans.")), with_formula)
    ) == [
        "## Method",
        "Datasets. We use two.",
        "Theorem 1. It stops.",
        "• Plans.",
        "We minimize\nL(x) = ∑_i x_i^2 (1)\nwhere x is a plan. It is small.",
        "Footnote: Plans are short.",
    ]


def test_raised_and_lowered_text_keeps_its_meaning():
    text = (
        "Of 10<sup>6</sup> plans, 10<sup>-4</sup> fail; H<sub>2</sub>O at 45<sup>°</sup>, the 1<sup>st</sup> run "
        f"scores {formula('94.2')}<sub>±0.3</sub>."
    )
    assert blocks_of_page(section("Results", paragraph(text)))[1] == (
        "Of 10^6 plans, 10^{-4} fail; H_2 O at 45°, the 1st run scores 94.2 ±0.3."
    )


def test_nothing_of_the_page_around_the_paper_or_of_its_looks_gets_in():
    text = read_arxiv_html(
        arxiv_html_page(
            '<h1 class="ltx_title ltx_title_document">A synthetic paper</h1>',
            '<div class="ltx_authors">A. Author, a@example.org</div><div class="ltx_dates">(May 2026)</div>',
            FIRST_SECTION,
            section(
                "Method",
                paragraph(
                    'See <a class="ltx_ref" href="https://example.org/secret-link">the code</a>.<script>let x = 1</script>'
                    '<span class="ltx_phantom">0</span><span class="ltx_ERROR undefined">\\unknown</span>'
                    '<svg><text>12 drawn</text></svg><span class="ltx_pagination">page 7</span>'
                ),
            ),
        )
    )
    assert text.startswith("A synthetic paper\n\n## Background\n\n")
    assert text.endswith("## Method\n\nSee the code.\n")


def test_a_line_of_the_paper_cannot_pose_as_a_heading():
    blocks = blocks_of_page(
        section("Method", paragraph("## References"), paragraph("### 9 Results"), paragraph("#1 is best."))
    )
    assert blocks == ["## Method", "# References", "# 9 Results", "#1 is best."]


# --------------------------------------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------------------------------------


def test_a_table_keeps_its_rows_and_columns():
    (block,) = blocks_of_page(
        captioned(
            "Table 2: Results on two tasks.",
            table(
                table_row(
                    '<td class="ltx_td" rowspan="2">Method</td>', '<td class="ltx_td" colspan="2">Task A</td>', "Task B"
                ),
                table_row("AUROC", "FPR", "AUROC"),
                table_row(),
                table_row(
                    '<td class="ltx_td ltx_rowspan ltx_rowspan_2">Ours</td>', formula(r"\mathbf{94.2}\pm 0.3"), "", "12"
                ),
                table_row(formula("90.72"), formula("10^{-4}"), ""),
                table_row("", "3", "4", "5"),
            ),
        )
    )
    assert block.splitlines() == [
        "Table 2: Results on two tasks.",
        "Method | Task A | | Task B",
        "Method | AUROC | FPR | AUROC",
        "Ours | 94.2 ± 0.3 | | 12",
        "Ours | 90.72 | 10^{-4}",
        "| 3 | 4 | 5",
    ]


def test_a_table_in_a_cell_breaks_a_label_and_tables_side_by_side_stay_tables():
    broken_label = table(table_row("False"), table_row("alarms"))
    assert blocks_of_page(
        captioned("Table 1: A.", table(table_row("Method", broken_label), table_row("Ours", "3")))
    ) == ["Table 1: A.\nMethod | False alarms\nOurs | 3"]
    side_by_side = table(
        table_row(table(table_row("a", "1"), table_row("b", "2")), table(table_row("c", "3"), table_row("d", "4")))
    )
    assert blocks_of_page(captioned("Table 2: B.", side_by_side)) == ["Table 2: B.\na | 1\nb | 2\nc | 3\nd | 4"]


def test_a_cell_that_claims_to_span_everything_adds_little():
    wide_cell = '<td class="ltx_td" colspan="9999" rowspan="9999">x</td>'
    (block,) = blocks_of_page(captioned("Table 1: A.", table(table_row(wide_cell, "1"), *[table_row("2")] * 50)))
    assert len(block) < 51 * 100 * 4


# --------------------------------------------------------------------------------------------------------------------
# From the text to the reading
# --------------------------------------------------------------------------------------------------------------------


def test_a_paper_is_read_in_full_without_its_references():
    passages = segment_extracted_text(
        read_arxiv_html(arxiv_html_paper()), passage_max_characters=1500, passage_min_characters=200
    )
    kinds = list(dict.fromkeys((passage.section_title, passage.section_kind) for passage in passages))
    assert kinds == [
        ("Front matter", SectionKind.FRONT_MATTER),
        ("Abstract", SectionKind.ABSTRACT),
        ("1 Introduction", SectionKind.INTRODUCTION),
        ("2 Method", SectionKind.METHOD),
        ("2.1 Monitor design", SectionKind.METHOD),
        ("3 Experiments", SectionKind.RESULTS),
        ("4 Conclusion", SectionKind.CONCLUSION),
        ("References", SectionKind.REFERENCES),
        ("Appendix A Proofs", SectionKind.APPENDIX),
    ]
    assert {passage.page_number for passage in passages} == {None}
    assert {passage.location_label for passage in passages if passage.section_kind == SectionKind.RESULTS} == {
        "3 Experiments"
    }
    plan = plan_full_text_reading(passages, section_max_characters=24_000, max_sections_per_paper=10, capacity=CAPACITY)
    assert plan.coverage == COVERAGE_FULL_TEXT and plan.skipped_section_titles == ("References",)


def test_the_appendix_of_an_ieee_paper_is_recognized_by_its_numbers():
    """IEEE style leaves the appendix itself without a number, so LaTeXML writes its parts as "-A" and "-B1"."""
    prompt_results = section("Prompt results", long_paragraph(), number="-B1", level="subsubsection")
    page = arxiv_html_page(
        FIRST_SECTION,
        section("More results", long_paragraph(), number="-A", level="subsection"),
        section("Prompt design", prompt_results, number="-B", level="subsection"),
    )
    passages = segment_extracted_text(read_arxiv_html(page), passage_max_characters=1500, passage_min_characters=200)
    assert list(dict.fromkeys((passage.section_title, passage.section_kind.value) for passage in passages))[-2:] == [
        ("Appendix A More results", "appendix"),
        ("B1 Prompt results", "appendix"),
    ]


def test_a_framed_box_is_text_and_the_labels_of_a_drawing_are_not():
    """LaTeXML draws a frame (tcolorbox: a prompt, a key finding) as a picture with the paragraphs inside it."""
    framed = '<span class="ltx_inline-block ltx_minipage"><span class="ltx_p">Finding 1: monitors help.</span></span>'
    picture = (
        '<svg class="ltx_picture"><title>12 drawn</title><g><path d="M 0 0"/><text>34 drawn</text>'
        '<foreignObject><span class="ltx_text">Encoder label</span></foreignObject>'
        f"<g><foreignObject>{framed}</foreignObject></g></g></svg>"
    )
    text = read_arxiv_html(arxiv_html_page(FIRST_SECTION, paragraph(f"Before.{picture}After.")))
    assert text.endswith("Before.\n\nFinding 1: monitors help.\n\nAfter.\n")


def test_table_rows_keep_their_lines_in_passages():
    text = read_arxiv_html(arxiv_html_paper())
    passages = segment_extracted_text(text, passage_max_characters=1500, passage_min_characters=200)
    assert any(
        "No monitor | 71.0 ± 1.2 | 10^{-2}\nOurs | 94.2 ± 0.3 | 3 × 10^{-4}" in passage.text for passage in passages
    )
    rows = [f"Method {number} | {number}.5 | {number}.7" for number in range(1, 60)]
    long_table = "## Results\n\nTable 1: All scores.\n" + "\n".join(rows)
    pieces = segment_extracted_text(long_table, passage_max_characters=300, passage_min_characters=1)
    assert len(pieces) > 3 and "\n".join(piece.text for piece in pieces).splitlines()[1:] == rows, (
        "cut only between rows"
    )


def test_the_review_record_says_what_the_text_kept():
    kept = assess_parser_recovery(read_arxiv_html(arxiv_html_paper()))
    assert kept.tables_summary == "1 table caption, 3 rows; rows and columns recovered"
    formulas = "## Method\n\nWe minimize\nL(x) = ∑_i x_i^2 (1)\n"
    assert assess_parser_recovery(formulas).equations_summary == "1 equation-like line; sub/superscripts kept"
    pdf_text = "Table 1: Scores\np(y | x) = 0.5 is the prior\f"
    assert "not recovered" in assess_parser_recovery(pdf_text).tables_summary
    assert "may be lost" in assess_parser_recovery("p(y | x) = α (1)\f").equations_summary


def test_only_marked_lines_are_headings_when_a_text_marks_its_headings():
    text = (
        "## 2 Method\n\n1. Data collection\n\nWe drive.\n\nResults\n\nMore text.\n\n### 2.1 Monitor\n\nIt stops.\n\n"
        "## References\n\n[1] A.\n\n## Appendix A Extra\n\nText.\n\n### A.1 Results of the baselines\n\nText."
    )
    passages = segment_extracted_text(text, passage_max_characters=300, passage_min_characters=1)
    assert [(passage.section_title, passage.section_kind.value) for passage in passages] == [
        *[("2 Method", "method")] * 4,
        ("2.1 Monitor", "method"),
        ("References", "references"),
        ("Appendix A Extra", "appendix"),
        ("A.1 Results of the baselines", "appendix"),
    ]


# --------------------------------------------------------------------------------------------------------------------
# Pages that are no usable version, and hostile ones
# --------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("page", "reason"),
    [
        (b"No HTML for 2611.00001v1", "it holds no paper"),
        (b"", "it holds no paper"),
        (arxiv_html_page(FIRST_SECTION)[:-400], "it breaks off inside the paper"),
        (arxiv_html_page(section("Method", long_paragraph(3))), "characters of the paper"),
        (arxiv_html_page(long_paragraph(60)), "it has no sections"),
        (arxiv_html_page(FIRST_SECTION, '<span class="ltx_ERROR">x</span>' * 21), "it has 21 conversion errors"),
        (
            arxiv_html_page(FIRST_SECTION).replace(b"<footer", b"<p>Conversion to HTML had a Fatal error</p><footer"),
            "it says that its conversion failed",
        ),
        (
            arxiv_html_page(section("Method", long_paragraph(3)), bibliography(*["A. Author. A long title."] * 900)),
            "characters of the paper",
        ),
    ],
)
def test_a_page_that_is_no_usable_version_of_the_paper_says_why(page, reason):
    with pytest.raises(UnusableHtmlPage, match=reason):
        read_arxiv_html(page)


def test_a_few_unknown_commands_do_no_harm():
    assert blocks_of_page('<span class="ltx_ERROR">\\x</span>' * 20, section("Method", paragraph("Text."))) == [
        "## Method",
        "Text.",
    ]


def test_limits_on_size_tags_nesting_and_output(monkeypatch):
    with pytest.raises(UnusableHtmlPage, match="nested more than 100 deep"):
        read_arxiv_html(arxiv_html_page(FIRST_SECTION, "<div>" * 200 + "x" + "</div>" * 200))
    monkeypatch.setattr(arxiv_html, "MAXIMUM_TEXT_CHARACTERS", 5_000)
    with pytest.raises(UnusableHtmlPage, match="text is longer than 5000 characters"):
        read_arxiv_html(arxiv_html_page(FIRST_SECTION, long_paragraph(60)))
    monkeypatch.setattr(html_page, "MAXIMUM_TAGS", 50)
    with pytest.raises(UnusableHtmlPage, match="more than 50 tags"):
        read_arxiv_html(arxiv_html_page(FIRST_SECTION, "<i>x</i>" * 50))
    monkeypatch.setattr(html_page, "MAXIMUM_PAGE_CHARACTERS", 100)
    with pytest.raises(UnusableHtmlPage, match="longer than 100 characters"):
        read_arxiv_html(arxiv_html_page(FIRST_SECTION))


def test_markup_that_the_parser_gives_up_on_is_an_unusable_page(monkeypatch):
    def give_up(_parser, _data):
        raise AssertionError("expected name token")

    monkeypatch.setattr(HTMLParser, "feed", give_up)
    with pytest.raises(UnusableHtmlPage, match="cannot be parsed"):
        read_arxiv_html(arxiv_html_paper())


def test_no_address_of_the_page_is_kept():
    root = parse_html_page(arxiv_html_paper().decode())
    assert {name for element in root.descendants() for name in element.attributes} <= KEPT_ATTRIBUTES
    assert "example.org" not in read_arxiv_html(arxiv_html_paper())


@pytest.mark.parametrize(
    "hostile_part",
    [
        "<span>" * 90 + "<i>x</i>" * 20_000 + "</span>" * 90,
        '<table class="ltx_tabular"><tr><td>a</td><td>' * 30 + "<i>x</i>" * 20_000 + "</td></tr></table>" * 30,
        '<span class="ltx_note ltx_role_footnote">' * 90 + "<i>x</i>" * 20_000 + "</span>" * 90,
        '<table class="ltx_tabular"><tr>'
        + "<td colspan=100 rowspan=9999>x</td>" * 200
        + "</tr>"
        + "<tr><td>y</td></tr>" * 200,
        "<" * 1_000_000,
        "<!-- " * 500_000,
        "&#x" * 500_000,
        "<i a='" * 500_000,
    ],
    ids=["spans", "tables", "notes", "spanning cells", "open tags", "comments", "entities", "quotes"],
)
def test_a_hostile_page_costs_little(hostile_part):
    started = time.perf_counter()
    try:
        read_arxiv_html(arxiv_html_page(FIRST_SECTION, hostile_part))
    except UnusableHtmlPage:
        pass
    assert time.perf_counter() - started < 20  # below a second when written
