"""Turn a paper's text into passages with stable ids, page numbers, and section names.

Two kinds of text are read:
  * the abstract (abstract-only reading): one passage per sentence, ids A1, A2, ...; a title-only record gets one
    passage T1 holding the title, so the reviewer can say "insufficient evidence" while citing what it saw;
  * the paper's extracted text (state/cache/sources/<edition>/<hash>.txt). pdftotext separates PDF pages with form
    feeds (\\f), so passages carry page numbers, and pdf_layout.py undoes what the page layout does to headings and
    page numbers. The text of an XML file or of arXiv's HTML version has no pages; its headings are marked with "## "
    (a section) and, from HTML, "### " (a subsection) and so on, and nothing else in it is a heading.
    Body passages are ids P1, P2, ... in document order. A table row (cells between " | ") keeps its own line.
Ids depend only on the text and on PASSAGE_SEGMENTATION_VERSION, so the same saved edition always yields the same
passages: a review's evidence pointers stay valid, and validation can rebuild them from the cached file.

In a PDF's text, section names come from heading lines (numbered "3.2 Monitor design", or known names such as
"Results"); a section number that a PDF prints alone above its heading is joined to it. Each section gets a kind
(method, results, references, ...) that decides whether it is substantive (reading_plan.py).
Passages are untrusted text: they are data for the model and are escaped before they reach Markdown.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import StrEnum

from paperwatch.pipeline.fulltext.formula_text import SUPERSCRIPT_MARK, script_as_text
from paperwatch.pipeline.fulltext.pdf_layout import FORM_FEED, Page, blocks_of, read_pdf_pages

PASSAGE_SEGMENTATION_VERSION = "passages-v3"  # bump when ids, boundaries or text could change for the same input
FRONT_MATTER_SECTION_TITLE = "Front matter"
ABSTRACT_SECTION_TITLE = "Abstract"
TITLE_SECTION_TITLE = "Title"
MAXIMUM_HEADING_CHARACTERS = 90
MAXIMUM_HEADING_WORDS = 12
MARKED_HEADING_PATTERN = re.compile(r"(#{2,6}) (.+)")  # "## 3 Method", "### 3.2 Monitor design"
TABLE_CELL_SEPARATOR = " | "


class SectionKind(StrEnum):
    """What a section is for. The reading plan reads method and results first and skips non-substantive kinds."""

    TITLE = "title"
    FRONT_MATTER = "front_matter"
    ABSTRACT = "abstract"
    INTRODUCTION = "introduction"
    BACKGROUND = "background"
    METHOD = "method"
    RESULTS = "results"
    DISCUSSION = "discussion"
    CONCLUSION = "conclusion"
    OTHER = "other"
    APPENDIX = "appendix"
    ACKNOWLEDGMENTS = "acknowledgments"
    REFERENCES = "references"


# Heading words -> kind. The first matching entry wins, so "Related work" is background, not "work".
SECTION_KIND_BY_HEADING_KEYWORD: tuple[tuple[str, SectionKind], ...] = (
    ("abstract", SectionKind.ABSTRACT),
    ("acknowledg", SectionKind.ACKNOWLEDGMENTS),
    ("funding", SectionKind.ACKNOWLEDGMENTS),
    ("author contribution", SectionKind.ACKNOWLEDGMENTS),
    ("conflict of interest", SectionKind.ACKNOWLEDGMENTS),
    ("competing interest", SectionKind.ACKNOWLEDGMENTS),
    ("references", SectionKind.REFERENCES),
    ("bibliography", SectionKind.REFERENCES),
    ("works cited", SectionKind.REFERENCES),
    ("appendix", SectionKind.APPENDIX),
    ("appendices", SectionKind.APPENDIX),
    ("supplementary", SectionKind.APPENDIX),
    ("supplemental", SectionKind.APPENDIX),
    ("introduction", SectionKind.INTRODUCTION),
    ("motivation", SectionKind.INTRODUCTION),
    ("related work", SectionKind.BACKGROUND),
    ("background", SectionKind.BACKGROUND),
    ("preliminar", SectionKind.BACKGROUND),
    ("prior work", SectionKind.BACKGROUND),
    ("literature", SectionKind.BACKGROUND),
    ("limitation", SectionKind.DISCUSSION),
    ("threats to validity", SectionKind.DISCUSSION),
    ("discussion", SectionKind.DISCUSSION),
    ("conclusion", SectionKind.CONCLUSION),
    ("concluding", SectionKind.CONCLUSION),
    ("summary", SectionKind.CONCLUSION),
    ("future work", SectionKind.CONCLUSION),
    ("result", SectionKind.RESULTS),
    ("experiment", SectionKind.RESULTS),
    ("evaluation", SectionKind.RESULTS),
    ("case stud", SectionKind.RESULTS),
    ("empirical", SectionKind.RESULTS),
    ("benchmark", SectionKind.RESULTS),
    ("analysis", SectionKind.RESULTS),
    ("findings", SectionKind.RESULTS),
    ("method", SectionKind.METHOD),
    ("approach", SectionKind.METHOD),
    ("model", SectionKind.METHOD),
    ("design", SectionKind.METHOD),
    ("algorithm", SectionKind.METHOD),
    ("framework", SectionKind.METHOD),
    ("formulation", SectionKind.METHOD),
    ("problem", SectionKind.METHOD),
    ("system", SectionKind.METHOD),
    ("architecture", SectionKind.METHOD),
    ("implementation", SectionKind.METHOD),
    ("proof", SectionKind.METHOD),
    ("theor", SectionKind.METHOD),
    ("setup", SectionKind.RESULTS),
    ("dataset", SectionKind.RESULTS),
)
# Unnumbered lines are headings only if they are one of these names (numbered headings need no list).
UNNUMBERED_HEADING_NAMES = frozenset(
    {
        "abstract",
        "introduction",
        "background",
        "related work",
        "related works",
        "preliminaries",
        "method",
        "methods",
        "methodology",
        "approach",
        "our approach",
        "experiments",
        "experimental setup",
        "evaluation",
        "results",
        "experimental results",
        "discussion",
        "limitations",
        "conclusion",
        "conclusions",
        "conclusion and future work",
        "conclusions and future work",
        "future work",
        "acknowledgments",
        "acknowledgements",
        "acknowledgment",
        "acknowledgement",
        "references",
        "bibliography",
        "appendix",
        "appendices",
        "supplementary material",
        "threats to validity",
        "case study",
        "funding",
        "summary",
    }
)
HEADING_WORDS = frozenset(word for heading_name in UNNUMBERED_HEADING_NAMES for word in heading_name.split())
LETTERED_APPENDIX_NAME_PATTERN = re.compile(r"appendix [a-h]")  # "APPENDIX B" above the appendix's title (IEEE)
# "3", "3.2", "3.2.1.", "IV.", or an appendix letter WITH a dot ("A.", "B.1"), then a capitalized name. A bare
# "A " is not a number: "A Monte Carlo run ..." is the first line of a paragraph.
NUMBERED_HEADING_PATTERN = re.compile(
    r"^(?P<number>(?:\d{1,2}(?:\.\d{1,2}){0,3}\.?)|(?:[IVX]{1,5}\.)|(?:[A-H]\.(?:\d{1,2}(?:\.\d{1,2})?\.?)?))\s+"
    r"(?P<name>[A-Z][^\n]*)$"
)
APPENDIX_LETTER_PATTERN = re.compile(r"^[A-H]\.")
WORD_OF_A_HEADING_PATTERN = re.compile(r"[^\W\d_]{3}")
# A numbered heading run into its paragraph (not a block of its own) must be this short and comma-free; otherwise
# it is more likely the first wrapped line of a paragraph that starts with a number.
MAXIMUM_WORDS_OF_HEADING_INSIDE_BLOCK = 6
# A section number in a block of its own (or ending the block before) belongs to the heading that follows, if both
# stand between lines of running text: the ticks and the label of an axis, or the cells of a table, do not.
LONE_SECTION_NUMBER_PATTERN = re.compile(r"[1-9]\d?(?:\.[1-9]\d?){0,3}\.?")
MINIMUM_CHARACTERS_OF_TEXT_LINE = 30  # a line of running text, also in a paper with two columns
SENTENCE_END_CHARACTERS = tuple(".!?:")
SENTENCE_BOUNDARY_PATTERN = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"“])")
SENTENCE_OR_ROW_BOUNDARY_PATTERN = re.compile(rf"({SENTENCE_BOUNDARY_PATTERN.pattern}|\n)")
HYPHENATED_LINE_END_PATTERN = re.compile(r"[A-Za-z]-$")


@dataclass(frozen=True)
class Passage:
    passage_id: str  # A1.. (abstract), T1 (title-only record), P1.. (extracted text)
    page_number: int | None  # 1-based PDF page; None for an abstract and for XML or HTML text
    section_title: str
    section_kind: SectionKind
    text: str

    def as_model_input(self) -> dict[str, object]:
        """The plain-data form the reviewer roles receive."""
        model_input: dict[str, object] = {
            "passage_id": self.passage_id,
            "section": self.section_title,
            "text": self.text,
        }
        if self.page_number is not None:
            model_input["page"] = self.page_number
        return model_input

    @property
    def location_label(self) -> str:
        """e.g. 'p. 4, 3.2 Monitor design' (rendered in notes; escaped there)."""
        return (f"p. {self.page_number}, " if self.page_number is not None else "") + self.section_title


# --------------------------------------------------------------------------------------------------------------------
# Abstract and title
# --------------------------------------------------------------------------------------------------------------------


def build_abstract_passages(title: str, abstract: str | None) -> tuple[Passage, ...]:
    """One passage per abstract sentence (A1..), or T1 = the title for a title-only record."""
    abstract_text = clean_passage_text(abstract or "")
    if not abstract_text:
        return (Passage("T1", None, TITLE_SECTION_TITLE, SectionKind.TITLE, clean_passage_text(title)),)
    sentences = [sentence for sentence in SENTENCE_BOUNDARY_PATTERN.split(abstract_text) if sentence.strip()]
    return tuple(
        Passage(f"A{sentence_index}", None, ABSTRACT_SECTION_TITLE, SectionKind.ABSTRACT, sentence.strip())
        for sentence_index, sentence in enumerate(sentences, start=1)
    )


# --------------------------------------------------------------------------------------------------------------------
# Extracted full text
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class _OpenSection:
    title: str
    kind: SectionKind
    top_level_kind: SectionKind  # a numbered subsection without its own keyword inherits its parent's kind


def segment_extracted_text(
    extracted_text: str, *, passage_max_characters: int, passage_min_characters: int
) -> tuple[Passage, ...]:
    """Passages P1..Pn of the extractor's text, in document order, with page numbers when pages are marked."""
    has_page_marks = FORM_FEED in extracted_text
    raw_paragraphs: list[tuple[int | None, _OpenSection, str]] = []
    open_section = _OpenSection(FRONT_MATTER_SECTION_TITLE, SectionKind.FRONT_MATTER, SectionKind.FRONT_MATTER)
    has_marked_headings = not has_page_marks and "\n## " in f"\n{extracted_text}"
    if has_marked_headings:  # XML or HTML text: nothing of a page's layout to undo
        pages = [blocks_of(extracted_text)]
    else:
        pages = [
            _join_lone_section_numbers(page) for page in read_pdf_pages(extracted_text, heading_words=HEADING_WORDS)
        ]
    for page_index, page in enumerate(pages):
        page_number = page_index + 1 if has_page_marks else None
        for block_lines in page:
            # A heading is the first line of a block (pdftotext sometimes runs it into the paragraph that follows).
            while block_lines:
                heading = (
                    _read_marked_heading(block_lines[0])
                    if has_marked_headings
                    else recognize_heading_line(block_lines[0], is_whole_block=len(block_lines) == 1)
                )
                if heading is None:
                    break
                open_section = _open_section_for_heading(heading, open_section)
                block_lines.pop(0)
            if has_marked_headings:
                paragraph_text = ""
                for line in block_lines:
                    paragraph_text = _join_paragraphs(paragraph_text, clean_passage_text(line))
            else:
                paragraph_text = clean_passage_text(join_extracted_lines(block_lines))
            if paragraph_text:
                raw_paragraphs.append((page_number, open_section, paragraph_text))

    bounded_paragraphs = _merge_and_split_paragraphs(raw_paragraphs, passage_max_characters, passage_min_characters)
    return tuple(
        Passage(f"P{passage_index}", page_number, section.title, section.kind, text)
        for passage_index, (page_number, section, text) in enumerate(bounded_paragraphs, start=1)
    )


@dataclass(frozen=True)
class RecognizedHeading:
    title: str  # as printed, e.g. "3.2 Monitor design"
    numbering_depth: int  # 1 for "3" or "## ", 2 for "3.2" or "### "; 0 when a PDF gives no number
    is_appendix_lettered: bool  # "A. Proofs", "B.1 Extra results"


def recognize_heading_line(line: str, *, is_whole_block: bool = True) -> RecognizedHeading | None:
    """A heading line, or None. Deliberately conservative: a missed heading only coarsens the section names, while
    a false one would split a paragraph. `is_whole_block` is False when more lines of the same block follow."""
    candidate = clean_passage_text(line)
    if not candidate or len(candidate) > MAXIMUM_HEADING_CHARACTERS or len(candidate.split()) > MAXIMUM_HEADING_WORDS:
        return None
    if _is_unnumbered_heading_name(candidate):
        return RecognizedHeading(candidate.rstrip(":"), 0, False)
    numbered_match = NUMBERED_HEADING_PATTERN.match(candidate)
    if numbered_match is None or candidate.endswith((".", ",", ";")):
        return None
    heading_name = numbered_match.group("name")
    if sum(character.isdigit() for character in heading_name) > 3 or "=" in heading_name:
        return None  # "3 Robots in 12 rooms", equations, or table rows
    if not WORD_OF_A_HEADING_PATTERN.search(heading_name):
        return None  # "1 X": the sum sign of an equation, which pdftotext prints as an X
    if not is_whole_block and (len(candidate.split()) > MAXIMUM_WORDS_OF_HEADING_INSIDE_BLOCK or "," in heading_name):
        return None
    number_text = numbered_match.group("number").rstrip(".")
    is_appendix_lettered = bool(APPENDIX_LETTER_PATTERN.match(numbered_match.group("number")))
    return RecognizedHeading(candidate, number_text.count(".") + 1, is_appendix_lettered)


def _read_marked_heading(line: str) -> RecognizedHeading | None:
    marked_match = MARKED_HEADING_PATTERN.fullmatch(line)
    title = clean_passage_text(marked_match[2]) if marked_match is not None else ""
    if marked_match is None or not title:
        return None
    return RecognizedHeading(title, len(marked_match[1]) - 1, APPENDIX_LETTER_PATTERN.match(title) is not None)


def _is_unnumbered_heading_name(line: str) -> bool:
    name = line.rstrip(":").casefold()
    return name in UNNUMBERED_HEADING_NAMES or LETTERED_APPENDIX_NAME_PATTERN.fullmatch(name) is not None


def _join_lone_section_numbers(page: Page) -> Page:
    """The page with each lone section number put before the heading below it: "3" and then "Monitoring Joint Plans"."""
    blocks = [list(block) for block in page]
    line_above: str | None = None  # None at the top of the page
    joined_heading: str | None = None
    for block, next_block, block_below in zip(blocks, blocks[1:], [*blocks[2:], [""]], strict=False):
        line_above = block[-2] if len(block) > 1 else line_above
        number, name = block[-1], next_block[0]
        line_below = next_block[1] if len(next_block) > 1 else block_below[0]
        stands_in_text = (line_above in (None, joined_heading) or _is_running_text(line_above)) and (
            _is_running_text(line_below) or line_below.rstrip(".") == f"{number.rstrip('.')}.1"
        )
        heading = f"{number} {name}"
        if (
            LONE_SECTION_NUMBER_PATTERN.fullmatch(number)
            and not NUMBERED_HEADING_PATTERN.match(name)
            and (stands_in_text or _is_unnumbered_heading_name(name))
            and recognize_heading_line(heading, is_whole_block=len(next_block) == 1)
        ):
            block.pop()
            next_block[0] = joined_heading = heading
        else:
            line_above = number
    return [block for block in blocks if block]


def _is_running_text(line: str) -> bool:
    return len(line) >= MINIMUM_CHARACTERS_OF_TEXT_LINE or line.endswith(SENTENCE_END_CHARACTERS)


def classify_section_heading(heading_title: str) -> SectionKind | None:
    """The kind named by a heading's words, or None when the words say nothing (e.g. '3 Monitoring joint plans')."""
    lowered_title = heading_title.casefold()
    for heading_keyword, section_kind in SECTION_KIND_BY_HEADING_KEYWORD:
        if heading_keyword in lowered_title:
            return section_kind
    return None


def _open_section_for_heading(heading: RecognizedHeading, previous_section: _OpenSection) -> _OpenSection:
    named_kind = classify_section_heading(heading.title)
    if heading.is_appendix_lettered and previous_section.top_level_kind in (
        SectionKind.APPENDIX,
        SectionKind.REFERENCES,
    ):
        named_kind = SectionKind.APPENDIX  # lettered sections after the references are appendices
    if heading.numbering_depth >= 2:  # a subsection: its own keyword, else its parent's kind
        if previous_section.top_level_kind == SectionKind.APPENDIX:
            named_kind = SectionKind.APPENDIX  # "### Further results" in an appendix belongs to it
        section_kind = named_kind or previous_section.top_level_kind
        return _OpenSection(heading.title, section_kind, previous_section.top_level_kind)
    section_kind = named_kind or SectionKind.OTHER
    return _OpenSection(heading.title, section_kind, section_kind)


def _merge_and_split_paragraphs(
    raw_paragraphs: list[tuple[int | None, _OpenSection, str]],
    passage_max_characters: int,
    passage_min_characters: int,
) -> list[tuple[int | None, _OpenSection, str]]:
    """Merge short paragraphs into the next one on the same page and section; split long ones at sentences."""
    merged: list[tuple[int | None, _OpenSection, str]] = []
    for page_number, section, paragraph_text in raw_paragraphs:
        if merged:
            previous_page, previous_section, previous_text = merged[-1]
            if (
                previous_page == page_number
                and previous_section is section
                and len(previous_text) < passage_min_characters
                and len(previous_text) + 1 + len(paragraph_text) <= passage_max_characters
            ):
                merged[-1] = (page_number, section, _join_paragraphs(previous_text, paragraph_text))
                continue
        merged.append((page_number, section, paragraph_text))
    bounded: list[tuple[int | None, _OpenSection, str]] = []
    for page_number, section, paragraph_text in merged:
        bounded.extend(
            (page_number, section, piece) for piece in split_text_at_sentences(paragraph_text, passage_max_characters)
        )
    return bounded


def _join_paragraphs(text: str, next_text: str) -> str:
    """One text of both, with a line end beside a table row and a space otherwise."""
    if not text or not next_text:
        return text or next_text
    meets_a_table_row = any(
        TABLE_CELL_SEPARATOR in f" {line} " for line in (text.rpartition("\n")[2], next_text.partition("\n")[0])
    )
    return f"{text}\n{next_text}" if meets_a_table_row else f"{text} {next_text}"


def split_text_at_sentences(text: str, maximum_characters: int) -> list[str]:
    """Pieces of at most `maximum_characters`, cut at sentence and row ends where possible (a very long sentence is
    cut at a word boundary)."""
    if len(text) <= maximum_characters:
        return [text]
    pieces: list[str] = []
    current_piece = ""
    first_sentence, *parts = SENTENCE_OR_ROW_BOUNDARY_PATTERN.split(text)
    for boundary, sentence in [("", first_sentence), *zip(parts[::2], parts[1::2], strict=True)]:
        while len(sentence) > maximum_characters:
            cut_index = sentence.rfind(" ", 0, maximum_characters)
            cut_index = cut_index if cut_index > maximum_characters // 2 else maximum_characters
            if current_piece:
                pieces.append(current_piece)
                current_piece = ""
            pieces.append(sentence[:cut_index].strip())
            sentence = sentence[cut_index:].strip()
        if current_piece and len(current_piece) + 1 + len(sentence) > maximum_characters:
            pieces.append(current_piece)
            current_piece = sentence
        else:
            current_piece = f"{current_piece}{boundary}{sentence}" if current_piece else sentence
    if current_piece:
        pieces.append(current_piece)
    return pieces


def join_extracted_lines(lines: list[str]) -> str:
    """Join a paragraph's lines, undoing end-of-line hyphenation ("moni-" + "tor" -> "monitor")."""
    joined_text = ""
    for line in lines:
        if joined_text and HYPHENATED_LINE_END_PATTERN.search(joined_text) and line[:1].islower():
            joined_text = joined_text[:-1] + line
        else:
            joined_text = f"{joined_text} {line}" if joined_text else line
    return joined_text


# A thin or no-break space that separates digit groups ("10 000"). NFKC would turn it into an ordinary space, and
# "10 000" would then read as two numbers, so the groups are joined first ("10000").
DIGIT_GROUP_SPACE_PATTERN = re.compile(r"(?<=\d)[\u2009\u202f\u00a0](?=\d{3}(?!\d))")
# NFKC would turn "10⁶" into "106", so a raised number is marked first ("10^6", "10^{-4}").
RAISED_NUMBER_PATTERN = re.compile(r"(?<=[\w)\]])[⁺⁻]?[⁰¹²³⁴-⁹]+")


def clean_passage_text(text: str) -> str:
    """Digit groups joined across a thin or no-break space, raised numbers marked, NFKC (ligatures such as 'ﬁ' become
    'fi'), soft hyphens and control characters removed, whitespace collapsed."""
    marked_text = RAISED_NUMBER_PATTERN.sub(
        lambda raised_match: script_as_text(
            SUPERSCRIPT_MARK, unicodedata.normalize("NFKC", raised_match[0]).replace("−", "-"), ""
        ),
        DIGIT_GROUP_SPACE_PATTERN.sub("", text),
    )
    normalized_text = unicodedata.normalize("NFKC", marked_text).replace("­", "")
    printable_text = "".join(
        character if character.isprintable() or character.isspace() else " " for character in normalized_text
    )
    return " ".join(printable_text.split())
