"""The text of a paper from arXiv's HTML version, which LaTeXML makes from the authors' LaTeX source.

`read_arxiv_html` writes the paper as plain text in reading order, in blocks separated by blank lines:

    ## 3 Method                         a section; "### " a subsection, "#### " one below it, and so on
    We minimize                         a paragraph; a displayed formula stands on its own line inside it
    L(x) = ∑_i x_i^2 (1)
    where x is ...
    Footnote: ...                       after the paragraph that refers to it

    Table 2: Results on two tasks.      a caption, then every table row on one line
    Method | AUROC | FPR
    Ours | 94.2 ± 0.3 | 10^{-4}

    ## References                       the bibliography, one block per entry
    ## Appendix A Proofs                every appendix says that it is one

Formulas come from their LaTeX source (formula_text.py), so superscripts and table columns survive, which a PDF's
text loses. The names of paragraphs and theorems ("Datasets.", "Theorem 1.") open their paragraph. Authors, contacts,
footnote marks, figures without their captions, navigation and page furniture are left out. A line of the paper never
begins with "## ", so nothing in a paper can pose as a heading.

A page that is no usable version of the paper raises UnusableHtmlPage: no paper in it, broken off, too short, without
sections, or full of conversion errors. The caller then tries the PDF.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

from paperwatch.pipeline.fulltext.formula_text import SUBSCRIPT_MARK, SUPERSCRIPT_MARK, formula_as_text, script_as_text
from paperwatch.pipeline.fulltext.html_page import (
    FORMULA_TAG,
    PICTURE_TAG,
    HtmlElement,
    UnusableHtmlPage,
    parse_html_page,
)

MINIMUM_BODY_CHARACTERS = 4000  # without the bibliography; the body of a usual paper has 20,000 and more
MAXIMUM_TEXT_CHARACTERS = 5_000_000
# LaTeXML marks every command it does not know. A few do no harm to the text around them.
MAXIMUM_CONVERSION_ERRORS = 20
FAILED_CONVERSION_PATTERN = re.compile(r"(?i)\bconversion\b[^.]{0,60}\b(?:failed|fatal error)\b")

HEADING_MARK = "#"
MAXIMUM_HEADING_LEVEL = 5
CELL_SEPARATOR = " | "
ABSTRACT_HEADING = "Abstract"
REFERENCES_HEADING = "References"  # the name the reading plan leaves out, whatever the paper calls its bibliography
MAXIMUM_SPANNED_COLUMNS = 100
MAXIMUM_CHARACTERS_OF_REPEATED_CELL = 100  # a label that spans rows is repeated in each of them

LEFT_OUT_CLASSES = frozenset(
    ["ltx_authors", "ltx_dates", "ltx_pagination", "ltx_ERROR", "ltx_phantom", "ltx_rule", "ltx_listing_data"]
    + ["ltx_note_mark", "ltx_tag_note", "ltx_note_type"]
)
FOOTNOTE_CLASSES = frozenset(["ltx_role_footnote", "ltx_role_footnotetext", "ltx_role_endnote"])
SECTION_CLASSES = frozenset(
    ["ltx_part", "ltx_chapter", "ltx_section", "ltx_subsection", "ltx_subsubsection", "ltx_appendix"]
    + ["ltx_bibliography", "ltx_index", "ltx_glossary"]
)
SECTION_TITLE_CLASSES = frozenset(class_name.replace("ltx_", "ltx_title_") for class_name in SECTION_CLASSES)
TITLES_WRITTEN_BY_THEIR_SECTION = frozenset(["ltx_title_abstract", "ltx_title_bibliography"])
BLOCK_CLASSES = frozenset(["ltx_para", "ltx_abstract", "ltx_theorem", "ltx_proof", "ltx_listing", "ltx_title_document"])
BLOCK_TAGS = frozenset(["article", "blockquote", "figure", "li", "pre", "section"])
LINE_TAGS = frozenset(["dd", "div", "dl", "dt", "figcaption", "h1", "h2", "h3", "h4", "h5", "h6", "ol", "p", "ul"])
LINE_CLASSES = frozenset(["ltx_p", "ltx_listingline", "ltx_caption"])
ROW_CLASSES = frozenset(["ltx_tr", "ltx_eqn_row"])
CELL_CLASSES = frozenset(["ltx_td", "ltx_th", "ltx_eqn_cell"])
SPAN_CLASS_PATTERN = re.compile(r"ltx_(colspan|rowspan)_(\d{1,4})")

# A thin or no-break space may join two digit groups (passages.clean_passage_text), so it is kept.
WHITESPACE_PATTERN = re.compile(r"[^\S\u2009\u202f\u00a0]+")
POSED_HEADING_PATTERN = re.compile(rf"^{HEADING_MARK}+(?={HEADING_MARK}\s)")
LETTERS_AS_NUMBER_PATTERN = re.compile(r"[A-Z]|[IVXL]+")
ORDINAL_ENDINGS = frozenset(["st", "nd", "rd", "th"])
SIGN_AT_START_PATTERN = re.compile(r"[±=<>≤≥≈~→]|× ")
OPEN_END_PATTERN = re.compile(r"(?:[±=<>≤≥≈→+-]|[_^][^\W_]+)$")
CHARACTERS_KEPT_OF_LINE = 32  # what script_as_text looks back at

type SpannedCells = dict[int, tuple[int, str]]  # column -> (rows a cell from above still covers, its text)


def read_arxiv_html(page: bytes) -> str:
    """The paper's text in the form of the module docstring. Raises UnusableHtmlPage with the reason."""
    root = parse_html_page(page.decode("utf-8", errors="replace"))
    article = next(
        (element for element in root.descendants() if element.tag == "article" and "ltx_document" in element.classes),
        None,
    )
    if article is None:
        raise UnusableHtmlPage("it holds no paper")
    if not article.is_closed:
        raise UnusableHtmlPage("it breaks off inside the paper")
    if FAILED_CONVERSION_PATTERN.search(_text_outside(root, article)):
        raise UnusableHtmlPage("it says that its conversion failed")
    conversion_errors = sum("ltx_ERROR" in element.classes for element in article.descendants())
    if conversion_errors > MAXIMUM_CONVERSION_ERRORS:
        raise UnusableHtmlPage(f"it has {conversion_errors} conversion errors")
    writer = _TextWriter()
    writer.write_children(article)
    blocks = writer.finish()
    if writer.body_characters < MINIMUM_BODY_CHARACTERS:
        raise UnusableHtmlPage(f"it holds only {writer.body_characters} characters of the paper")
    if writer.sections_written == 0:
        raise UnusableHtmlPage("it has no sections")
    return "\n\n".join("\n".join(lines) for lines in blocks) + "\n"


def _text_outside(root: HtmlElement, article: HtmlElement) -> str:
    return " ".join(
        child
        for element in root.descendants()
        if element is not article
        for child in element.children
        if isinstance(child, str) and child.strip()
    )


class _TextWriter:
    """Writes elements as lines in blocks. A second writer, for a table cell or a title, collects one line."""

    def __init__(self, *, writes_one_line: bool = False) -> None:
        self.writes_one_line = writes_one_line
        self.blocks: list[list[str]] = [[]]
        self.footnotes: list[str] = []  # of the block being written
        self.sections_written = 0
        self.body_characters = 0
        self._pieces: list[str] = []  # of the line being written
        self._end_of_line = ""
        self._opening = ""  # a list mark or the name of a paragraph: opens the next line
        self._needs_space = False  # a letter or digit that follows would run into what stands there
        self._section_level = 0
        self._is_in_bibliography = False
        self._characters_written = 0

    def finish(self) -> list[list[str]]:
        self._end_block()
        if self._opening:
            self._write_opening_alone()
        return [lines for lines in self.blocks if lines]

    def write_children(self, element: HtmlElement) -> None:
        for child in element.children:
            if isinstance(child, str):
                self._write_words(child)
            else:
                self._write_element(child)

    def _write_element(self, element: HtmlElement) -> None:
        tag, classes = element.tag, element.classes
        if classes & LEFT_OUT_CLASSES:
            return
        if tag == FORMULA_TAG:
            self._write_formula(element.attributes.get("alttext", ""))
        elif tag == PICTURE_TAG:
            self._write_framed_paragraphs(element)
        elif tag == "br":
            self._write_words(" ")
        elif "ltx_note" in classes:
            if classes & FOOTNOTE_CLASSES:
                self.footnotes.append(self._on_one_line(element))
                self._close_gap()
        elif "ltx_title" in classes:
            self._write_title(element)
        elif "ltx_tabular" in classes:
            self._write_table(element)
        elif "ltx_eqn_table" in classes:
            self._write_equation(element)
        elif "ltx_tag_item" in classes:
            self._opening = self._on_one_line(element)
        elif "ltx_tag" in classes or "ltx_bibblock" in classes:
            if "ltx_bibblock" in classes:
                self._write_words(" ")
            self.write_children(element)
            self._needs_space = True
        elif tag in ("sup", "sub"):
            self._write_script(SUPERSCRIPT_MARK if tag == "sup" else SUBSCRIPT_MARK, self._on_one_line(element))
        elif classes & SECTION_CLASSES:
            self._write_section(element)
        else:
            self._write_container(element)

    # ---- sections, blocks, lines ------------------------------------------------------------------------------------

    def _write_section(self, section: HtmlElement) -> None:
        self._end_block()
        self._section_level += 1
        was_in_bibliography = self._is_in_bibliography
        if "ltx_bibliography" in section.classes:
            self._is_in_bibliography = True
            self._write_heading(1, REFERENCES_HEADING)
        self.write_children(section)
        self._end_block()
        self._is_in_bibliography = was_in_bibliography
        self._section_level -= 1

    def _write_container(self, element: HtmlElement) -> None:
        if element.tag in BLOCK_TAGS or element.classes & BLOCK_CLASSES:
            end = self._end_block
        elif element.tag in LINE_TAGS or element.classes & LINE_CLASSES:
            end = self._end_line
        else:
            self.write_children(element)
            return
        end()
        if "ltx_abstract" in element.classes:
            self._write_heading(1, ABSTRACT_HEADING)
        self.write_children(element)
        end()

    def _write_framed_paragraphs(self, picture: HtmlElement) -> None:
        """A frame around text (tcolorbox: a prompt, a key finding) is a drawing with paragraphs set into it. Text
        that is no paragraph is a label of the drawing and left out."""
        for child in picture.children:
            if isinstance(child, HtmlElement) and any("ltx_p" in inner.classes for inner in child.descendants()):
                self._end_block()
                self.write_children(child)
                self._end_block()

    def _write_title(self, title: HtmlElement) -> None:
        if title.classes & TITLES_WRITTEN_BY_THEIR_SECTION:
            return
        if "ltx_title_document" in title.classes:
            self._write_container(HtmlElement("p", title.classes - {"ltx_title"}, {}, title.children))
        elif title.classes & SECTION_TITLE_CLASSES:
            number = " ".join(self._on_one_line(tag) for tag in _tags_of(title))
            name = self._on_one_line(
                HtmlElement(title.tag, children=[child for child in title.children if not _is_tag(child)])
            )
            is_appendix = "ltx_title_appendix" in title.classes
            if number.startswith("-"):  # IEEE style: an appendix without a number, whose parts are "-A", "-A1", "-B"
                number = number[1:]
                is_appendix = is_appendix or self._section_level == 1
            self.sections_written += 1
            self._write_heading(self._section_level, _heading_text(number, name, is_appendix=is_appendix))
        else:  # the name of a paragraph or a theorem
            self._end_line()
            name = self._on_one_line(title)
            self._opening = f"{self._opening} {name}".strip() + ("." if name[-1:].isalnum() else "")

    def _write_heading(self, level: int, text: str) -> None:
        self._end_block()
        if self._opening:
            self._write_opening_alone()
        if text:
            marks = HEADING_MARK * (1 + max(1, min(level, MAXIMUM_HEADING_LEVEL)))
            self.blocks += [[f"{marks} {text}"], []]

    def _write_opening_alone(self) -> None:
        opening, self._opening = self._opening, ""
        self._add_line(opening)
        self._end_block()

    def _end_block(self) -> None:
        self._end_line()
        if self.blocks[-1]:
            self.blocks.append([])
        if not self.writes_one_line:
            footnotes, self.footnotes = self.footnotes, []
            for footnote in filter(None, footnotes):
                self._add_line(f"Footnote: {footnote}")
                self.blocks.append([])

    def _end_line(self) -> None:
        line = _collapse_whitespace("".join(self._pieces))
        self._pieces, self._end_of_line, self._needs_space = [], "", False
        if line:
            opening, self._opening = self._opening, ""
            self._add_line(f"{opening} {line}".strip())

    def _add_line(self, line: str) -> None:
        self.blocks[-1].append(POSED_HEADING_PATTERN.sub("", line))
        if not self._is_in_bibliography:
            self.body_characters += len(line)

    # ---- the text of a line -----------------------------------------------------------------------------------------

    def _write_piece(self, piece: str) -> None:
        self._characters_written += len(piece)
        if self._characters_written > MAXIMUM_TEXT_CHARACTERS:
            raise UnusableHtmlPage(f"its text is longer than {MAXIMUM_TEXT_CHARACTERS} characters")
        self._pieces.append(piece)
        self._end_of_line = (self._end_of_line + piece)[-CHARACTERS_KEPT_OF_LINE:]
        self._needs_space = False

    def _write_words(self, words: str) -> None:
        self._write_piece(f" {words}" if self._needs_space and words[:1].isalnum() else words)

    def _close_gap(self) -> None:
        """Take back the space before a footnote mark: "gradients" and then ". The", not "gradients . The"."""
        if self._pieces and self._pieces[-1][-1:].isspace():
            self._pieces[-1] = self._pieces[-1].rstrip()
            self._end_of_line = self._end_of_line.rstrip()
            self._needs_space = True

    def _write_formula(self, latex: str) -> None:
        formula = formula_as_text(latex)
        if not formula:
            return
        needs_space_before = SIGN_AT_START_PATTERN.match(formula) and not self._end_of_line[-1:].isspace()
        self._write_piece(f" {formula}" if needs_space_before else formula)
        self._needs_space = OPEN_END_PATTERN.search(formula) is not None

    def _write_script(self, mark: str, script: str) -> None:
        if mark == SUPERSCRIPT_MARK and script in ORDINAL_ENDINGS and self._end_of_line[-1:].isdigit():
            self._write_piece(script)  # 1st, 2nd
            return
        self._write_piece(script_as_text(mark, script, self._end_of_line))
        self._needs_space = True

    def _on_one_line(self, element: HtmlElement) -> str:
        """The element's text on one line; the footnotes in it go to the block being written."""
        writer = _TextWriter(writes_one_line=True)
        writer.write_children(element)
        lines = [line for block in writer.finish() for line in block]
        self.footnotes += writer.footnotes
        return " ".join(lines)

    # ---- tables and displayed formulas ------------------------------------------------------------------------------

    def _write_equation(self, table: HtmlElement) -> None:
        self._end_line()
        for row in _rows_of(table):
            self._write_words(" ".join(self._on_one_line(cell) for cell in _cells_of(row)))
            self._end_line()

    def _write_table(self, table: HtmlElement) -> None:
        if self.writes_one_line:  # a table in a cell breaks the lines of a label
            for row in _rows_of(table):
                self._write_words(" " + " ".join(self._on_one_line(cell) for cell in _cells_of(row)) + " ")
            return
        self._end_line()
        if _only_arranges_other_tables(table):
            for row in _rows_of(table):
                for cell in _cells_of(row):
                    self.write_children(cell)
                    self._end_line()
            return
        for cells in self._rows_with_spanned_cells(table):
            self._write_words(CELL_SEPARATOR.join(cells))
            self._end_line()

    def _rows_with_spanned_cells(self, table: HtmlElement) -> Iterator[list[str]]:
        """The cells of each row, every cell in its column: a cell that spans columns is followed by empty ones, and
        one that spans rows is repeated in them. Rows without text are left out, and so are empty cells at the end."""
        from_above: SpannedCells = {}
        for row in _rows_of(table):
            cells: list[str] = []
            to_below: SpannedCells = {}
            for cell in _cells_of(row):
                _take_cells_from_above(cells, from_above, to_below)
                text = self._on_one_line(cell)
                columns, rows = _span_of(cell, "colspan"), _span_of(cell, "rowspan")
                if rows > 1:
                    label = text if len(text) <= MAXIMUM_CHARACTERS_OF_REPEATED_CELL else ""
                    to_below |= {len(cells) + offset: (rows - 1, "" if offset else label) for offset in range(columns)}
                cells += [text, *[""] * (columns - 1)]
            _take_cells_from_above(cells, from_above, to_below)
            from_above = to_below | {
                column: (rows_left - 1, text) for column, (rows_left, text) in from_above.items() if rows_left > 1
            }
            while cells and not cells[-1]:
                cells.pop()
            if cells:
                yield cells


def _take_cells_from_above(cells: list[str], from_above: SpannedCells, to_below: SpannedCells) -> None:
    """Continue the row with the cells of earlier rows that reach down into its next columns."""
    while (column := len(cells)) in from_above:
        rows_left, text = from_above.pop(column)
        cells.append(text)
        if rows_left > 1:
            to_below[column] = (rows_left - 1, text)


def _collapse_whitespace(text: str) -> str:
    return WHITESPACE_PATTERN.sub(" ", text).strip()


def _heading_text(number: str, name: str, *, is_appendix: bool) -> str:
    """ "3.2 Monitor design", "II. Related work", "Appendix A Proofs", "Appendix: Author contributions"."""
    if is_appendix and "appendi" not in f"{number} {name}".casefold():
        return f"Appendix {number} {name}" if number else f"Appendix: {name}"
    if LETTERS_AS_NUMBER_PATTERN.fullmatch(number):
        number += "."
    return f"{number} {name}".strip()


def _is_tag(child: HtmlElement | str) -> bool:
    return isinstance(child, HtmlElement) and "ltx_tag" in child.classes


def _tags_of(title: HtmlElement) -> list[HtmlElement]:
    """The number of a section, which LaTeXML calls its tag."""
    return [child for child in title.children if isinstance(child, HtmlElement) and _is_tag(child)]


def _rows_of(table: HtmlElement) -> list[HtmlElement]:
    return _nearest(table, ROW_CLASSES, "tr")


def _cells_of(row: HtmlElement) -> list[HtmlElement]:
    return [
        child
        for child in row.children
        if isinstance(child, HtmlElement) and (child.tag in ("td", "th") or child.classes & CELL_CLASSES)
    ]


def _nearest(element: HtmlElement, class_names: frozenset[str], tag: str) -> list[HtmlElement]:
    """The elements of that class or tag in `element`, without those inside another one."""
    found: list[HtmlElement] = []
    to_visit = [child for child in reversed(element.children) if isinstance(child, HtmlElement)]
    while to_visit:
        candidate = to_visit.pop()
        if candidate.tag == tag or candidate.classes & class_names:
            found.append(candidate)
        else:
            to_visit.extend(child for child in reversed(candidate.children) if isinstance(child, HtmlElement))
    return found


def _only_arranges_other_tables(table: HtmlElement) -> bool:
    """Whether a cell holds a table with columns of its own (tables side by side)."""
    return any(
        "ltx_tabular" in inner.classes and any(len(_cells_of(row)) > 1 for row in _rows_of(inner))
        for row in _rows_of(table)
        for cell in _cells_of(row)
        for inner in cell.descendants()
    )


def _span_of(cell: HtmlElement, kind: str) -> int:
    """How many columns or rows the cell covers, from the attribute or from LaTeXML's class (ltx_colspan_3)."""
    written = cell.attributes.get(kind, "")
    for class_name in cell.classes:
        class_match = SPAN_CLASS_PATTERN.fullmatch(class_name)
        if class_match is not None and class_match[1] == kind:
            written = class_match[2]
    if not re.fullmatch(r"\d{1,4}", written):
        return 1
    return max(1, min(int(written), MAXIMUM_SPANNED_COLUMNS if kind == "colspan" else 9999))
