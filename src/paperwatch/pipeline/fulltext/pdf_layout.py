"""Text as pdftotext prints it, read as pages of blocks of lines, with two effects of the page layout undone.

  * Headings set in small capitals come out split: "I NTRODUCTION", "IV. E XPERIMENTS", "R EFERENCES". In a paper with
    two columns they also stand inside the block of the paragraphs around them. The words are joined again and the
    line becomes a block of its own, so the heading rules of passages.py see an ordinary heading.
  * Page numbers stand among the paragraphs. They are removed; a lone number anywhere else is a table cell or the
    tick of an axis, belongs to the paper, and stays.
Both need evidence from the text itself. Without it the text stays as it is.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

FORM_FEED = "\f"  # pdftotext ends every page with one
BLOCK_SEPARATOR_PATTERN = re.compile(r"\n\s*\n")

SPLIT_CAPITALS_PATTERN = re.compile(r"\b([A-Z]) ([A-Z]{2,})\b")  # "R ELATED"
SPACE_BEFORE_HYPHEN_PATTERN = re.compile(r"(?<=[A-Z]) -(?=[A-Z])")  # "SELF -SUPERVISED", once its words are joined
CAPITALS_THAT_ARE_WORDS = frozenset("AI")  # "A METHOD FOR ...", "I AM"
WORD_PATTERN = re.compile(r"[^\W\d_]+")

PAGE_NUMBER_PATTERN = re.compile(r"(?:page\s+)?(\d{1,4})(?:\s*(?:/|of)\s*\d{1,4})?", re.IGNORECASE)
BLOCKS_AT_PAGE_TOP = 2  # a running title may stand above the page number
BLOCKS_AT_PAGE_BOTTOM = 3  # a short line may follow it, such as the number of an equation: "(4)"
MAXIMUM_CHARACTERS_BELOW_PAGE_NUMBER = 30

type Block = list[str]  # the lines of one block, stripped, none empty
type Page = list[Block]


def read_pdf_pages(extracted_text: str, *, heading_words: frozenset[str]) -> list[Page]:
    """The pages of an extracted text, repaired. `heading_words`: the words of common headings, in lower case."""
    paper_words = _words_in_running_text(extracted_text) if SPLIT_CAPITALS_PATTERN.search(extracted_text) else set()
    pages: list[Page] = []
    for page_text in extracted_text.split(FORM_FEED):
        page: Page = []
        for block in blocks_of(page_text):
            page.extend(_split_at_rejoined_lines(block, heading_words, paper_words))
        pages.append(page)
    _remove_page_numbers(pages)
    return pages


def blocks_of(page_text: str) -> list[Block]:
    """The blocks between empty lines."""
    blocks = (
        [line.strip() for line in block_text.splitlines() if line.strip()]
        for block_text in BLOCK_SEPARATOR_PATTERN.split(page_text)
    )
    return [block for block in blocks if block]


# --------------------------------------------------------------------------------------------------------------------
# Small capitals
# --------------------------------------------------------------------------------------------------------------------


def _words_in_running_text(extracted_text: str) -> set[str]:
    """Every word that is not printed in capitals only: "NTRODUCTION" in a split heading is no evidence of a word."""
    return {word.casefold() for word in WORD_PATTERN.findall(extracted_text) if not word.isupper()}


def _split_at_rejoined_lines(block: Block, heading_words: frozenset[str], paper_words: set[str]) -> list[Block]:
    blocks: list[Block] = [[]]
    for line in block:
        rejoined_line = _rejoin_split_capitals(line, heading_words, paper_words)
        if rejoined_line == line:
            blocks[-1].append(line)
        else:
            blocks += [[rejoined_line], []]
    return [block for block in blocks if block]


def _rejoin_split_capitals(line: str, heading_words: frozenset[str], paper_words: set[str]) -> str:
    """The line with its split words joined, if it is a line of capitals (another line is returned unchanged).

    A pair is one word if that word is common in headings or if the paper prints it elsewhere; after a capital that is
    a word by itself, only if the paper does not also print the remainder ("A CROSS CHECK" is not "ACROSS CHECK").
    One such word shows that the line is set in small capitals, so a remainder that is no word is then joined too."""
    if not line.isupper():
        return line

    def is_surely_one_word(capital: str, remainder: str) -> bool:
        word = f"{capital}{remainder}".casefold()
        return word in heading_words or (
            word in paper_words and (capital not in CAPITALS_THAT_ARE_WORDS or remainder.casefold() not in paper_words)
        )

    if not any(is_surely_one_word(*pair) for pair in SPLIT_CAPITALS_PATTERN.findall(line)):
        return line

    def rejoin(pair: re.Match[str]) -> str:
        capital, remainder = pair.groups()
        is_remainder_of_a_word = capital not in CAPITALS_THAT_ARE_WORDS and remainder.casefold() not in paper_words
        is_one_word = is_surely_one_word(capital, remainder) or is_remainder_of_a_word
        return capital + remainder if is_one_word else pair.group()

    return SPACE_BEFORE_HYPHEN_PATTERN.sub("-", SPLIT_CAPITALS_PATTERN.sub(rejoin, line))


# --------------------------------------------------------------------------------------------------------------------
# Page numbers
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _EdgeNumber:
    """A lone number that can be the page's number, because it stands at an edge of the page."""

    number: int
    block_index: int
    line_index: int
    is_at_bottom: bool


def _remove_page_numbers(pages: list[Page]) -> None:
    """Remove the page number of each page: a lone number at an edge of the page that keeps step with the pages.

    In step means that the printed number is ahead of the page's place in the file by the same amount on at least two
    pages (a journal article may start at page 1311), or that a page shows its own number at the bottom."""
    if len(pages) < 2:
        return  # no form feed, so the text has no pages
    numbers_by_page = [_lone_numbers_at_edges(page) for page in pages]
    pages_by_lead: Counter[int] = Counter()
    for page_index, edge_numbers in enumerate(numbers_by_page):
        pages_by_lead.update({edge.number - page_index for edge in edge_numbers})
    if not pages_by_lead:
        return
    # The lead most pages agree on; among equals 1, the page's own number (page_index starts at 0).
    lead, supporting_pages = max(pages_by_lead.items(), key=lambda item: (item[1], item[0] == 1))
    for page_index, (page, edge_numbers) in enumerate(zip(pages, numbers_by_page, strict=True)):
        for edge in edge_numbers:
            if edge.number - page_index == lead and (supporting_pages > 1 or (lead == 1 and edge.is_at_bottom)):
                del page[edge.block_index][edge.line_index]
                break
        page[:] = [block for block in page if block]


def _lone_numbers_at_edges(page: Page) -> list[_EdgeNumber]:
    """The lines at the top and at the bottom of the page that are only a number. The bottom comes first: "4" at the top
    can also be the number of a section that starts there."""
    places: list[tuple[int, int, bool]] = []  # (block, line, is at the bottom)
    for block_index in range(len(page) - 1, max(-1, len(page) - 1 - BLOCKS_AT_PAGE_BOTTOM), -1):
        block = page[block_index]
        places.append((block_index, len(block) - 1, True))
        if len(block) > 1 or len(block[0]) > MAXIMUM_CHARACTERS_BELOW_PAGE_NUMBER:
            break
    for block_index, block in enumerate(page[:BLOCKS_AT_PAGE_TOP]):
        places.append((block_index, 0, False))
        if len(block) > 1:
            break
    edge_numbers: list[_EdgeNumber] = []
    for block_index, line_index, is_at_bottom in places:
        number_match = PAGE_NUMBER_PATTERN.fullmatch(page[block_index][line_index])
        if number_match is not None:
            edge_numbers.append(_EdgeNumber(int(number_match[1]), block_index, line_index, is_at_bottom))
    return edge_numbers
