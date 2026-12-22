"""Text as pdftotext prints it, read as pages of blocks of lines, with an effect of the page layout undone.

Headings set in small capitals come out split: "I NTRODUCTION", "IV. E XPERIMENTS", "R EFERENCES". In a paper with two
columns they also stand inside the block of the paragraphs around them. The words are joined again and the line becomes
a block of its own, so the heading rules of passages.py see an ordinary heading. That needs evidence from the text
itself; without it the text stays as it is.
"""

from __future__ import annotations

import re

FORM_FEED = "\f"  # pdftotext ends every page with one
BLOCK_SEPARATOR_PATTERN = re.compile(r"\n\s*\n")

SPLIT_CAPITALS_PATTERN = re.compile(r"\b([A-Z]) ([A-Z]{2,})\b")  # "R ELATED"
SPACE_BEFORE_HYPHEN_PATTERN = re.compile(r"(?<=[A-Z]) -(?=[A-Z])")  # "SELF -SUPERVISED", once its words are joined
CAPITALS_THAT_ARE_WORDS = frozenset("AI")  # "A METHOD FOR ...", "I AM"
WORD_PATTERN = re.compile(r"[^\W\d_]+")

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
