"""Read a label sheet back: the answers a person gave in `would_read` (label_sample.py writes the empty sheet).

A spreadsheet program may have saved the file its own way, so the reader takes UTF-8 with or without a byte-order
mark, UTF-16 with one, a comma, semicolon or tab as the separator, any order of the columns and any further ones.
Only three columns count: `topic_key`, `paper_id` and `would_read` (yes/no, y/n, true/false or 1/0, upper or lower
case; empty means not graded). Rows are numbered as a spreadsheet numbers them: the header is row 1.

No message repeats what the other columns hold (one of them is your private question), nor a long value found in a
column where it does not belong.
"""

from __future__ import annotations

import codecs
import csv
import io
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from paperwatch.core.errors import SourceInputError
from paperwatch.core.plurals import count_noun

TOPIC_COLUMN = "topic_key"
PAPER_COLUMN = "paper_id"
ANSWER_COLUMN = "would_read"
SEPARATORS = (",", ";", "\t")
YES_ANSWERS = frozenset({"yes", "y", "true", "1"})
NO_ANSWERS = frozenset({"no", "n", "false", "0"})
MAXIMUM_ROWS_NAMED = 10
LONGEST_ANSWER_REPEATED = 20  # characters of a wrong answer that a message may repeat


@dataclass(frozen=True)
class SheetGrade:
    """One graded row. Topic key and paper id are what the cells hold: neither was checked against the database."""

    row_number: int
    topic_key: str
    paper_id: str
    would_read: bool


@dataclass(frozen=True)
class LabelSheet:
    row_count: int  # rows below the header that hold anything
    grades: tuple[SheetGrade, ...]  # one per graded paper and topic, in the sheet's order


class LabelSheetInvalid(SourceInputError):
    """The sheet has rows that cannot be read as grades; `detail_lines` names each (at most MAXIMUM_ROWS_NAMED)."""

    def __init__(self, sheet_label: str, problems: Sequence[str]) -> None:
        super().__init__(
            f"{sheet_label}: {count_noun(len(problems), 'row')} cannot be read",
            operator_hint=f"write yes or no in {ANSWER_COLUMN}, or leave it empty for a paper you did not grade",
        )
        self.detail_lines = name_rows(problems)


def name_rows(row_messages: Sequence[str]) -> tuple[str, ...]:
    """The first MAXIMUM_ROWS_NAMED messages, and how many more there are."""
    further_count = len(row_messages) - MAXIMUM_ROWS_NAMED
    return (*row_messages[:MAXIMUM_ROWS_NAMED], *([f"and {further_count} more"] if further_count > 0 else []))


def read_label_sheet(sheet_path: Path) -> LabelSheet:
    """The grades of the sheet at `sheet_path`. Raises SourceInputError when the file cannot be read, lacks one of the
    three columns, or holds an answer that is neither yes nor no, or two different answers for one paper and topic."""
    sheet_label = f"label sheet {sheet_path}"
    try:
        sheet_bytes = sheet_path.read_bytes()
    except OSError as read_error:
        raise SourceInputError(f"cannot read {sheet_label}: {read_error}") from read_error
    try:
        return _parse_label_sheet(_decode(sheet_bytes), sheet_label)
    except csv.Error as csv_error:
        raise SourceInputError(f"{sheet_label} is not a readable CSV file: {csv_error}") from csv_error


def _decode(sheet_bytes: bytes) -> str:
    """Bytes of an older one-byte encoding become replacement characters: they can only stand in names and free text,
    which nothing here reads."""
    if sheet_bytes.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return sheet_bytes.decode("utf-16", errors="replace")
    return sheet_bytes.decode("utf-8-sig", errors="replace")


def _parse_label_sheet(sheet_text: str, sheet_label: str) -> LabelSheet:
    needed_columns = (TOPIC_COLUMN, PAPER_COLUMN, ANSWER_COLUMN)
    for separator in SEPARATORS:
        rows = csv.reader(io.StringIO(sheet_text, newline=""), delimiter=separator)
        header = [name.strip().casefold() for name in next(rows, [])]
        if all(column in header for column in needed_columns):
            break
    else:
        raise SourceInputError(
            f"{sheet_label} needs the columns {', '.join(needed_columns)} in its first row",
            operator_hint="`paperwatch label-sample OUTPUT.csv` writes such a sheet",
        )
    positions = [header.index(column) for column in needed_columns]
    row_count = 0
    problems: list[str] = []
    grade_by_pair: dict[tuple[str, str], SheetGrade] = {}
    for row_number, row in enumerate(rows, start=2):
        if not any(cell.strip() for cell in row):
            continue
        row_count += 1
        topic_key, paper_id, answer = (row[index].strip() if index < len(row) else "" for index in positions)
        if not answer:
            continue
        if answer.casefold() not in YES_ANSWERS | NO_ANSWERS:
            shown = repr(answer) if len(answer) <= LONGEST_ANSWER_REPEATED else f"a text of {len(answer)} characters"
            problems.append(f"row {row_number}: {ANSWER_COLUMN} holds {shown}, not yes or no")
            continue
        grade = SheetGrade(row_number, topic_key, paper_id, answer.casefold() in YES_ANSWERS)
        earlier = grade_by_pair.setdefault((topic_key, paper_id), grade)
        if earlier.would_read != grade.would_read:
            problems.append(f"row {row_number}: the answer differs from row {earlier.row_number}, the same paper")
    if problems:
        raise LabelSheetInvalid(sheet_label, problems)
    return LabelSheet(row_count, tuple(grade_by_pair.values()))
