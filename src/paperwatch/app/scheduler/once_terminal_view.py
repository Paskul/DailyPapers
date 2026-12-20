"""What the terminal shows of the children's output during `paperwatch run --once`: one short line per event.

The log files keep every line in full (paperwatch.app.scheduler.child_logs); this view is for a person watching one
run. It receives each line after the service log redaction, so it never shows more than the log does.

  collect  every stage line; a long one (up to 300 characters) is cut to its label and its first numbers: internal
           search ids and parenthesised details after the label are dropped, the rest stops at its first ';' and at about
           CONDENSED_LINE_CHARACTERS characters. A short line (a progress line, an announcement) stays whole.
  work     one line per finished job, named by what it did ("reading", "abstract rating", ...), without job ids;
           "no job is due" and the worker's start and stop lines are left out.
  report   nothing on success: the run's closing summary names the report.
  any      a failure ("paperwatch: FAILED [component] ...") and its hint lines, always.
"""

from __future__ import annotations

import re

CONDENSED_LINE_CHARACTERS = 110
SHORT_LINE_CHARACTERS = 140  # a line this short is shown as it is
FAILURE_MARKER = "FAILED ["
JOB_KIND_LABELS = {
    "abstract_triage": "abstract rating",
    "review_paper": "reading",
    "compare_reviews": "comparison",
}
COMPLETED_JOB_PATTERN = re.compile(r"^work: completed (?P<kind>[a-z_]+) j_[0-9a-f]+: (?P<rest>.*)$")
INTERNAL_SEARCH_ID_PATTERN = re.compile(r"\s[\w.-]+:tpc_[0-9a-f]+(?::[\w.-]+)*")
WORKER_LINES_LEFT_OUT = ("work: no job is due", "paperwatch worker started", "paperwatch worker stopped")


def condense_child_line(command: str, line: str) -> str | None:
    """The terminal form of one (redacted) output line of `command`, or None to leave it out of the terminal."""
    if FAILURE_MARKER in line or line.startswith(("  hint: ", "  - ")):
        return _cut(line.strip(), SHORT_LINE_CHARACTERS)
    if not line.strip() or line[0].isspace():
        return None
    if command == "collect":
        return condense_stage_line(line)
    if command == "work":
        return _condense_work_line(line)
    return None


def condense_stage_line(line: str) -> str:
    """'OpenAlex recent openalex-recent:tpc_..:d5: 1 page, 100 records, 96 new, ...; capped (...)' ->
    'OpenAlex recent: 1 page, 100 records, 96 new, ...'."""
    if len(line) <= SHORT_LINE_CHARACTERS:
        return line
    without_ids = INTERNAL_SEARCH_ID_PATTERN.sub("", line)
    label, separator, body = _split_outside_parentheses(without_ids, ": ")
    if not separator:
        label, body = "", without_ids
    first_clause = _split_outside_parentheses(body, "; ")[0]
    condensed_body = re.sub(r"\s+([,.:])", r"\1", re.sub(r"\s+", " ", _drop_parenthesised_parts(first_clause))).strip()
    condensed_label = re.sub(r"\s+", " ", label).strip()  # its parentheses name the search: they stay
    return _cut(
        f"{condensed_label}: {condensed_body}" if condensed_label else condensed_body, CONDENSED_LINE_CHARACTERS
    )


def _condense_work_line(line: str) -> str | None:
    if line.startswith(WORKER_LINES_LEFT_OUT):
        return None
    if completed := COMPLETED_JOB_PATTERN.match(line):
        kind = completed.group("kind")
        return _cut(f"{JOB_KIND_LABELS.get(kind, kind)}: {completed.group('rest')}", SHORT_LINE_CHARACTERS)
    return _cut(line.removeprefix("work: "), SHORT_LINE_CHARACTERS)


def _split_outside_parentheses(text: str, separator: str) -> tuple[str, str, str]:
    """Like str.partition, but ignoring separators inside parentheses or brackets."""
    depth = 0
    for position, character in enumerate(text):
        if character in "([":
            depth += 1
        elif character in ")]":
            depth = max(0, depth - 1)
        elif depth == 0 and text.startswith(separator, position):
            return text[:position], separator, text[position + len(separator) :]
    return text, "", ""


def _drop_parenthesised_parts(text: str) -> str:
    kept: list[str] = []
    depth = 0
    for character in text:
        if character == "(":
            depth += 1
        elif character == ")" and depth:
            depth -= 1
        elif depth == 0:
            kept.append(character)
    return "".join(kept)


def _cut(text: str, maximum_characters: int) -> str:
    """At most `maximum_characters`, cut after the last complete comma-separated part that fits."""
    if len(text) <= maximum_characters:
        return text
    head = text[:maximum_characters]
    cut_at = head.rfind(", ")
    return (head[:cut_at] if cut_at > maximum_characters // 2 else head.rstrip()) + " ..."
