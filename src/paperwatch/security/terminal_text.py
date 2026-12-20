"""Keep characters that drive a terminal or hide text out of what paperwatch prints and logs.

Paper text, provider data, and model answers reach messages (an id the model chose, a title, a provider's error), and
messages reach the terminal, the journal, and log files. A terminal acts on control characters: ESC starts sequences
that set the window title, clear the screen, or write the clipboard; a carriage return overwrites the line; a line
feed starts a line that looks like the tool's own. Format characters (bidirectional overrides, zero-width
characters) reorder or hide what a reader sees. So at every sink such characters are shown as visible escapes:

  * `escape_hidden_characters(text)` writes each one as `\\uXXXX` (a surrogate pair above U+FFFF). Line feed and tab
    stay unless `keep_line_breaks=False`, which writes them as `\\n` and `\\t` too, for one-line messages. The escape
    form is also a valid JSON string escape of the same character, so JSON printed through it stays valid and means
    the same.
  * `EscapingTextStream` applies it to everything written to a stream; `escaping_standard_streams()` wraps
    standard output and standard error of the command line while a command runs.
"""

from __future__ import annotations

import io
import sys
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TextIO

# Control (Cc), format (Cf: bidirectional and zero-width characters), line and paragraph separators, surrogates.
HIDDEN_CHARACTER_CATEGORIES = frozenset({"Cc", "Cf", "Zl", "Zp", "Cs"})
LINE_BREAK_ESCAPES = {"\n": "\\n", "\t": "\\t"}


def _escape_character(character: str) -> str:
    code_point = ord(character)
    if code_point <= 0xFFFF:
        return f"\\u{code_point:04x}"
    offset = code_point - 0x10000
    return f"\\u{0xD800 + (offset >> 10):04x}\\u{0xDC00 + (offset & 0x3FF):04x}"


def is_hidden_character(character: str) -> bool:
    return unicodedata.category(character) in HIDDEN_CHARACTER_CATEGORIES


def escape_hidden_characters(text: str, *, keep_line_breaks: bool = True) -> str:
    """`text` with every control, format, separator, and surrogate character written as a visible escape. Line feed
    and tab are kept as they are when `keep_line_breaks` is True, and written as `\\n` and `\\t` otherwise."""
    if text.isprintable():  # the common case: nothing to do
        return text
    escaped_parts: list[str] = []
    for character in text:
        if character in LINE_BREAK_ESCAPES:
            escaped_parts.append(character if keep_line_breaks else LINE_BREAK_ESCAPES[character])
        elif is_hidden_character(character):
            escaped_parts.append(_escape_character(character))
        else:
            escaped_parts.append(character)
    return "".join(escaped_parts)


def render_on_one_line(text: str) -> str:
    """A message that cannot start a new line or drive a terminal, e.g. a stored job error."""
    return escape_hidden_characters(text, keep_line_breaks=False)


class EscapingTextStream(io.TextIOBase):
    """A text stream that writes everything through `escape_hidden_characters` (line breaks kept) to `target`."""

    def __init__(self, target: TextIO) -> None:
        super().__init__()
        self.target = target

    def write(self, text: str) -> int:
        self.target.write(escape_hidden_characters(text))
        return len(text)

    def flush(self) -> None:
        self.target.flush()

    def writable(self) -> bool:
        return True

    def isatty(self) -> bool:
        return self.target.isatty()

    def fileno(self) -> int:
        return self.target.fileno()

    @property
    def encoding(self) -> str:  # type: ignore[override]  # io.TextIOBase declares it as a plain attribute
        return self.target.encoding


@contextmanager
def escaping_standard_streams() -> Iterator[None]:
    """While the block runs, sys.stdout and sys.stderr escape hidden characters; the original streams come back
    afterwards. Nesting is harmless: an already escaping stream is not wrapped again."""
    original_stdout, original_stderr = sys.stdout, sys.stderr
    if not isinstance(original_stdout, EscapingTextStream):
        sys.stdout = EscapingTextStream(original_stdout)
    if not isinstance(original_stderr, EscapingTextStream):
        sys.stderr = EscapingTextStream(original_stderr)
    try:
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        sys.stdout, sys.stderr = original_stdout, original_stderr
