"""Where a renderer ends a sentence after text it did not write."""

from __future__ import annotations

SENTENCE_END_CHARACTERS = ".!?…"
CLOSING_CHARACTERS = "\"'”’)]»"  # may follow the punctuation that ends a sentence: 'annotators.)', 'said."'


def sentence_terminator(raw_text: str) -> str:
    """The full stop to print after `raw_text` (the text before Markdown escaping), or '' when the text already ends
    a sentence ("... annotators." needs no second full stop)."""
    trimmed_text = raw_text.rstrip().rstrip(CLOSING_CHARACTERS).rstrip()
    return "" if trimmed_text.endswith(tuple(SENTENCE_END_CHARACTERS)) else "."
