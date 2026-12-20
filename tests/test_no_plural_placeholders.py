"""Output never says "paper(s)": a count is written with its noun by `count_noun` (core/plurals.py), and on the
dashboard page by `plural` (static/js/format.js)."""

from __future__ import annotations

import re
from pathlib import Path

SOURCE_ROOT = Path(__file__).parent.parent / "src" / "paperwatch"
PLACEHOLDER_PATTERN = re.compile(r"[a-z]\((?:s|es)\)")
ALLOWED_TEXT = ("http(s)",)  # a URL scheme, not a plural
OUTSIDE_THE_SWEEP = ("deployment/", "core/plurals.py")
DASHBOARD_PAGE_DIR = SOURCE_ROOT / "interfaces" / "dashboard" / "static"


def test_no_message_in_the_source_uses_a_plural_placeholder():
    offending_lines = []
    for source_path in sorted(SOURCE_ROOT.rglob("*.py")) + sorted(DASHBOARD_PAGE_DIR.rglob("*.js")):
        relative_path = source_path.relative_to(SOURCE_ROOT).as_posix()
        if any(relative_path.startswith(prefix) or relative_path == prefix for prefix in OUTSIDE_THE_SWEEP):
            continue
        for line_number, line in enumerate(source_path.read_text().splitlines(), start=1):
            text = line
            for allowed in ALLOWED_TEXT:
                text = text.replace(allowed, "")
            if PLACEHOLDER_PATTERN.search(text):
                offending_lines.append(f"{relative_path}:{line_number}: {line.strip()}")
    assert offending_lines == []


def test_the_sweep_covers_the_dashboard_and_its_page_scripts():
    assert not any(prefix.startswith("interfaces/dashboard") for prefix in OUTSIDE_THE_SWEEP)
    assert len(sorted(DASHBOARD_PAGE_DIR.rglob("*.js"))) >= 15
