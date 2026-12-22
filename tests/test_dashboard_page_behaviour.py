"""The page's scripts that decide something, run in a JavaScript engine: node, or the one macOS brings (skipped where
neither exists)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from test_dashboard_page import STATIC_DIR

MACOS_ENGINE = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc")


def run_module(tmp_path: Path, code: str) -> object:
    """The JSON the module `code` passes to `report(...)`; it imports the page's scripts from "./js/"."""
    node = shutil.which("node")
    if node is None and not MACOS_ENGINE.exists():
        pytest.skip("no JavaScript engine")
    shutil.copytree(STATIC_DIR / "js", tmp_path / "js")
    (tmp_path / "package.json").write_text('{"type": "module"}')
    (tmp_path / "check.js").write_text(
        "const report = (value) => (globalThis.print || console.log)(JSON.stringify(value));\n" + code
    )
    command = [node, "check.js"] if node else [str(MACOS_ENGINE), "-m", "check.js"]
    finished = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=30, check=True)
    return json.loads(finished.stdout)


def test_the_paper_page_shows_the_rating_that_counted(tmp_path):
    answer = run_module(
        tmp_path,
        """
import { countedRating } from "./js/views/paper.js";
const scoring = { applied_ratings: { evidence_strength: 1, question_fit: 4 },
  proposed_ratings: { evidence_strength: 3, question_fit: 4, relative_value: 2 } };
report(["evidence_strength", "question_fit", "relative_value"].map((name) =>
  countedRating(name, { rating: scoring.proposed_ratings[name] }, scoring)));
""",
    )
    assert answer == [
        {"value": 1, "remark": "proposed 3; capped at 1 for an abstract-only review"},
        {"value": 4, "remark": ""},
        {"value": None, "remark": "comparison unavailable"},
    ]
