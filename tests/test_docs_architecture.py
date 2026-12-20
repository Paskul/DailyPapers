"""docs/ARCHITECTURE.md and the other documents must describe the code that exists.

The layer table must match the layers tests/test_architecture.py enforces; every Python file and every test the
documents name must exist; every relative link in the documents must lead to a file.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

from test_architecture import LAYERS

REPOSITORY = Path(__file__).parent.parent
SOURCE_ROOT = REPOSITORY / "src" / "paperwatch"
DOCUMENTS = [
    REPOSITORY / "README.md",
    REPOSITORY / "CONTRIBUTING.md",
    REPOSITORY / "SECURITY.md",
    REPOSITORY / "CHANGELOG.md",
    *sorted((REPOSITORY / "docs").glob("*.md")),
]
LAYER_ROW = re.compile(r"^\|\s*(\d+)\s*\|\s*([^|]+)\|")
PACKAGE_NAME = re.compile(r"`([a-z_.]+)`")
PYTHON_FILE_NAME = re.compile(r"`(?:[\w./-]*/)?(\w+\.py)`")
TEST_NAME = re.compile(r"`(test_\w+)`")
MARKDOWN_LINK = re.compile(r"\]\(([^)\s]+)\)")


def _section(text: str, heading: str) -> str:
    start = text.index(f"\n{heading}\n")
    following = text.find("\n## ", start + len(heading) + 2)
    return text[start : following if following != -1 else len(text)]


def test_the_layer_table_lists_the_enforced_layers_from_the_top_down() -> None:
    table = _section((REPOSITORY / "docs" / "ARCHITECTURE.md").read_text(), "## Layers")
    rows: list[tuple[int, frozenset[str]]] = []
    for line in table.splitlines():
        if match := LAYER_ROW.match(line):
            rows.append((int(match.group(1)), frozenset(PACKAGE_NAME.findall(match.group(2)))))
    assert [packages for _, packages in rows] == list(LAYERS)
    assert [number for number, _ in rows] == list(range(len(LAYERS) - 1, -1, -1))


def test_every_python_file_the_documents_name_exists() -> None:
    existing = {path.name for path in REPOSITORY.rglob("*.py") if ".venv" not in path.parts}
    missing = {
        f"{document.name}: {name}"
        for document in DOCUMENTS
        for name in PYTHON_FILE_NAME.findall(document.read_text())
        if name not in existing
    }
    assert not missing, sorted(missing)


def test_every_test_the_documents_name_exists() -> None:
    defined = {
        node.name
        for path in (REPOSITORY / "tests").glob("test_*.py")
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    }
    missing = {
        f"{document.name}: {name}"
        for document in DOCUMENTS
        for name in TEST_NAME.findall(document.read_text())
        if name not in defined
    }
    assert not missing, sorted(missing)


def test_every_package_the_package_guide_names_is_a_package() -> None:
    guide = _section((REPOSITORY / "docs" / "ARCHITECTURE.md").read_text(), "## Package guide")
    for heading in re.findall(r"^### `([a-z_.]+)`$", guide, flags=re.MULTILINE):
        assert (SOURCE_ROOT / heading.replace(".", "/") / "__init__.py").is_file(), heading


def test_every_relative_link_in_the_documents_leads_to_a_file() -> None:
    broken = []
    for document in DOCUMENTS:
        for target in MARKDOWN_LINK.findall(document.read_text()):
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            path = (document.parent / target.split("#", 1)[0]).resolve()
            if not path.exists():
                broken.append(f"{document.name}: {target}")
    assert not broken, broken


def test_no_document_points_at_working_notes() -> None:
    assert not (REPOSITORY / "docs" / "notes").exists()
    for document in DOCUMENTS:
        assert "docs/notes" not in document.read_text(), document.name
