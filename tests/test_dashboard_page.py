"""The dashboard page's static files, checked without a JavaScript engine: every file is served from the fixed table,
every script parses as far as brackets, strings, comments and template literals go, every import names a file that
exists and a name that file exports, and no file uses a construct that would turn untrusted text into markup or code,
an inline handler, or an address outside this server."""

from __future__ import annotations

import re
from importlib import resources
from pathlib import Path

import pytest

from paperwatch.interfaces.dashboard.dashboard_server import STATIC_FILES

STATIC_DIR = Path(str(resources.files("paperwatch.interfaces.dashboard") / "static"))
SCRIPTS = sorted(STATIC_DIR.rglob("*.js"))
STYLE_SHEETS = sorted(STATIC_DIR.rglob("*.css"))
PAGES = sorted(STATIC_DIR.rglob("*.html"))
# Every DOM API that turns a string into markup or code. Paper titles, model output and error texts are untrusted.
MARKUP_OR_CODE_FROM_TEXT = re.compile(
    r"\.(innerHTML|outerHTML)\b|\binsertAdjacentHTML\b|\bdocument\.write(ln)?\b|\bcreateContextualFragment\b"
    r"|\bDOMParser\b|\bsrcdoc\b|\beval\s*\(|\bnew\s+Function\b|\bset(Timeout|Interval)\s*\(\s*[\"'`]"
    r"|\bsetAttribute\(\s*[\"'`]on|\bimport\s*\(|\bjavascript:"
)
# The only absolute addresses a script may hold: the SVG namespace, and the two link prefixes the page checks.
ALLOWED_ADDRESSES = ("http://www.w3.org/2000/svg", "https://arxiv.org/abs/", "https://doi.org/")
ADDRESS = re.compile(r"\b(?:https?:)?//[A-Za-z0-9.-]+\.[A-Za-z]{2,}[^\s\"'`]*")
CLOSING = {")": "(", "]": "[", "}": "{"}
# After one of these, a slash starts a regular expression, not a division.
REGEX_MAY_FOLLOW = set("(,=:[!&|?{};+-*%<>~^") | {""}
REGEX_KEYWORDS = {"return", "typeof", "case", "of", "in", "delete", "void", "throw", "new", "else", "do"}


def test_the_static_files_are_exactly_the_served_ones():
    on_disk = {path.relative_to(STATIC_DIR).as_posix() for path in STATIC_DIR.rglob("*") if path.is_file()}
    served = {file_name for file_name, _content_type in STATIC_FILES.values()}
    assert on_disk == served
    assert len(SCRIPTS) >= 15 and PAGES and STYLE_SHEETS


class ScriptScan:
    """The code of a script with strings, template text, comments and regular expressions blanked out, after
    checking that each of them is closed and that brackets balance (template ${...} parts are code)."""

    def __init__(self, source: str, name: str) -> None:
        self.source = source
        self.name = name
        self.code: list[str] = []
        self.strings: list[str] = []
        self.position = 0
        self.stack: list[tuple[str, int]] = []

    def fail(self, message: str) -> None:
        line = self.source.count("\n", 0, self.position) + 1
        pytest.fail(f"{self.name}:{line}: {message}")

    def previous_significant(self) -> str:
        text = "".join(self.code).rstrip()
        if not text:
            return ""
        word = re.search(r"([A-Za-z_$][\w$]*)$", text)
        if word:
            return word.group(1)
        return text[-1]

    def scan(self) -> ScriptScan:
        source = self.source
        while self.position < len(source):
            character = source[self.position]
            following = source[self.position + 1] if self.position + 1 < len(source) else ""
            if character == "/" and following == "/":
                end = source.find("\n", self.position)
                self.position = len(source) if end < 0 else end
            elif character == "/" and following == "*":
                end = source.find("*/", self.position + 2)
                if end < 0:
                    self.fail("unclosed comment")
                self.position = end + 2
                self.code.append(" ")
            elif character in "\"'":
                self.read_string(character)
            elif character == "`":
                self.position += 1
                self.read_template()
            elif character == "/" and self.slash_starts_regex():
                self.read_regex()
            else:
                self.read_code_character(character)
        if self.stack:
            opener, at = self.stack[-1]
            self.position = at
            self.fail(f"unclosed {opener!r}")
        return self

    def slash_starts_regex(self) -> bool:
        previous = self.previous_significant()
        return previous in REGEX_MAY_FOLLOW or previous in REGEX_KEYWORDS

    def read_code_character(self, character: str) -> None:
        if character in "([{":
            self.stack.append((character, self.position))
        elif character in ")]}":
            if not self.stack:
                self.fail(f"{character!r} closes nothing")
            opener, _ = self.stack.pop()
            if opener == "${":
                opener = "{"
                if character == "}":  # the end of a ${...} part: back into the template text
                    self.code.append("}")
                    self.position += 1
                    self.read_template()
                    return
            if CLOSING[character] != opener:
                self.fail(f"{character!r} closes {opener!r}")
        self.code.append(character)
        self.position += 1

    def read_string(self, quote: str) -> None:
        start = self.position
        self.position += 1
        while self.position < len(self.source):
            character = self.source[self.position]
            if character == "\\":
                self.position += 2
                continue
            if character == "\n":
                self.fail("a string runs past the end of its line")
            if character == quote:
                self.strings.append(self.source[start + 1 : self.position])
                self.position += 1
                self.code.append('""')
                return
            self.position += 1
        self.fail("unclosed string")

    def read_template(self) -> None:
        """From inside template text up to its closing backtick, or into a ${...} part."""
        start = self.position
        while self.position < len(self.source):
            character = self.source[self.position]
            if character == "\\":
                self.position += 2
                continue
            if character == "`":
                self.strings.append(self.source[start : self.position])
                self.position += 1
                self.code.append('""')
                return
            if character == "$" and self.source[self.position + 1 : self.position + 2] == "{":
                self.strings.append(self.source[start : self.position])
                self.stack.append(("${", self.position))
                self.position += 2
                self.code.append("(")
                return
            self.position += 1
        self.fail("unclosed template literal")

    def read_regex(self) -> None:
        self.position += 1
        in_class = False
        while self.position < len(self.source):
            character = self.source[self.position]
            if character == "\\":
                self.position += 2
                continue
            if character == "\n":
                self.fail("a regular expression runs past the end of its line")
            if character == "[":
                in_class = True
            elif character == "]":
                in_class = False
            elif character == "/" and not in_class:
                self.position += 1
                while self.position < len(self.source) and self.source[self.position].isalpha():
                    self.position += 1
                self.code.append("/x/")
                return
            self.position += 1
        self.fail("unclosed regular expression")


def scan(path: Path) -> ScriptScan:
    return ScriptScan(path.read_text(encoding="utf-8"), path.relative_to(STATIC_DIR).as_posix()).scan()


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.relative_to(STATIC_DIR).as_posix())
def test_every_script_has_balanced_brackets_strings_comments_and_templates(script):
    scanned = scan(script)
    assert "".join(scanned.code).strip()


def test_the_scanner_catches_the_mistakes_that_would_blank_the_page():
    for broken in (
        "function f() { return [1, 2; }",
        'const a = "unclosed;\n',
        "const t = `a ${b + `c ${d}` e;",
        "if (x) { y(); ",
        "const r = /abc;\n",
        "/* never closed",
        "call(a));",
    ):
        with pytest.raises(pytest.fail.Exception):
            ScriptScan(broken, "example.js").scan()
    ScriptScan("const r = /[}{]/g; const t = `a ${f({ b: `c${1}` })} d`; x = y / 2 / z;", "ok.js").scan()


IMPORT = re.compile(r"\bimport\s*\{([^}]*)\}\s*from\s*\"([^\"]+)\"\s*;")
EXPORT_DEFINITION = re.compile(r"\bexport\s+(?:async\s+)?(?:function\*?|const|let|class)\s+([A-Za-z_$][\w$]*)")
EXPORT_LIST = re.compile(r"\bexport\s*\{([^}]*)\}")


def exported_names(path: Path) -> set[str]:
    code = path.read_text(encoding="utf-8")
    names = set(EXPORT_DEFINITION.findall(code))
    for listed in EXPORT_LIST.findall(code):
        names |= {item.split(" as ")[-1].strip() for item in listed.split(",") if item.strip()}
    return names


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.relative_to(STATIC_DIR).as_posix())
def test_every_import_names_a_served_file_and_names_it_exports(script):
    code = script.read_text(encoding="utf-8")
    imports = IMPORT.findall(code)
    assert len(imports) == len(re.findall(r"^import\b", code, flags=re.MULTILINE)), (
        'every import is "import { a } from"'
    )

    imported_here: set[str] = set()
    for names_text, target in imports:
        assert target.startswith(("./", "../")) and target.endswith(".js"), target
        target_path = (script.parent / target).resolve()
        assert target_path.is_file(), f"{script.name} imports {target}, which does not exist"
        assert target_path.relative_to(STATIC_DIR.resolve()).as_posix() in {name for name, _ in STATIC_FILES.values()}
        names = {name.strip() for name in names_text.split(",") if name.strip()}
        missing = names - exported_names(target_path)
        assert not missing, f"{script.name} imports {sorted(missing)} from {target}, which does not export them"
        assert not names & imported_here, f"{script.name} imports {sorted(names & imported_here)} twice"
        imported_here |= names
    body = IMPORT.sub("", code)
    unused = {name for name in imported_here if not re.search(rf"(?<![\w$.]){re.escape(name)}(?![\w$])", body)}
    assert not unused, f"{script.name} imports {sorted(unused)} without using them"


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.relative_to(STATIC_DIR).as_posix())
def test_no_script_turns_text_into_markup_or_code_or_names_another_address(script):
    code = script.read_text(encoding="utf-8")
    assert MARKUP_OR_CODE_FROM_TEXT.findall(code) == []
    for address in ADDRESS.findall(code):
        assert address.startswith(ALLOWED_ADDRESSES) or address.startswith("//"), f"{script.name}: {address}"
    assert "fetch(" not in code or script.name == "api.js"  # every request goes through api.js, to relative paths
    for fetched in re.findall(r"fetch\(\s*([^,)]+)", code):
        assert fetched.strip().startswith(("API +", "`/api/")), fetched


def test_the_api_module_only_fetches_relative_addresses_of_this_server():
    code = (STATIC_DIR / "js" / "api.js").read_text(encoding="utf-8")
    assert 'const API = "/api/v1/";' in code
    assert "localStorage" not in code
    # sessionStorage holds the session's secret and nothing else, under one key
    assert re.findall(r"sessionStorage\.(\w+)\(([^,)]*)", code) == [
        ("getItem", "SECRET_KEY"),
        ("setItem", "SECRET_KEY"),
        ("removeItem", "SECRET_KEY"),
    ]
    assert 'const SECRET_KEY = "paperwatch-session-secret";' in code


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.relative_to(STATIC_DIR).as_posix())
def test_page_rules_the_markup_scanner_does_not_cover(script):
    """Cheap checks of the page's rules: only api.js touches sessionStorage; the helpers that turn `backticks` into
    code elements get only the page's own sentences, never a template filled from the API or the URL; no address,
    style or property bag is set from data."""
    code = script.read_text(encoding="utf-8")
    name = script.relative_to(STATIC_DIR).as_posix()
    assert "sessionStorage" not in code or name == "js/api.js"
    filled = re.findall(r"\b(?:emptyState|withCode|prose)\((?:[^()]*?,\s*)?`[^`]*\$\{", code)
    assert filled == [], f"{name}: {filled}"
    for forbidden in ("window.open", "location.href =", "location =", "cssText", "setProperty(", "Object.assign("):
        assert forbidden not in code, f"{name}: {forbidden}"
    assert re.findall(r"setAttribute\(\s*\"(?:href|src|style|on\w+|xlink:href)\"", code) == [], name
    for assigned in re.findall(r"\.(?:href|src|action|formAction)\s*=\s*([^;]+);", code):
        allowed = (
            name == "js/dom.js"
            or assigned.startswith("`#/")
            and "${" not in assigned.replace("${encodeURIComponent(", "")
        )
        assert allowed, f"{name}: {assigned}"


def test_the_token_field_is_never_stored():
    code = (STATIC_DIR / "js" / "signin.js").read_text(encoding="utf-8")
    assert 'field.type = "password"' in code and 'field.value = ""' in code
    assert "localStorage" not in code and "storeValue" not in code


@pytest.mark.parametrize("page", PAGES, ids=lambda path: path.name)
def test_the_page_has_no_inline_code_and_loads_only_its_own_files(page):
    html = page.read_text(encoding="utf-8")
    assert re.findall(r"<script\b(?![^>]*\bsrc=)[^>]*>", html) == []  # every script is a file from this server
    assert "<style" not in html and " style=" not in html
    assert re.findall(r"\son[a-z]+\s*=", html) == []  # no inline event handlers
    for reference in re.findall(r"\b(?:src|href)=\"([^\"]+)\"", html):
        assert reference.startswith(("/", "#")) and not reference.startswith("//"), reference
        if reference.startswith("/"):
            assert reference in STATIC_FILES, reference


@pytest.mark.parametrize("sheet", STYLE_SHEETS, ids=lambda path: path.name)
def test_the_style_sheet_loads_nothing_from_elsewhere(sheet):
    css = sheet.read_text(encoding="utf-8")
    assert "@import" not in css and "url(" not in css and "expression(" not in css
    assert css.count("{") == css.count("}")


JAVASCRIPT_WORDS = {
    "if",
    "else",
    "for",
    "while",
    "do",
    "switch",
    "case",
    "default",
    "break",
    "continue",
    "return",
    "function",
    "async",
    "await",
    "new",
    "typeof",
    "instanceof",
    "in",
    "of",
    "try",
    "catch",
    "finally",
    "throw",
    "delete",
    "void",
    "yield",
    "class",
    "extends",
    "super",
    "this",
    "import",
    "export",
    "from",
    "const",
    "let",
    "var",
    "true",
    "false",
    "null",
    "undefined",
    "constructor",
    "static",
    "get",
    "set",
}
BROWSER_GLOBALS = {
    "String",
    "Number",
    "Boolean",
    "Array",
    "Object",
    "Math",
    "Date",
    "JSON",
    "Promise",
    "Set",
    "Map",
    "Error",
    "TypeError",
    "RegExp",
    "URLSearchParams",
    "Intl",
    "Node",
    "isNaN",
    "parseInt",
    "parseFloat",
    "setTimeout",
    "clearTimeout",
    "setInterval",
    "clearInterval",
    "fetch",
    "encodeURIComponent",
    "decodeURIComponent",
    "document",
    "window",
    "localStorage",
    "sessionStorage",
    "console",
}
NAME = r"[A-Za-z_$][\w$]*"


def names_defined_in(code: str, source: str) -> set[str]:
    """Names a script defines: declarations, parameters, destructured names, loop variables, and its imports."""
    defined = set(re.findall(rf"\b(?:function\*?|const|let|var|class)\s+({NAME})", code))
    for names_text, _target in IMPORT.findall(source):
        defined |= {name.strip() for name in names_text.split(",") if name.strip()}
    for pattern in (
        r"(?:const|let|var)\s*[\[{]([^\]}=]*)[\]}]",  # destructuring
        r"\(([^()]*)\)\s*=>",  # arrow function parameters
        r"function\s*[\w$]*\s*\(([^)]*)\)",  # function parameters
        rf"^\s*(?:async\s+)?{NAME}\s*\(([^)]*)\)\s*\{{",  # method parameters
        r"for\s*\(\s*(?:const|let)\s*(\[[^\]]*\]|[\w$]+)",  # loop variables
    ):
        for group in re.findall(pattern, code, flags=re.MULTILINE):
            defined |= set(re.findall(NAME, group))
    defined |= set(re.findall(rf"\b({NAME})\s*=>", code))
    defined |= set(re.findall(rf"catch\s*\(\s*({NAME})", code))
    return defined


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.relative_to(STATIC_DIR).as_posix())
def test_every_name_a_script_uses_is_defined_imported_or_a_browser_global(script):
    source = script.read_text(encoding="utf-8")
    code = "".join(scan(script).code).replace("/x/", " ")
    used = set(re.findall(rf"(?<![\w$.])({NAME})", code))
    object_keys = set(re.findall(rf"(?<![\w$.?])({NAME})\s*:(?!:)", code))
    unknown = used - names_defined_in(code, source) - JAVASCRIPT_WORDS - BROWSER_GLOBALS - object_keys
    assert not unknown, f"{script.name} uses {sorted(unknown)}, which it neither defines nor imports"


def test_every_discovery_route_kind_and_route_family_has_a_label_on_the_page():
    """The Papers filter "Found by", the papers table, a paper's routes and a topic's coverage table show routes in
    words; a route kind or family the page has no label for would show as a bare internal name."""
    from paperwatch.core import discovery_routes
    from paperwatch.pipeline.discovery import (
        citing_works_stage,
        core_references_stage,
        current_releases,
        semantic_search_stage,
        similar_to_seeds_stage,
    )
    from paperwatch.storage.discovery_coverage import HISTORY_ROUTE_FAMILY

    code = (STATIC_DIR / "js" / "format.js").read_text(encoding="utf-8")
    table_text = re.search(r"const ROUTE_LABELS = \{(.*?)\n\};", code, re.DOTALL)
    assert table_text, "format.js has no ROUTE_LABELS table"
    labelled = set(re.findall(r'^\s*"?([a-z0-9-]+)"?:\s*"[^"]+",$', table_text.group(1), re.MULTILINE))
    route_kinds = {
        value.removesuffix(":")
        for name, value in vars(discovery_routes).items()
        if name.endswith("_ROUTE_PREFIX") and isinstance(value, str)
    }
    route_families = {
        core_references_stage.ROUTE_FAMILY,
        semantic_search_stage.ROUTE_FAMILY,
        citing_works_stage.ROUTE_FAMILY,
        current_releases.ARXIV_FEED_ROUTE_FAMILY,
        similar_to_seeds_stage.RECOMMENDATIONS_ROUTE_FAMILY,
        similar_to_seeds_stage.RELATED_WORKS_ROUTE_FAMILY,
        HISTORY_ROUTE_FAMILY,
    }
    assert "core-reference" in route_kinds and "core-references" in route_families
    assert route_kinds | route_families <= labelled, sorted((route_kinds | route_families) - labelled)
    for view in ("papers.js", "paper.js", "topic.js"):
        assert re.search(r"\broute(?:Family)?Label\(", (STATIC_DIR / "js" / "views" / view).read_text()), view


def test_no_view_takes_the_class_name_of_a_shared_piece_of_the_style_sheet():
    """A view's own class names it ("view papers"); one that is also the class of a shared piece (".status" is the
    status badge: inline and unbreakable) would lay the whole view out as that piece."""
    css = "\n".join(sheet.read_text(encoding="utf-8") for sheet in STYLE_SHEETS)
    view_classes = set()
    for script in SCRIPTS:
        for classes in re.findall(r'el\("div", "view ([a-z -]+)"\)', script.read_text(encoding="utf-8")):
            view_classes.update(classes.split())
    assert {"status-view", "papers", "overview"} <= view_classes
    for view_class in sorted(view_classes):
        assert not re.search(rf"(^|[\s,}}])\.{re.escape(view_class)}\s*[{{,:]", css, re.MULTILINE), view_class
