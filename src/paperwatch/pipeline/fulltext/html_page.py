"""An HTML page as a tree of elements: names, classes, text, and the few attributes the paper reader needs.

A page is untrusted input, and it is parsed in the collector's own process, unlike a PDF or an XML file (SECURITY.md,
rule 5). That is defensible because of what this reader is:
  * `html.parser` of the standard library is written in Python, so a hostile page cannot corrupt memory. It knows no
    entity declarations, so nothing can expand, and it runs no script.
  * No address in the page is kept, so nothing the page links to can be loaded.
  * Its work is bounded: the size of the page, the number of tags and the nesting have limits, and the page is fed in
    one piece and never "closed", because only html.parser's guesses at an unfinished tag take more than linear time.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from html.parser import HTMLParser

from paperwatch.core.errors import SourceInputError

MAXIMUM_PAGE_CHARACTERS = 20_000_000  # the page of a usual paper has less than 1,000,000
MAXIMUM_TAGS = 500_000  # the page of a long mathematical paper has about 30,000
MAXIMUM_NESTING = 100  # pages of real papers reach about 25
KEPT_ATTRIBUTES = frozenset({"alttext", "colspan", "rowspan"})
# Elements without an end tag.
VOID_TAGS = frozenset(
    ["area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"]
)
# What stands in these elements is no text of the page.
SKIPPED_TAGS = frozenset(
    ["button", "dialog", "form", "head", "iframe", "nav", "noscript", "object", "script", "style", "template"]
)
FORMULA_TAG = "math"  # read from its `alttext`; the MathML inside is skipped
PICTURE_TAG = "svg"  # of a drawing only the HTML set into it is kept, as children with the next tag
SET_INTO_PICTURE_TAG = "foreignobject"


class UnusableHtmlPage(SourceInputError):
    """The page is no usable version of the paper; the message says why ("it ...")."""


@dataclass(slots=True)
class HtmlElement:
    tag: str
    classes: frozenset[str] = frozenset()
    attributes: Mapping[str, str] = field(default_factory=dict)
    children: list[HtmlElement | str] = field(default_factory=list)
    is_closed: bool = False  # its own end tag was read; False when the page breaks off inside it

    def descendants(self) -> Iterator[HtmlElement]:
        """This element and every element in it, in the order of the page."""
        to_visit = [self]
        while to_visit:
            element = to_visit.pop()
            yield element
            to_visit.extend(child for child in reversed(element.children) if isinstance(child, HtmlElement))


def parse_html_page(page_text: str) -> HtmlElement:
    """The root of the page's tree. Raises UnusableHtmlPage when the page exceeds a limit."""
    if len(page_text) > MAXIMUM_PAGE_CHARACTERS:
        raise UnusableHtmlPage(f"it is longer than {MAXIMUM_PAGE_CHARACTERS} characters")
    tree_builder = _TreeBuilder()
    try:
        tree_builder.feed(page_text)
    except AssertionError as parser_problem:  # what html.parser of older Python versions makes of a bare "<!["
        raise UnusableHtmlPage("its markup cannot be parsed") from parser_problem
    return tree_builder.root


class _TreeBuilder(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = HtmlElement("")
        self._open_elements = [self.root]
        self._open_tags: Counter[str] = Counter()
        self._tags_read = 0
        self._skipped_tag: str | None = None  # while its content is skipped
        self._skipped_tag_depth = 0
        self._class_sets: dict[str, frozenset[str]] = {}  # the same few hundred class lists, thousands of times

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._count_tag()
        if self._skipped_tag is not None:
            self._skipped_tag_depth += tag == self._skipped_tag
            return
        if self._is_in_drawing() and tag not in (PICTURE_TAG, SET_INTO_PICTURE_TAG):
            return
        attributes = {name: value for name, value in attrs if name in KEPT_ATTRIBUTES and value is not None}
        class_list = next((value for name, value in attrs if name == "class" and value), "")
        classes = self._class_sets.setdefault(class_list, frozenset(class_list.split()))
        element = HtmlElement(tag, classes, attributes)
        self._open_elements[-1].children.append(element)
        if tag in VOID_TAGS:
            return
        if tag in SKIPPED_TAGS or tag == FORMULA_TAG:
            self._skipped_tag, self._skipped_tag_depth = tag, 1
            return
        if len(self._open_elements) > MAXIMUM_NESTING:
            raise UnusableHtmlPage(f"its elements are nested more than {MAXIMUM_NESTING} deep")
        self._open_elements.append(element)
        self._open_tags[tag] += 1

    def handle_endtag(self, tag: str) -> None:
        self._count_tag()
        if self._skipped_tag is not None:
            self._skipped_tag_depth -= tag == self._skipped_tag
            if self._skipped_tag_depth == 0:
                self._skipped_tag = None
            return
        if self._is_in_drawing() and tag != PICTURE_TAG:
            return
        while self._open_tags[tag] > 0:  # an end tag also closes what was left open inside its element
            element = self._open_elements.pop()
            self._open_tags[element.tag] -= 1
            if element.tag == tag:
                element.is_closed = True
                return

    def handle_data(self, data: str) -> None:
        if self._skipped_tag is None and not self._is_in_drawing():
            self._open_elements[-1].children.append(data)

    def _is_in_drawing(self) -> bool:
        """Whether the parser stands in a picture, outside the HTML set into it."""
        return self._open_elements[-1].tag == PICTURE_TAG

    def _count_tag(self) -> None:
        self._tags_read += 1
        if self._tags_read > MAXIMUM_TAGS:
            raise UnusableHtmlPage(f"it has more than {MAXIMUM_TAGS} tags")
