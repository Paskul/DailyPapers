"""Where a paper's text comes from: arXiv's HTML version first, its PDF when there is none, and what a setup without
the PDF extractor still gets."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import pytest
from fake_arxiv_html import arxiv_html_page, arxiv_html_paper, long_paragraph
from fake_paper_providers import FakePaperProviders, FeedItem
from test_abstract_triage import work_until_idle
from test_collection import (
    ControlledClock,
    app,  # noqa: F401  (pytest fixture)
    app_with_extractor,  # noqa: F401  (pytest fixture)
    collect,
    paper_by_arxiv_id,
    providers,  # noqa: F401  (pytest fixture)
    synthetic_paper,
    test_clock,  # noqa: F401  (pytest fixture)
)

from paperwatch.app.context import AppContext
from paperwatch.core import clock
from paperwatch.interfaces.cli.commands.reread_command import run_reread_command
from paperwatch.pipeline.fulltext import source_text
from paperwatch.pipeline.fulltext.arxiv_html import read_arxiv_html

pytestmark = pytest.mark.usefixtures("every_topic_in_fallback")  # one collect promotes at once

ARXIV_HOST = "export.arxiv.org"
PAGE_WITHOUT_SECTIONS = arxiv_html_page(long_paragraph(60))


@dataclass
class Collector:
    """An installation, the arXiv it collects from, and its clock."""

    app: AppContext
    arxiv: FakePaperProviders
    clock: ControlledClock

    def announce(self, *arxiv_ids: str) -> None:
        """arXiv's feed names these papers; each is promoted for a reading by the next `collect`."""
        items = [FeedItem(synthetic_paper(arxiv_id, date(2026, 11, 13)), "new") for arxiv_id in arxiv_ids]
        self.arxiv.feeds["cs.RO"] = (date(2026, 11, 16), items)

    def collect(self, *, skip_searches: bool = False) -> None:
        collect(self.app, self.arxiv, skip_searches=skip_searches)

    def requested_paths(self, path_prefix: str) -> list[str]:
        return [request.url.path for request in self.arxiv.requests_to(ARXIV_HOST, path_prefix)]

    def text_row_of(self, arxiv_id: str):
        return self.app.connection.execute(
            "SELECT * FROM edition_source_texts WHERE paper_id = ?", (self._paper_id(arxiv_id),)
        ).fetchone()

    def may_be_read_now(self, arxiv_id: str) -> bool:
        [job] = self.app.connection.execute(
            "SELECT due_at FROM jobs WHERE paper_id = ? AND kind = 'review_paper' AND status = 'queued'",
            (self._paper_id(arxiv_id),),
        ).fetchall()
        return job["due_at"] <= clock.utc_now_timestamp()

    def _paper_id(self, arxiv_id: str) -> str:
        return paper_by_arxiv_id(self.app, arxiv_id).paper_id


@pytest.fixture
def with_extractor(app_with_extractor, providers, test_clock) -> Collector:  # noqa: F811
    return Collector(app_with_extractor, providers, test_clock)


@pytest.fixture
def without_extractor(app, providers, test_clock) -> Collector:  # noqa: F811
    return Collector(app, providers, test_clock)


# --------------------------------------------------------------------------------------------------------------------
# With the PDF extractor
# --------------------------------------------------------------------------------------------------------------------


def test_the_html_version_is_read_and_no_pdf_is_fetched(with_extractor, capsys):
    page = arxiv_html_paper()
    with_extractor.arxiv.arxiv_html_pages["2611.10000v1"] = page
    with_extractor.announce("2611.10000")
    with_extractor.collect()

    text_row = with_extractor.text_row_of("2611.10000")
    assert (text_row["text_route"], text_row["acquisition_status"], text_row["extraction_status"]) == (
        "arxiv_html",
        "acquired",
        "extracted",
    )
    assert text_row["source_sha256"] == hashlib.sha256(page).hexdigest() and text_row["content_type"] == "text/html"
    cached_files = list((with_extractor.app.config.source_cache_dir / "sources" / text_row["edition_id"]).iterdir())
    assert [file.name for file in cached_files] == [text_row["extracted_text_file_name"]]  # the page is not kept
    assert cached_files[0].read_text() == read_arxiv_html(page)
    assert with_extractor.requested_paths("/pdf/") == []
    assert with_extractor.may_be_read_now("2611.10000")
    assert "1 downloaded (1 as arXiv's HTML version; 29 downloads left today)" in capsys.readouterr().out


@pytest.mark.parametrize("page", [None, PAGE_WITHOUT_SECTIONS], ids=["no HTML version", "broken HTML version"])
def test_without_a_usable_html_version_the_pdf_comes_in_the_same_run_and_counts_once(with_extractor, capsys, page):
    if page is not None:
        with_extractor.arxiv.arxiv_html_pages["2611.10100v1"] = page
    with_extractor.announce("2611.10100")
    with_extractor.collect()
    text_row = with_extractor.text_row_of("2611.10100")
    assert text_row["text_route"] == "arxiv_pdf" and text_row["extraction_status"] == "extracted"
    assert with_extractor.may_be_read_now("2611.10100")
    assert "1 downloaded (0 as arXiv's HTML version; 29 downloads left today)" in capsys.readouterr().out

    with_extractor.arxiv.arxiv_html_pages["2611.10100v1"] = arxiv_html_paper()
    with_extractor.collect()  # a paper that has a text keeps it
    assert with_extractor.requested_paths("/html/") == ["/html/2611.10100v1"]
    assert with_extractor.text_row_of("2611.10100")["text_route"] == "arxiv_pdf"


def test_a_failing_html_request_does_not_cost_the_paper_its_pdf(with_extractor):
    """HTTP 500 pauses arXiv as a whole, so the PDF has to wait. The next run asks for the PDF only: asking for the
    HTML version first again would fail and pause arXiv again."""
    with_extractor.arxiv.statuses_before_success[(ARXIV_HOST, "/html/")] = [500] * 20
    with_extractor.announce("2611.10200")
    with_extractor.collect()
    assert with_extractor.requested_paths("/pdf/") == [] and not with_extractor.may_be_read_now("2611.10200")
    text_row = with_extractor.text_row_of("2611.10200")
    assert text_row["acquisition_status"] == "unavailable" and "HTTP 500" in text_row["last_error"]

    with_extractor.clock.advance(hours=6)
    with_extractor.collect()
    assert with_extractor.requested_paths("/html/") == ["/html/2611.10200v1"]
    assert with_extractor.requested_paths("/pdf/") == ["/pdf/2611.10200v1"]
    assert with_extractor.text_row_of("2611.10200")["text_route"] == "arxiv_pdf"
    assert with_extractor.may_be_read_now("2611.10200")


def test_a_paper_whose_requests_all_fail_is_given_up_after_its_attempts(with_extractor):
    """Each HTTP 500 pauses arXiv for all papers, so neither of the two requests may be repeated without end."""
    for path_prefix in ("/html/", "/pdf/"):
        with_extractor.arxiv.statuses_before_success[(ARXIV_HOST, path_prefix)] = [500] * 40
    with_extractor.announce("2611.10250")
    for _run in range(20):  # five days
        with_extractor.collect()
        with_extractor.clock.advance(hours=6)
    assert len(with_extractor.requested_paths("/html/")) == source_text.MAXIMUM_ACQUISITION_ATTEMPTS
    assert len(with_extractor.requested_paths("/pdf/")) == source_text.MAXIMUM_ACQUISITION_ATTEMPTS


def test_while_html_versions_are_rate_limited_the_pdfs_are_fetched_without_waiting(with_extractor, monkeypatch):
    monkeypatch.setattr(source_text, "wait_for_provider_pause", lambda seconds: pytest.fail("nothing to wait for"))
    with_extractor.arxiv.statuses_before_success[(ARXIV_HOST, "/html/")] = [429, 429]  # refused, also on the retry
    with_extractor.announce("2611.10300", "2611.10301")
    with_extractor.collect()
    assert len(with_extractor.requested_paths("/html/")) == 2  # the pause is respected: not asked for the other paper
    assert sorted(with_extractor.requested_paths("/pdf/")) == ["/pdf/2611.10300v1", "/pdf/2611.10301v1"]


def test_html_versions_are_read_while_the_extractor_is_broken(with_extractor):
    broken_runtime = "#!/bin/sh\necho 'Error: image not known' >&2\nexit 125\n"
    Path(with_extractor.app.config.extractor.container_runtime).write_text(broken_runtime)
    with_extractor.announce("2611.10400")
    with_extractor.collect()  # its PDF is downloaded and cannot be extracted: later runs know that from the start
    with_extractor.arxiv.arxiv_html_pages["2611.10401v1"] = arxiv_html_paper()
    with_extractor.announce("2611.10401", "2611.10402")
    for _run in range(2):
        with_extractor.clock.advance(hours=1)
        with_extractor.collect()
        assert with_extractor.text_row_of("2611.10401")["extraction_status"] == "extracted"
        assert not with_extractor.may_be_read_now("2611.10402")  # held: its PDF comes once the extractor runs
    assert with_extractor.requested_paths("/pdf/") == ["/pdf/2611.10400v1"]
    assert with_extractor.requested_paths("/html/").count("/html/2611.10402v1") == 1  # the failure is remembered


# --------------------------------------------------------------------------------------------------------------------
# Without the PDF extractor
# --------------------------------------------------------------------------------------------------------------------


def test_without_the_extractor_a_paper_gets_its_html_version_or_is_read_from_its_abstract(without_extractor, capsys):
    without_extractor.arxiv.arxiv_html_pages["2611.10500v1"] = arxiv_html_paper()
    without_extractor.announce("2611.10500", "2611.10501")
    without_extractor.collect()
    assert without_extractor.text_row_of("2611.10500")["extraction_status"] == "extracted"
    assert without_extractor.text_row_of("2611.10501")["acquisition_status"] == "unavailable"
    assert without_extractor.may_be_read_now("2611.10500") and without_extractor.may_be_read_now("2611.10501")
    assert without_extractor.requested_paths("/pdf/") == []
    assert (
        "1 reading released to be read from the abstract: arXiv has no usable HTML version of the paper, and the PDF "
        "extractor cannot run: "
    ) in capsys.readouterr().out


def test_without_the_extractor_a_paper_waits_while_arxiv_is_rate_limiting(without_extractor):
    without_extractor.arxiv.arxiv_html_pages["2611.10600v1"] = arxiv_html_paper()
    without_extractor.arxiv.statuses_before_success[(ARXIV_HOST, "/html/")] = [429, 429]
    without_extractor.announce("2611.10600")
    without_extractor.collect()
    assert without_extractor.text_row_of("2611.10600") is None
    assert not without_extractor.may_be_read_now("2611.10600")

    without_extractor.clock.advance(hours=6)
    without_extractor.collect()
    assert without_extractor.text_row_of("2611.10600")["text_route"] == "arxiv_html"
    assert without_extractor.may_be_read_now("2611.10600")


def test_a_collect_without_searches_fetches_the_texts_of_the_papers_it_finds_queued(without_extractor):
    """`paperwatch run` promotes the day's papers in a `collect --skip-searches`, once their abstracts are rated."""
    without_extractor.arxiv.arxiv_html_pages["2611.10650v1"] = arxiv_html_paper()
    without_extractor.arxiv.statuses_before_success[(ARXIV_HOST, "/html/")] = [429, 429]
    without_extractor.announce("2611.10650")
    without_extractor.collect()
    without_extractor.clock.advance(hours=1)
    requests_before = len(without_extractor.arxiv.sent_requests)
    without_extractor.collect(skip_searches=True)
    assert without_extractor.text_row_of("2611.10650")["extraction_status"] == "extracted"
    new_requests = without_extractor.arxiv.sent_requests[requests_before:]
    assert [request.url.path for request in new_requests] == ["/html/2611.10650v1"]


def test_a_paper_read_from_its_abstract_is_read_in_full_once_when_the_operator_asks_for_it(without_extractor):
    """The way docs/UPGRADING.md names for the papers of an older installation, whose readings had no full text."""
    app = without_extractor.app  # noqa: F811
    config = app.config
    app.config = replace(config, collection=replace(config.collection, daily_source_text_budget=0))
    without_extractor.announce("2611.10680")
    without_extractor.collect()
    work_until_idle(app)
    app.config = config
    without_extractor.arxiv.arxiv_html_pages["2611.10680v1"] = arxiv_html_paper()
    without_extractor.collect(skip_searches=True)
    assert without_extractor.requested_paths("/html/") == []  # a paper that was read is not fetched by itself

    [(paper_id,)] = app.connection.execute("SELECT paper_id FROM reviews").fetchall()
    assert run_reread_command(app, argparse.Namespace(paper_id=paper_id, reason=None)) == 0
    without_extractor.collect(skip_searches=True)
    work_until_idle(app)
    assert without_extractor.requested_paths("/html/") == ["/html/2611.10680v1"]
    coverages = app.connection.execute("SELECT coverage FROM reviews ORDER BY rowid").fetchall()
    assert [row["coverage"] for row in coverages] == ["abstract_only", "full_text"]


def test_a_paper_without_an_html_version_gets_its_pdf_once_the_extractor_is_set_up(without_extractor, tmp_path):
    without_extractor.announce("2611.10700")
    for _day in range(4):  # the HTML version may appear later, so it is asked for again, three times in all
        without_extractor.collect()
        without_extractor.clock.advance(days=1)
    assert len(without_extractor.requested_paths("/html/")) == source_text.MAXIMUM_ACQUISITION_ATTEMPTS

    runtime = tmp_path / "fake-podman"
    runtime.write_text("#!/bin/sh\nprintf 'extracted page one\\fpage two'\n")
    runtime.chmod(0o755)
    config = without_extractor.app.config
    without_extractor.app.config = replace(
        config, extractor=replace(config.extractor, container_runtime=str(runtime), image="ab" * 32)
    )
    without_extractor.collect()
    assert len(without_extractor.requested_paths("/html/")) == source_text.MAXIMUM_ACQUISITION_ATTEMPTS
    assert without_extractor.text_row_of("2611.10700")["text_route"] == "arxiv_pdf"
