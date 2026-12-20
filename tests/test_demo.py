"""`paperwatch demo`: the whole pipeline on the bundled corpus, offline, in a home that is marked as a demo's."""

from __future__ import annotations

import hashlib
import json
import queue
import re
import signal
import socket
import subprocess
import sys
import threading
import urllib.request
from datetime import UTC, datetime

import pytest
from conftest import find_unused_local_port
from test_collection import test_clock  # noqa: F401  (pytest fixture)

from paperwatch.app.corpus_loading import write_local_source_files
from paperwatch.app.demo_home import (
    DEMO_BANNER,
    DEMO_HOME_MARKER_FILE_NAME,
    create_demo_home,
    refuse_unless_demo_or_empty,
    remove_demo_home_contents,
)
from paperwatch.app.demo_run import SUMMARY_CUTOFF, _timing_of_a_report_with_todays_reviews, run_demo_pipeline
from paperwatch.config import load_app_config
from paperwatch.config.dashboard_defaults import DEFAULT_PORT
from paperwatch.core.errors import ConfigurationError, DemoHomeRefused
from paperwatch.core.graded_corpus import load_graded_corpus
from paperwatch.interfaces.cli.commands import demo_command
from paperwatch.interfaces.dashboard.dashboard_server import DashboardPortUnavailable
from paperwatch.security.egress_guard import EgressBlocked, build_demo_policy, temporarily_armed_egress_policy

PAGE_LINE_PATTERN = re.compile(r"The page: (http://127\.0\.0\.1:\d+/)")
SUMMARY_LINE_PATTERN = re.compile(r"^  ([a-z-]+): (\d+) of (\d+) in the top ten$", re.MULTILINE)


def demo_cli_command(*arguments: str) -> list[str]:
    return [sys.executable, "-m", "paperwatch", "demo", *arguments]


def read_lines_in_background(process: subprocess.Popen[str]) -> queue.Queue[str | None]:
    lines: queue.Queue[str | None] = queue.Queue()

    def pump() -> None:
        assert process.stdout is not None
        for line in process.stdout:
            lines.put(line)
        lines.put(None)

    threading.Thread(target=pump, daemon=True).start()
    return lines


def test_demo_runs_the_whole_pipeline_offline_and_serves_a_page_that_says_it_is_demo_data(tmp_path):
    home_dir = tmp_path / "demo-home"
    port = find_unused_local_port()
    process = subprocess.Popen(
        demo_cli_command("--home", str(home_dir), "--port", str(port), "--keep"),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        lines = read_lines_in_background(process)
        printed: list[str] = []
        page_url = None
        while page_url is None:
            line = lines.get(timeout=120)
            assert line is not None, "the demo ended before it served the page:\n" + "".join(printed)
            printed.append(line)
            match = PAGE_LINE_PATTERN.search(line)
            page_url = match.group(1) if match else None
        output = "".join(printed)
        assert page_url == f"http://127.0.0.1:{port}/"

        # What it wrote, and that every file says it is demo data.
        [report_path] = sorted((home_dir / "output" / "daily").glob("*.md"))
        report_text = report_path.read_text(encoding="utf-8")
        assert DEMO_BANNER in report_text and "## Ranked papers" in report_text
        assert report_text.count("\n### ") >= 5  # papers of the three topics, not an empty report
        note_paths = sorted((home_dir / "output" / "papers").glob("*/*.md"))
        assert len(note_paths) >= 10
        assert all(DEMO_BANNER in note_path.read_text(encoding="utf-8") for note_path in note_paths)
        assert all(
            DEMO_BANNER in path.read_text(encoding="utf-8") for path in (home_dir / "output").glob("comparisons/*.md")
        )
        assert str(report_path) in output and str(home_dir / "output" / "papers") in output

        # The three-line summary: one line per topic of the corpus, never more found than exist.
        summary = SUMMARY_LINE_PATTERN.findall(output)
        assert [topic_key for topic_key, _, _ in summary] == [topic.topic_key for topic in load_graded_corpus().topics]
        assert all(0 < int(found) <= min(int(relevant), SUMMARY_CUTOFF) for _, found, relevant in summary)

        # The page and its data carry the banner.
        with urllib.request.urlopen(page_url, timeout=30) as page:  # noqa: S310  # a loopback http URL
            page_html = page.read().decode("utf-8")
        assert 'id="banner"' in page_html  # filled from the session answer on every view
        with urllib.request.urlopen(page_url + "api/v1/session", timeout=30) as response:  # noqa: S310  # a loopback http URL
            assert json.loads(response.read())["banner"] == DEMO_BANNER
        with urllib.request.urlopen(page_url + "api/snapshot", timeout=30) as response:  # noqa: S310  # a loopback http URL
            snapshot = json.loads(response.read())
        assert snapshot["meta"]["banner"] == DEMO_BANNER
        assert sorted(snapshot["meta"]["topics"]) == sorted(topic.topic_key for topic in load_graded_corpus().topics)
    finally:
        process.send_signal(signal.SIGTERM)  # SIGINT may be inherited as ignored from a background shell job
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    assert process.returncode == 0
    assert (home_dir / DEMO_HOME_MARKER_FILE_NAME).is_file()  # --keep


def test_demo_removes_its_home_at_the_end_unless_asked_to_keep_it(tmp_path):
    home_dir = tmp_path / "demo-home"
    completed = subprocess.run(
        demo_cli_command("--home", str(home_dir), "--no-dashboard"),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "The page:" not in completed.stdout
    assert not home_dir.exists()


def test_demo_refuses_a_directory_that_holds_a_real_home_and_changes_nothing(initialized_home):
    database_path = initialized_home.home_dir / "state" / "paperwatch.sqlite3"
    files_before = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in initialized_home.home_dir.rglob("*")
        if path.is_file()
    }
    completed = subprocess.run(
        demo_cli_command("--home", str(initialized_home.home_dir), "--no-dashboard"),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == DemoHomeRefused.process_exit_code
    assert "is not empty" in completed.stderr and "FAILED [demo]" in completed.stderr
    assert database_path.exists()
    files_after = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in initialized_home.home_dir.rglob("*")
        if path.is_file()
    }
    assert files_after == files_before


def test_a_directory_with_a_users_files_is_refused_and_left_byte_for_byte_as_it_was(tmp_path):
    project_dir = tmp_path / "project"
    (project_dir / "output" / "results").mkdir(parents=True)
    (project_dir / "local_sources").mkdir()
    (project_dir / "output" / "results" / "table1.csv").write_text("my results")
    (project_dir / "local_sources" / "paper.pdf").write_bytes(b"%PDF-1.7 mine")
    (project_dir / "README.txt").write_text("readme")
    files_before = {path: path.read_bytes() for path in project_dir.rglob("*") if path.is_file()}
    completed = subprocess.run(
        demo_cli_command("--home", str(project_dir), "--no-dashboard"),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == DemoHomeRefused.process_exit_code
    assert "is not empty" in completed.stderr and "output" in completed.stderr
    assert {path: path.read_bytes() for path in project_dir.rglob("*") if path.is_file()} == files_before
    assert sorted(path.name for path in project_dir.iterdir()) == ["README.txt", "local_sources", "output"]


def test_a_demo_in_an_existing_empty_directory_leaves_the_directory_and_removes_what_it_wrote(tmp_path):
    create_demo_home(tmp_path / "empty")
    remove_demo_home_contents(tmp_path / "empty", remove_directory=False)
    assert list((tmp_path / "empty").iterdir()) == []


@pytest.mark.parametrize("existing_entry", ["config.toml", "state/paperwatch.sqlite3"])
def test_a_directory_with_settings_or_a_database_but_no_marker_is_refused(tmp_path, existing_entry):
    (tmp_path / existing_entry).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / existing_entry).write_text("mine")
    with pytest.raises(DemoHomeRefused):
        create_demo_home(tmp_path)
    assert (tmp_path / existing_entry).read_text() == "mine"
    assert not (tmp_path / DEMO_HOME_MARKER_FILE_NAME).exists()


def test_a_marked_demo_home_is_rebuilt_and_a_removal_leaves_files_that_are_not_the_demos(tmp_path):
    first_config = create_demo_home(tmp_path)
    assert first_config.display.banner == DEMO_BANNER
    (first_config.paper_notes_dir / "stale.md").write_text("old")
    (tmp_path / "my-notes.txt").write_text("keep me")
    create_demo_home(tmp_path)  # the same directory again: replaced, not refused
    assert not (tmp_path / "output" / "papers" / "stale.md").exists()
    remove_demo_home_contents(tmp_path)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["my-notes.txt"]


def test_removing_a_directory_without_the_marker_deletes_nothing(tmp_path):
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "paperwatch.sqlite3").write_text("real")
    remove_demo_home_contents(tmp_path)
    assert (tmp_path / "state" / "paperwatch.sqlite3").read_text() == "real"
    refuse_unless_demo_or_empty(tmp_path / "does-not-exist-yet")  # an absent directory is fine


def test_the_demo_pipeline_runs_to_a_report_under_a_policy_that_allows_no_connection_at_all(tmp_path):
    """The audit hook refuses a connection before it is made, so a pipeline that finishes made none."""
    app_config = create_demo_home(tmp_path / "home")
    lines: list[str] = []
    with temporarily_armed_egress_policy(build_demo_policy()):
        outcome = run_demo_pipeline(app_config, lines.append)
        for forbidden_target in (("93.184.216.34", 443), ("127.0.0.1", find_unused_local_port())):
            with pytest.raises(EgressBlocked):
                socket.create_connection(forbidden_target, timeout=2)
        with pytest.raises(EgressBlocked, match="may not resolve host"):
            socket.getaddrinfo("example.org", 443)
    assert outcome.report_path.is_file() and outcome.published_paper_count >= 5
    assert outcome.paper_note_count == 30
    assert [summary.topic_key for summary in outcome.ranking_summaries] == [
        topic.topic_key for topic in load_graded_corpus().topics
    ]
    assert load_app_config(app_config.home_dir).extractor.image == ""  # no container is configured or needed
    assert any(line.startswith("[4/4]") for line in lines)


def test_the_demo_waits_out_the_last_minute_of_the_day_instead_of_publishing_an_empty_report(tmp_path, test_clock):  # noqa: F811
    app_config = create_demo_home(tmp_path / "home")
    test_clock.moment = datetime(2026, 11, 16, 23, 59, 30, tzinfo=UTC)
    said: list[str] = []
    timing = _timing_of_a_report_with_todays_reviews(
        app_config, said.append, lambda seconds: test_clock.advance(seconds=seconds)
    )
    assert timing.published_early and timing.report_date == "2026-11-17"
    assert said, "it says that it waits"


def test_local_source_files_hold_the_full_text_of_the_papers_that_have_sections(tmp_path):
    corpus = load_graded_corpus()
    written_count = write_local_source_files(corpus, tmp_path / "local_sources")
    papers_with_text = [paper for paper in corpus.papers if paper.full_text_sections]
    assert written_count == len(papers_with_text) > 0
    first_paper = papers_with_text[0]
    xml_text = (tmp_path / "local_sources" / f"{first_paper.doi.lower().replace('/', '_')}.xml").read_text(
        encoding="utf-8"
    )
    assert first_paper.full_text_sections[0].heading in xml_text
    assert "<body>" in xml_text and first_paper.full_text_sections[0].paragraphs[0].split(".")[0][:20] in xml_text


def test_a_busy_port_that_was_asked_for_ends_the_demo_with_a_hint_and_still_removes_the_home(tmp_path):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy_listener:
        busy_listener.bind(("127.0.0.1", 0))
        busy_listener.listen()
        busy_port = busy_listener.getsockname()[1]
        completed = subprocess.run(
            demo_cli_command("--home", str(tmp_path / "home"), "--port", str(busy_port)),
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
    assert completed.returncode == ConfigurationError.process_exit_code
    assert "--port" in completed.stderr
    assert not (tmp_path / "home").exists()


def test_the_default_port_falls_back_to_a_free_one_when_it_is_taken(tmp_path, monkeypatch, capsys):
    requested_ports: list[int] = []

    class StopAtOnce:
        server_name, server_port = "127.0.0.1", 4242

        def serve_forever(self, poll_interval: float) -> None:
            raise KeyboardInterrupt

        def server_close(self) -> None:
            pass

    def create_server(app_config, *, listen_address, port, snapshot_provider):
        requested_ports.append(port)
        if port == DEFAULT_PORT:
            raise DashboardPortUnavailable("taken", address_in_use=True, operator_hint="another port")
        return StopAtOnce()

    monkeypatch.setattr(demo_command, "create_dashboard_server", create_server)
    with pytest.raises(KeyboardInterrupt):
        demo_command._serve_page_until_interrupted(create_demo_home(tmp_path / "home"), None)
    assert requested_ports == [DEFAULT_PORT, 0]
    assert "http://127.0.0.1:4242/" in capsys.readouterr().out


def test_the_general_home_option_names_the_demo_home_and_is_never_ignored(tmp_path, monkeypatch):
    from paperwatch.interfaces.cli import main as cli_main

    monkeypatch.delenv(cli_main.HOME_ENVIRONMENT_VARIABLE, raising=False)
    assert demo_command.HOME_ENVIRONMENT_VARIABLE == cli_main.HOME_ENVIRONMENT_VARIABLE
    parse = cli_main.build_argument_parser().parse_args
    home_dir = (tmp_path / "demo-home").resolve()
    assert demo_command.requested_demo_home(parse(["--home", str(home_dir), "demo"])) == home_dir
    assert demo_command.requested_demo_home(parse(["demo", "--home", str(home_dir)])) == home_dir
    assert demo_command.requested_demo_home(parse(["--home", str(home_dir), "demo", "--home", str(home_dir)])) == (
        home_dir
    )
    assert demo_command.requested_demo_home(parse(["demo"])) is None  # a new temporary home
    with pytest.raises(ConfigurationError, match="two different demo homes"):
        demo_command.requested_demo_home(parse(["--home", str(home_dir), "demo", "--home", str(tmp_path / "other")]))


def test_the_general_home_option_refuses_a_real_home_like_the_demo_option(initialized_home):
    completed = subprocess.run(
        [sys.executable, "-m", "paperwatch", "--home", str(initialized_home.home_dir), "demo", "--no-dashboard"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == DemoHomeRefused.process_exit_code
    assert "is not empty" in completed.stderr
    assert (initialized_home.home_dir / "state" / "paperwatch.sqlite3").exists()


def test_the_demo_summary_says_that_it_ranks_with_a_stand_in_and_where_the_measured_figures_are(tmp_path):
    app_config = create_demo_home(tmp_path / "home")
    outcome = run_demo_pipeline(app_config, lambda line: None)
    summary = demo_command._describe_results(app_config, outcome, seconds=1.0, keep_home=True)
    assert "word-hashing stand-in" in summary and "understate" in summary and "docs/RANKING.md" in summary


# Sets "ignore SIGINT" and then becomes the command given after it: an ignored signal stays ignored across exec.
SIGINT_IGNORING_LAUNCHER = (
    "import os, signal, sys; signal.signal(signal.SIGINT, signal.SIG_IGN); os.execv(sys.argv[1], sys.argv[1:])"
)


def start_with_sigint_ignored(command: list[str]) -> subprocess.Popen[str]:
    """A child that inherits "ignore SIGINT", as one started as a background job of a non-interactive shell does."""
    return subprocess.Popen(
        [sys.executable, "-c", SIGINT_IGNORING_LAUNCHER, *command],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def wait_for_line(lines: queue.Queue[str | None], pattern: str) -> None:
    seen: list[str] = []
    while True:
        line = lines.get(timeout=120)
        assert line is not None, "the process ended before it printed the line:\n" + "".join(seen)
        seen.append(line)
        if re.search(pattern, line):
            return


def test_sigterm_ends_the_demo_like_ctrl_c_and_removes_its_home_even_when_sigint_is_ignored(tmp_path):
    home_dir = tmp_path / "demo-home"
    process = start_with_sigint_ignored(demo_cli_command("--home", str(home_dir), "--port", "0"))
    try:
        wait_for_line(read_lines_in_background(process), r"The page: http://")
        assert home_dir.is_dir()
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=30) == 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    assert not home_dir.exists()


def test_sigterm_ends_the_dashboard_cleanly_even_when_sigint_is_ignored(initialized_home):
    process = start_with_sigint_ignored(initialized_home.cli_command("dashboard", "--port", "0"))
    try:
        wait_for_line(read_lines_in_background(process), r"paperwatch dashboard: http://")
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=30) == 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
