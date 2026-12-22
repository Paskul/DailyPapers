"""Shared helpers: run the real CLI in a subprocess against a temporary home directory."""

from __future__ import annotations

import os
import socket
import sqlite3
import subprocess
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

FIXTURES_DIR = Path(__file__).parent / "fixtures"
RECORDED_PAPER_FIXTURE = FIXTURES_DIR / "recorded_paper.json"
ARXIV_ROUTE_FIXTURE = FIXTURES_DIR / "two_routes" / "arxiv_listing.json"
OPENALEX_ROUTE_FIXTURE = FIXTURES_DIR / "two_routes" / "openalex_record.json"
PROMPT_INJECTION_FIXTURE = FIXTURES_DIR / "prompt_injection_papers.json"

EXAMPLE_TOPIC_TOML = """
[[topics]]
id = "team-safety"
question = "Can a runtime monitor reject a joint robot plan before it blocks a human exit?"
public_queries = ["multi-robot runtime assurance"]
arxiv_categories = ["cs.RO"]
"""


# The template leaves the report time zone to the machine and shows the key commented out; tests that need a given
# zone replace this line. The machine's zone is pinned so no test depends on where it runs.
REPORT_TIMEZONE_TEMPLATE_LINE = '# timezone = "Europe/Berlin"'
os.environ["TZ"] = "America/New_York"
# What `paperwatch init` writes under the pinned zone: tests that start from an initialized home replace this line.
REPORT_TIMEZONE_INITIALIZED_LINE = 'timezone = "America/New_York"'

ONNX_EMBEDDING_BACKEND_LINE = 'embedding_backend = "onnx"'
HASHING_EMBEDDING_BACKEND_LINE = 'embedding_backend = "hashing"'


REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
MAXIMUM_FAILURE_ANNOTATIONS = 10  # GitHub keeps at most 10 error annotations of one step
MAXIMUM_ANNOTATION_MESSAGE_CHARACTERS = 4000


def github_error_annotation(title: str, message: str, file_path: str = "", line_number: int | None = None) -> str:
    """One `::error` workflow command. GitHub shows it on the run's page and, with a file and a line, at that line
    of a pull request. Line breaks and the characters that end a field are escaped, so no text starts a second
    command."""
    if len(message) > MAXIMUM_ANNOTATION_MESSAGE_CHARACTERS:  # the start and the end say the most
        message = message[:1500] + "\n[...]\n" + message[-(MAXIMUM_ANNOTATION_MESSAGE_CHARACTERS - 1500) :]
    data = message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    properties = {"file": file_path, "line": "" if line_number is None else str(line_number), "title": title}
    escaped_properties = ",".join(
        f"{name}="
        + value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A").replace(":", "%3A").replace(",", "%2C")
        for name, value in properties.items()
        if value
    )
    return f"::error {escaped_properties}::{data}"


def failure_annotations(reports: Sequence[pytest.TestReport | pytest.CollectReport]) -> list[str]:
    """An annotation for each failed test; past the number GitHub keeps, the last one names the remaining tests."""
    shown = reports if len(reports) <= MAXIMUM_FAILURE_ANNOTATIONS else reports[: MAXIMUM_FAILURE_ANNOTATIONS - 1]
    annotations = []
    for report in shown:
        crash = getattr(report.longrepr, "reprcrash", None)
        file_path, line_index, _ = report.location or ("", None, "")
        line_number = None if line_index is None else line_index + 1
        if crash is not None and Path(crash.path).resolve().is_relative_to(REPOSITORY_ROOT):
            file_path = Path(crash.path).resolve().relative_to(REPOSITORY_ROOT).as_posix()  # where it was raised
            line_number = crash.lineno
        message = crash.message if crash is not None else str(report.longrepr)
        annotations.append(github_error_annotation(report.nodeid, message, file_path, line_number))
    if len(shown) < len(reports):
        remaining = reports[len(shown) :]
        annotations.append(
            github_error_annotation(
                f"{len(remaining)} more failed tests", "\n".join(report.nodeid for report in remaining)
            )
        )
    return annotations


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    """On GitHub Actions, every failed test becomes an annotation: the run's page then names the test and its
    message, also for readers who cannot open the log (GitHub shows logs only to signed-in accounts)."""
    if os.environ.get("GITHUB_ACTIONS") != "true":
        return
    failed_reports = [*terminalreporter.stats.get("failed", []), *terminalreporter.stats.get("error", [])]
    for annotation in failure_annotations(failed_reports):
        terminalreporter.write_line(annotation)


@dataclass(frozen=True)
class CliResult:
    exit_code: int
    stdout: str
    stderr: str


class PaperwatchHome:
    """A temporary paperwatch home directory plus helpers to drive and inspect it."""

    def __init__(self, home_dir: Path) -> None:
        self.home_dir = home_dir

    def run_cli(self, *cli_arguments: str) -> CliResult:
        completed = subprocess.run(
            self.cli_command(*cli_arguments), capture_output=True, text=True, timeout=120, check=False
        )
        return CliResult(completed.returncode, completed.stdout, completed.stderr)

    def cli_command(self, *cli_arguments: str) -> list[str]:
        return [sys.executable, "-m", "paperwatch", "--home", str(self.home_dir), *cli_arguments]

    def start_cli(self, *cli_arguments: str, environment_overrides: dict[str, str] | None = None) -> subprocess.Popen:
        """Start the CLI without waiting, e.g. a worker the test will kill or race."""
        return subprocess.Popen(
            self.cli_command(*cli_arguments),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env={**os.environ, **(environment_overrides or {})},
        )

    def rate_and_promote(self) -> CliResult:
        """What follows a `collect` that short-listed papers: the worker has the model rate their abstracts, and the
        next `collect` promotes the well-rated ones. Returns the result of that `collect`."""
        rating_result = self.run_cli("work", "--once")
        assert "completed abstract_triage" in rating_result.stdout, rating_result.stdout + rating_result.stderr
        return self.run_cli("collect", "--skip-searches")

    def use_short_leases(self, lease_seconds: int = 2, renewal_interval_seconds: int = 1) -> None:
        self.replace_in_config("lease_seconds = 300", f"lease_seconds = {lease_seconds}")
        self.replace_in_config(
            "lease_renewal_interval_seconds = 60", f"lease_renewal_interval_seconds = {renewal_interval_seconds}"
        )

    def replace_in_config(self, old_text: str, new_text: str) -> None:
        config_path = self.home_dir / "config.toml"
        config_text = config_path.read_text()
        assert old_text in config_text, f"{old_text!r} not found in config.toml"
        config_path.write_text(config_text.replace(old_text, new_text))

    def use_fake_model(self) -> None:
        self.replace_in_config('backend = "llama_cpp"', 'backend = "fake"')
        self.use_hashing_test_embedder()

    def use_hashing_test_embedder(self) -> None:
        """Screening with the offline word-hashing embedder instead of the pinned ONNX model (not installed in CI).
        Idempotent, so it can follow use_fake_model."""
        if HASHING_EMBEDDING_BACKEND_LINE not in (self.home_dir / "config.toml").read_text():
            self.replace_in_config(ONNX_EMBEDDING_BACKEND_LINE, HASHING_EMBEDDING_BACKEND_LINE)

    def use_unreachable_model_endpoint(self) -> None:
        self.replace_in_config('"http://127.0.0.1:8080/v1"', f'"http://127.0.0.1:{find_unused_local_port()}/v1"')

    def make_todays_report_publishable_early(self) -> str:
        """`report` publishes a date only after its cutoff, or early (`--early`) for today's date. A subprocess
        test cannot move the clock, so pick a report timezone in which today's 23:59 cutoff is still at least an
        hour ahead, and a floor of 0 (the fake model's ratings stay below 65). Returns today's date there."""
        utc_moment = datetime.now(UTC)
        timezone_name = "UTC" if utc_moment.hour < 22 else "Etc/GMT+12"  # UTC-12: about 10:00-11:59 then
        self.replace_in_config(REPORT_TIMEZONE_INITIALIZED_LINE, f'timezone = "{timezone_name}"')
        self.replace_in_config('publish_time = "07:00"', 'publish_time = "23:59"')
        self.replace_in_config("minimum_reading_priority = 65", "minimum_reading_priority = 0")
        return utc_moment.astimezone(ZoneInfo(timezone_name)).date().isoformat()

    def add_example_topic(self) -> None:
        self.set_topics(EXAMPLE_TOPIC_TOML)

    def set_topics(self, topics_toml: str) -> None:
        """Make the home's topics exactly those of `topics_toml`: write topics.toml and apply it to the database
        with pruning, as `paperwatch topic apply --prune` does (see apply_test_topics)."""
        (self.home_dir / "topics.toml").write_text(topics_toml)
        connection = open_existing_test_database(self.home_dir / "state" / "paperwatch.sqlite3")
        try:
            apply_test_topics(connection, topics_toml)
        finally:
            connection.close()

    def query(self, sql: str, parameters: tuple = ()) -> list[sqlite3.Row]:
        connection = sqlite3.connect(self.home_dir / "state" / "paperwatch.sqlite3")
        connection.row_factory = sqlite3.Row
        try:
            return connection.execute(sql, parameters).fetchall()
        finally:
            connection.close()


def apply_test_topics(connection: sqlite3.Connection, topics_toml: str, *, prune: bool = True) -> list:
    """THE way tests create topics: reconcile the topic store with a topics.toml text, as `paperwatch topic apply
    --prune` does. Topics are data in the database; nothing reads topics.toml at run time. Returns the changes."""
    import tomllib

    from paperwatch.topics.topic_file import apply_topic_entries, parse_topics_document

    entries = parse_topics_document(tomllib.loads(topics_toml), "test topics")
    return apply_topic_entries(connection, entries, prune=prune)


def topic_id_by_key(connection: sqlite3.Connection, topic_key: str) -> str:
    """The internal id of the active or paused topic with this key (tables store ids; people use keys)."""
    from paperwatch.storage.topic_store import load_unarchived_topic_by_key

    topic = load_unarchived_topic_by_key(connection, topic_key)
    assert topic is not None, f"no topic {topic_key!r}"
    return topic.topic_id


def open_existing_test_database(database_path: Path) -> sqlite3.Connection:
    from paperwatch.storage.database import open_initialized_database

    return open_initialized_database(database_path)


def open_test_database(database_path: Path) -> sqlite3.Connection:
    """A new, empty paperwatch database with the current schema, opened like the application opens it."""
    from paperwatch.storage.database import initialize_database, open_initialized_database

    database_path.parent.mkdir(parents=True, exist_ok=True)
    initialize_database(database_path)
    return open_initialized_database(database_path)


def build_in_process_app(
    home_dir: Path,
    *,
    topics_toml: str = EXAMPLE_TOPIC_TOML,
    config_replacements: dict[str, str] | None = None,
    model_client=None,
    use_configured_model_backend: bool = False,
    use_onnx_embedder: bool = False,
):
    """Init a home in this process, write and apply its topics (apply_test_topics) and config edits, and load an
    AppContext.

    The model is a FakeModelClient unless `model_client` is given, or `use_configured_model_backend` asks for the
    client config.toml describes (e.g. the real llama.cpp client pointed at a FakeLlamaServer). Screening uses the
    offline hashing embedder unless `use_onnx_embedder` keeps the template's pinned ONNX model."""
    from paperwatch.app.context import AppContext
    from paperwatch.interfaces.cli.commands.init_command import run_init_command
    from paperwatch.roles.fake_answers import build_fake_model_client

    run_init_command(home_dir, None)
    (home_dir / "topics.toml").write_text(topics_toml)
    topics_connection = open_existing_test_database(home_dir / "state" / "paperwatch.sqlite3")
    try:
        apply_test_topics(topics_connection, topics_toml)
    finally:
        topics_connection.close()
    config_path = home_dir / "config.toml"
    config_text = config_path.read_text()
    if not use_onnx_embedder:
        config_text = config_text.replace(ONNX_EMBEDDING_BACKEND_LINE, HASHING_EMBEDDING_BACKEND_LINE)
    for old_text, new_text in (config_replacements or {}).items():
        assert old_text in config_text, f"{old_text!r} not found in config.toml"
        config_text = config_text.replace(old_text, new_text)
    config_path.write_text(config_text)
    if use_configured_model_backend:
        return AppContext.load(home_dir)
    return AppContext.load(
        home_dir, model_backend=model_client if model_client is not None else build_fake_model_client()
    )


def find_unused_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_socket:
        probe_socket.bind(("127.0.0.1", 0))
        return probe_socket.getsockname()[1]


@pytest.fixture
def initialized_home(tmp_path: Path) -> PaperwatchHome:
    paperwatch_home = PaperwatchHome(tmp_path / "paperwatch-home")
    init_result = paperwatch_home.run_cli("init")
    assert init_result.exit_code == 0, init_result.stderr
    # `collect --skip-searches` fetches full texts, and a child process has no fake providers to ask.
    paperwatch_home.replace_in_config("daily_source_text_budget = 30", "daily_source_text_budget = 0")
    return paperwatch_home


@contextmanager
def promotion_without_ratings() -> Iterator[None]:
    """Promotion takes the best-ranked papers at once, as it does when no model has rated an abstract for
    `[screening.triage] max_wait_hours`: for tests of what follows a promotion, whose papers nobody rates first."""
    from paperwatch.pipeline.screening import review_promotion
    from paperwatch.pipeline.screening.triage_promotion import load_triage_inputs

    def load_with_every_topic_in_fallback(connection, relevance_by_topic_id, *arguments):
        inputs = load_triage_inputs(connection, relevance_by_topic_id, *arguments)
        rules = replace(inputs.rules, fallback_topic_ids=frozenset(relevance_by_topic_id))
        return replace(inputs, rules=rules)

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(review_promotion, "load_triage_inputs", load_with_every_topic_in_fallback)
        yield


@pytest.fixture
def every_topic_in_fallback() -> Iterator[None]:
    """The whole test runs with `promotion_without_ratings`."""
    with promotion_without_ratings():
        yield


@pytest.fixture(autouse=True)
def no_real_waiting_for_paused_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    """The source-text stage sleeps through a short provider pause (collection.source_text_pause_wait_seconds). Tests
    never sleep: a test that wants the wait to succeed replaces this with a function that advances its clock."""
    from paperwatch.pipeline.fulltext import source_text

    monkeypatch.setattr(source_text, "wait_for_provider_pause", lambda seconds: None)
