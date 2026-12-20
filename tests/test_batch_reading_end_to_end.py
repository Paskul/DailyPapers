"""The real reading pipeline over the batch route: reading jobs with their real roles, job threads, the batch steps,
the real SDK against the fake API, and a restart while a batch is open; compared with the same papers read with
direct calls (`work --now`)."""

from __future__ import annotations

import hashlib
import itertools
import json
import re
import threading
import time
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from conftest import build_in_process_app
from fake_anthropic_server import DEFAULT_USAGE, FakeAnthropicServer
from test_batch_parking import cutoff_far_from_now
from test_evidence_reading import SMALL_READING_LIMITS, add_paper, synthetic_full_text

from paperwatch.app.context import AppContext
from paperwatch.app.worker import batch_steps
from paperwatch.app.worker.loop import run_worker_loop
from paperwatch.core.clock import utc_now
from paperwatch.core.worker_stop import request_worker_stop, reset_worker_stop_request
from paperwatch.models import anthropic_backend
from paperwatch.models.anthropic_backend import AnthropicBackend
from paperwatch.models.batch_interface import BATCH_PRICE_FACTOR
from paperwatch.roles.fake_answers import FAKE_ANSWER_BUILDERS_BY_ROLE
from paperwatch.storage.database import connect_database

MODEL_ID = "claude-sonnet-5-5"
CAN_WAIT_ROLES = {"section_reader", "reviewer", "topic_assessor", "research", "comparison", "phrase_suggester"}
UNIT_COST_USD = (
    DEFAULT_USAGE["input_tokens"] * 2.0
    + DEFAULT_USAGE["output_tokens"] * 10.0
    + DEFAULT_USAGE["cache_read_input_tokens"] * 0.10
    + DEFAULT_USAGE["cache_creation_input_tokens"] * 2.50
) / 1_000_000
PAPERS = (
    ("2611.00101v1", "Monitoring deployed models with drift tests (synthetic)"),
    ("2611.00102v1", "Shadow evaluation for production classifiers (synthetic)"),
    ("2611.00103v1", "Alerting on label delay in deployed models (synthetic)"),
)
WAIT_SECONDS = 60


class RoleInputLedger:
    """Test-only: the role input of every request, by the SHA-256 of its user message, recorded as it is built, so the
    fake API can answer with a valid role answer (the role input itself is never sent)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_message: dict[str, tuple[str, Any]] = {}

    def record(self, request: Any) -> None:
        with self._lock:
            self._by_message[_sha256(request.user_message)] = (request.role_name, request.role_input)

    def role_of(self, request_body: dict[str, Any]) -> tuple[str, Any]:
        with self._lock:
            return self._by_message[_sha256(request_body["messages"][0]["content"])]

    def answer(self, request_body: dict[str, Any]) -> str:
        role_name, role_input = self.role_of(request_body)
        return json.dumps(FAKE_ANSWER_BUILDERS_BY_ROLE[role_name](role_input), ensure_ascii=False)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@pytest.fixture
def recording_backends(monkeypatch):
    """Every Anthropic backend the app builds records the role input of the requests it is given."""
    ledger = RoleInputLedger()

    class RecordingBackend(AnthropicBackend):
        def batch_request_body(self, request):
            ledger.record(request)
            return super().batch_request_body(request)

        def complete(self, request):
            ledger.record(request)
            return super().complete(request)

    def build(*arguments: Any, **keyword_arguments: Any) -> AnthropicBackend:
        return RecordingBackend(*arguments, **{**keyword_arguments, "sdk_max_retries": 0})

    monkeypatch.setattr(anthropic_backend, "AnthropicBackend", build)
    return ledger


@pytest.fixture
def advancing_batch_clock(monkeypatch):
    """The batch steps' clock moves 11 minutes per reading, so every gather and poll interval has passed."""
    ticks = itertools.count(1)
    monkeypatch.setattr(batch_steps, "utc_now", lambda: utc_now() + timedelta(minutes=11 * next(ticks)))


def hosted_home(tmp_path: Path, server: FakeAnthropicServer) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    home = tmp_path / "home"
    key_file = tmp_path / "anthropic.key"
    key_file.write_text("sk-ant-test-dummy-key-0000\n", encoding="utf-8")
    key_file.chmod(0o600)  # the backend reads only a key file private to this account
    app = build_in_process_app(
        home,
        use_configured_model_backend=True,
        config_replacements={
            **SMALL_READING_LIMITS,
            "single_pass_max_characters = 0": "single_pass_max_characters = 1500",  # read in sections
            '[model]\nbackend = "llama_cpp"': (
                f'[model]\nbackend = "anthropic"\nmodel = "{MODEL_ID}"\napi_key_file = "{key_file}"\n'
                'batch = true\nmax_concurrent_requests = 4\nrefusal_fallback = "default"\n'
                "# the template's backend comment follows:"
            ),
            'base_url = "http://127.0.0.1:8080/v1"': f'base_url = "{server.base_url}"',
            "[privacy]\nallow_hosted_models = false": "[privacy]\nallow_hosted_models = true",
            "[spend]\ndaily_limit_usd = 0.0\nmonthly_limit_usd = 0.0": (
                "[spend]\ndaily_limit_usd = 50.0\nmonthly_limit_usd = 500.0"
            ),
            "concurrency = 1": "concurrency = 4",
            "idle_poll_seconds = 60": "idle_poll_seconds = 1",
            **cutoff_far_from_now(),
        },
    )
    for identifier, title in PAPERS:
        add_paper(app, identifier, title, extracted_text=synthetic_full_text())
    app.close()
    return home


def run_worker_until(app: AppContext, finished: Callable[[], bool]) -> None:
    """The real worker loop with four job threads; a watcher stops it once `finished()` holds."""
    reset_worker_stop_request()
    watcher_done = threading.Event()

    def watch() -> None:
        deadline = time.monotonic() + WAIT_SECONDS
        while not finished() and time.monotonic() < deadline:
            time.sleep(0.05)
        request_worker_stop()
        watcher_done.set()

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    run_worker_loop(app, on_started=lambda: None, on_cycle_report=lambda report: None, concurrency=4)
    assert watcher_done.wait(WAIT_SECONDS)
    reset_worker_stop_request()


def query(home: Path, sql: str) -> list[tuple]:
    connection = connect_database(home / "state" / "paperwatch.sqlite3")
    try:
        return [tuple(row) for row in connection.execute(sql).fetchall()]
    finally:
        connection.close()


def unfinished_job_count(home: Path) -> int:
    return query(home, "SELECT COUNT(*) FROM jobs WHERE status NOT IN ('done', 'failed')")[0][0]


INTERNAL_ID = re.compile(r"\b(?:e|r|j|tpc|seed)_[0-9a-f]{16}\b")
COMPARISON_KEYS = {"compared_review_ids", "relative_value", "comparison_available"}


def without_internal_ids(text: str) -> str:
    return INTERNAL_ID.sub("<id>", text)


def without_comparison(assessment_rows: list[tuple]) -> list[tuple]:
    """Assessments without what comes from comparing with other readings (and the score it moves)."""

    def strip(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: strip(item) for key, item in value.items() if key not in COMPARISON_KEYS}
        if isinstance(value, list):
            return [strip(item) for item in value]
        return value

    stripped = []
    for title, _topic_score, assessment_json in assessment_rows:
        assessment = strip(json.loads(assessment_json))
        assessment["scoring"].pop("reading_priority_score")
        stripped.append((title, json.dumps(assessment, sort_keys=True)))
    return stripped


def reading_outcomes(home: Path) -> dict[str, Any]:
    """What the readings stored, keyed by the paper's title, with the internal ids (random per home) masked."""
    outcomes = {
        "reviews": sorted(
            query(
                home,
                """SELECT papers.title, reviews.coverage, reviews.review_json, reviews.reading_record_json,
                          reviews.model_identity
                   FROM reviews JOIN papers USING (paper_id)""",
            )
        ),
        "stages": sorted(
            query(
                home,
                """SELECT papers.title, stage_key, role_name, result_json
                   FROM review_stage_results JOIN papers USING (paper_id)""",
            )
        ),
        "assessments": sorted(
            query(
                home,
                """SELECT papers.title, review_topic_assessments.topic_score, review_topic_assessments.assessment_json
                   FROM review_topic_assessments JOIN reviews USING (review_id) JOIN papers USING (paper_id)""",
            )
        ),
    }
    return {
        name: sorted(tuple(without_internal_ids(str(value)) for value in row) for row in rows)
        for name, rows in outcomes.items()
    }


def read_directly(tmp_path: Path, ledger: RoleInputLedger) -> dict[str, Any]:
    with FakeAnthropicServer(choose_final_answer=ledger.answer) as server:
        home = hosted_home(tmp_path / "direct", server)
        app = AppContext.load(home)
        app.sends_model_calls_directly = True  # `paperwatch work --now`
        run_worker_until(app, lambda: unfinished_job_count(home) == 0)
        app.close()
        assert server.received_batch_creations == []
        assert {status for (status,) in query(home, "SELECT status FROM jobs")} == {"done"}
        return reading_outcomes(home)


def read_through_batches(
    tmp_path: Path, ledger: RoleInputLedger, *, refuse: Callable[[str], bool] = lambda role_name: False
) -> tuple[Path, FakeAnthropicServer]:
    server = FakeAnthropicServer(choose_final_answer=ledger.answer)
    server.batch_outcome_for = lambda params: "refusal" if refuse(ledger.role_of(params)[0]) else "succeeded"
    server.__enter__()
    try:
        home = hosted_home(tmp_path / "batch", server)
        # First run: every job parks and the first batch is submitted; the batch stays open, and the worker is
        # stopped and thrown away before its results are fetched, as a restart.
        server.hold_batches_open = True
        app = AppContext.load(home)
        run_worker_until(app, lambda: bool(server.received_batch_creations))
        app.close()
        assert query(home, "SELECT COUNT(*) FROM jobs WHERE status = 'waiting_for_batch'")[0][0] > 0
        assert query(home, "SELECT COUNT(*) FROM reviews")[0][0] == 0

        server.end_open_batches()
        server.hold_batches_open = False
        restarted_app = AppContext.load(home)
        run_worker_until(restarted_app, lambda: unfinished_job_count(home) == 0)
        restarted_app.close()
    finally:
        server.__exit__(None, None, None)
    return home, server


def assert_the_batch_route_was_used_cleanly(home: Path, server: FakeAnthropicServer) -> None:
    assert {status for (status,) in query(home, "SELECT status FROM jobs")} == {"done"}  # none parked or failed
    assert query(home, "SELECT COUNT(*) FROM reviews")[0][0] == len(PAPERS)
    assert query(home, "SELECT COUNT(*) FROM batch_requests WHERE status IN ('pending', 'submitted')") == [(0,)]
    custom_ids = [
        request["custom_id"] for creation in server.received_batch_creations for request in creation["requests"]
    ]
    assert len(custom_ids) == len(set(custom_ids))  # no request was submitted twice
    assert len(server.received_batch_creations) >= 3  # one paper's calls come in sequence: several rounds


def test_readings_over_the_batch_route_with_job_threads_and_a_restart_match_the_direct_readings(
    tmp_path, recording_backends, advancing_batch_clock
):
    ledger = recording_backends
    direct_outcomes = read_directly(tmp_path, ledger)
    home, server = read_through_batches(tmp_path, ledger)

    assert_the_batch_route_was_used_cleanly(home, server)
    assert server.received_message_requests == []  # every call of a can-wait role went through a batch
    batch_roles = {
        ledger.role_of(request["params"])[0]
        for creation in server.received_batch_creations
        for request in creation["requests"]
    }
    assert {"section_reader", "reviewer", "topic_assessor"} <= batch_roles <= CAN_WAIT_ROLES

    calls = query(home, "SELECT role_name, outcome, cost_usd, batch_request_id FROM model_calls")
    assert calls and all(outcome == "ok" and batch_request_id for _role, outcome, _cost, batch_request_id in calls)
    answered = query(home, "SELECT COUNT(*) FROM batch_requests WHERE status = 'succeeded'")[0][0]
    assert answered == len(calls)
    total_cost = query(home, "SELECT SUM(cost_usd) FROM model_calls")[0][0]
    assert total_cost == pytest.approx(UNIT_COST_USD * BATCH_PRICE_FACTOR * len(calls))

    batch_outcomes = reading_outcomes(home)
    assert batch_outcomes["reviews"] == direct_outcomes["reviews"]
    assert batch_outcomes["stages"] == direct_outcomes["stages"]
    # The comparison with other readings can differ: a direct reading compares with every reading finished before
    # its assessment (which depends on how the job threads happened to run), a reading that waited for a batch only
    # with those finished before its first batch request (here none: the three readings start together).
    assert not any(json.loads(row[2])["compared_review_ids"] for row in batch_outcomes["assessments"])
    assert without_comparison(batch_outcomes["assessments"]) == without_comparison(direct_outcomes["assessments"])


def test_a_refused_batch_item_in_a_reading_is_sent_again_directly_and_the_reading_finishes(
    tmp_path, recording_backends, advancing_batch_clock
):
    ledger = recording_backends
    refused_once: list[str] = []

    def refuse_the_first_review(role_name: str) -> bool:
        if role_name == "reviewer" and not refused_once:
            refused_once.append(role_name)
            return True
        return False

    home, server = read_through_batches(tmp_path, ledger, refuse=refuse_the_first_review)

    assert_the_batch_route_was_used_cleanly(home, server)
    [direct_request] = server.received_message_requests
    assert ledger.role_of(direct_request)[0] == "reviewer"
    assert direct_request["fallbacks"] == "default"  # the re-send carries the refusal fallback
    outcomes = query(home, "SELECT role_name, outcome FROM model_calls WHERE outcome != 'ok'")
    assert outcomes == [("reviewer", "refused")]
    assert query(home, "SELECT COUNT(*) FROM model_calls WHERE role_name = 'reviewer' AND outcome = 'ok'") == [
        (len(PAPERS),)
    ]
