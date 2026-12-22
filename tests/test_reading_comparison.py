"""`paperwatch evaluate reading`: the same papers read in one call and section by section, for a person to judge.

The fake model's two ways give different texts (paperwatch.roles.fake_answers), so a test can tell which reading stands
where. Checked: what a comparison may change in a home, when the stored reading is used again, that the file does not
give the order away, and what happens to finished papers when the run is stopped, fails, or finds its file edited.
"""

from __future__ import annotations

import dataclasses
import json
import re
import signal
import threading
import time
from pathlib import Path

import pytest
from conftest import PaperwatchHome, build_in_process_app
from test_concurrent_work import GENEROUS_SPEND_LIMITS, WAIT_SECONDS, fake_with_slots, single_model_registry
from test_evidence_reading import SMALL_READING_LIMITS, add_paper, drain, synthetic_full_text

from paperwatch.app import reading_evaluation
from paperwatch.app.reading_evaluation import ComparisonFiles, compare_readings
from paperwatch.core.errors import (
    InferenceLockTimeout,
    ModelCallTimedOut,
    ModelServiceUnavailable,
    OutputWriteError,
    PaperwatchError,
)
from paperwatch.core.worker_stop import WorkerStopRequested, interruptible_model_wait, reset_worker_stop_request
from paperwatch.interfaces.cli import main as cli
from paperwatch.interfaces.cli.commands.stop_signals import end_model_waits_on_stop_signals
from paperwatch.models import inference_lock
from paperwatch.models.inference_lock import hold_inference_lock
from paperwatch.models.types import TokenUsage
from paperwatch.pipeline.evaluation.reading_comparison import (
    ComparedPaper,
    ReadingWay,
    compared_papers_from_json,
    measure_reading,
    reading_order,
    render_reading_comparison,
)
from paperwatch.roles import base as role_runner
from paperwatch.roles.answer_salvage import AnswerSalvage
from paperwatch.roles.fake_answers import build_fake_model_client, build_fake_review, build_fake_section_notes
from paperwatch.security.egress_guard import EgressPolicy
from paperwatch.storage.database import database_file_of
from paperwatch.storage.evaluation_queries import ReadingCall

ONE_CALL_SUMMARY = "We check joint plans before dispatch."  # what the fake model makes of the passages
BY_SECTION_SUMMARY = "Offline fake review: the fake model quotes the opening words of the text."
COSTS_HEADING = "## What each way cost"
SECTIONS_PER_PAPER = 3  # of synthetic_full_text under SMALL_READING_LIMITS


@pytest.fixture(autouse=True)
def no_pause_between_calls(monkeypatch):
    monkeypatch.setattr(reading_evaluation, "PAUSE_BEFORE_CALL_SECONDS", 0.0)


@pytest.fixture
def app_with_model(tmp_path):
    """An app and its fake model. `answers` in a test replaces single answers of the model (see scripted)."""
    fake_model = build_fake_model_client()
    app = build_in_process_app(tmp_path / "home", config_replacements=SMALL_READING_LIMITS, model_client=fake_model)
    yield app, fake_model
    app.close()


def add_read_papers(app, count: int) -> list[str]:
    """Papers the worker has read section by section, in the order in which a comparison takes them."""
    paper_ids = [
        add_paper(
            app,
            f"2611.0000{number}v1",
            f"Monitor paper {number} (synthetic)",
            extracted_text=f"{synthetic_full_text()}\n\nPaper {number} ends here.",
        )
        for number in range(1, count + 1)
    ]
    drain(app)
    return [
        row["paper_id"]
        for row in app.connection.execute("SELECT paper_id FROM reviews ORDER BY completed_at DESC, review_id")
        if row["paper_id"] in paper_ids
    ]


def compare(app, output_path: Path, paper_count: int = 10) -> tuple[ComparisonFiles, list[str]]:
    messages: list[str] = []
    return compare_readings(app, output_path, paper_count, messages.append), messages


def table_contents(app) -> dict[str, list[tuple]]:
    """Every table's rows, without the time of a service's last success, which each model call moves."""
    table_names = [row["name"] for row in app.connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
    return {
        name: sorted(
            (
                tuple(row[column] for column in row.keys() if (name, column) != ("service_state", "last_success_at"))  # noqa: SIM118  # iterating a sqlite3.Row gives values
                for row in app.connection.execute(f'SELECT * FROM "{name}"')  # noqa: S608  # names read from the schema
            ),
            key=repr,
        )
        for name in table_names
    }


def test_only_the_missing_way_is_read_and_the_home_keeps_everything_but_its_call_log(app_with_model, tmp_path):
    app, fake_model = app_with_model
    paper_ids = add_read_papers(app, 2)
    before, requests_before = table_contents(app), len(fake_model.received_requests)

    files, messages = compare(app, tmp_path / "pairs.md")

    assert [request.role_name for request in fake_model.received_requests[requests_before:]] == ["reviewer"] * 2
    after = table_contents(app)
    assert {name for name in after if after[name] != before[name]} == {"model_calls", "activity_log"}
    assert [paper.paper_id for paper in files.papers] == paper_ids
    for paper in files.papers:
        one_call, by_section = paper.readings[ReadingWay.ONE_CALL], paper.readings[ReadingWay.BY_SECTION]
        assert (one_call.is_stored, one_call.calls) == (False, 1)
        assert (by_section.is_stored, by_section.calls) == (True, SECTIONS_PER_PAPER + 1)
    assert messages[0].startswith("2 papers, 0 of them done; there are no more")


def test_the_file_shows_which_way_was_which_only_at_its_end(app_with_model, tmp_path):
    app, _ = app_with_model
    paper_ids = add_read_papers(app, 3)
    app.connection.execute(  # what llama.cpp reports: the wait for a turn is not part of the model's time
        "UPDATE model_calls SET duration_seconds = 9999, prompt_seconds = 60, generation_seconds = 120, "
        "input_tokens = 1000, cache_read_tokens = 500, output_tokens = 50"
    )
    compare(app, tmp_path / "pairs.md")
    markdown = (tmp_path / "pairs.md").read_text(encoding="utf-8")

    to_judge, costs_and_key = markdown.split(COSTS_HEADING)
    pairs = re.split(r"^## \d+\. ", to_judge, flags=re.MULTILINE)[1:]
    assert len(pairs) == 3
    for number, (paper_id, pair) in enumerate(zip(paper_ids, pairs, strict=True), start=1):
        assert not re.search(r"one call|section by section|stored|minute|token", pair)
        assert re.findall(r"^### (.+)$", pair, flags=re.MULTILINE) == ["Summary", "Method", "Results", "Limitations"]
        way_a, way_b = reading_order(paper_id)
        assert f"| {number} | {way_a.label} | {way_b.label} |" in costs_and_key
        text_by_way = {ReadingWay.ONE_CALL: ONE_CALL_SUMMARY, ReadingWay.BY_SECTION: BY_SECTION_SUMMARY}
        assert f"**A**\n\n- {text_by_way[way_a]}\n\n**B**\n\n- {text_by_way[way_b]}\n" in pair
    assert "| 1 | section by section (stored) | 12.0 | 6,000 | 200 | 4 | 1 | 0 |" in costs_and_key  # four calls
    assert "| all | section by section | 36.0 | 18,000 | 600 | 12 | 3 | 0 |" in costs_and_key


def test_the_last_line_names_a_setting_that_does_what_it_says(app_with_model, tmp_path):
    app, _ = app_with_model
    add_read_papers(app, 1)
    compare(app, tmp_path / "pairs.md")
    last_line = (tmp_path / "pairs.md").read_text(encoding="utf-8").splitlines()[-1]
    assert last_line.startswith(
        "Your settings read these papers section by section. If you prefer the single call, set "
    )
    (advised_line,) = re.findall(r"`(single_pass_max_characters = \d+)`", last_line)

    PaperwatchHome(tmp_path / "home").replace_in_config("single_pass_max_characters = 0", advised_line)
    from paperwatch.app.context import AppContext

    advised_model = build_fake_model_client()
    advised_app = AppContext.load(tmp_path / "home", model_backend=advised_model)
    add_paper(
        advised_app,
        "2611.00009v1",
        "Read under the advised setting (synthetic)",
        extracted_text=f"{synthetic_full_text()}\n\nPaper 9 ends here.",
    )
    drain(advised_app)
    advised_app.close()
    assert not advised_model.requests_for_role("section_reader")
    (request,) = advised_model.requests_for_role("reviewer")
    assert request.role_input is not None and request.role_input["reading_mode"] == ReadingWay.ONE_CALL


@pytest.mark.parametrize(
    "change",
    [
        "UPDATE model_calls SET prompt_version = 'section-reader-v3' WHERE role_name = 'section_reader'",
        "UPDATE model_calls SET prompt_version = 'reviewer-evidence-v3' WHERE role_name = 'reviewer'",
        "UPDATE model_calls SET model_identity = 'another model' WHERE role_name = 'section_reader'",
        "DELETE FROM model_calls WHERE role_name = 'section_reader'",
        "UPDATE reviews SET reading_record_json = json_set(reading_record_json, '$.segmentation_version', 'older')",
        "UPDATE reviews SET source_text_sha256 = 'of an earlier text'",
    ],
)
def test_a_stored_reading_that_a_new_one_would_not_repeat_is_read_again(app_with_model, tmp_path, change):
    app, fake_model = app_with_model
    add_read_papers(app, 1)
    app.connection.execute(change)
    section_calls_before = len(fake_model.requests_for_role("section_reader"))

    files, _ = compare(app, tmp_path / "pairs.md")

    assert len(fake_model.requests_for_role("section_reader")) - section_calls_before == SECTIONS_PER_PAPER
    reading = files.papers[0].readings[ReadingWay.BY_SECTION]
    assert (reading.is_stored, reading.calls) == (False, SECTIONS_PER_PAPER + 1)


@pytest.mark.parametrize(
    "interruption, costs_a_call", [(InferenceLockTimeout("the worker reads"), 0), (ModelCallTimedOut("too slow"), 1)]
)
def test_a_reading_continues_after_its_last_finished_section(app_with_model, tmp_path, interruption, costs_a_call):
    app, fake_model = app_with_model
    add_read_papers(app, 1)
    app.connection.execute("DELETE FROM model_calls")  # the stored reading cannot be used
    section_calls = []

    def second_section_fails_once(request) -> str:
        section_calls.append(request.role_input["reading_section"]["section_number"])
        if len(section_calls) == 2:
            raise interruption
        return json.dumps(build_fake_section_notes(request.role_input))

    fake_model._canned_final_answers_by_role["section_reader"] = second_section_fails_once
    files, messages = compare(app, tmp_path / "pairs.md")

    assert files.papers[0].readings[ReadingWay.BY_SECTION].calls == SECTIONS_PER_PAPER + 1 + costs_a_call
    assert len(section_calls) == SECTIONS_PER_PAPER + 1  # only the failed section was asked for again
    assert section_calls[1] == section_calls[2]
    assert sum("waiting for a turn" in message or "trying again" in message for message in messages) == 1


def test_a_paper_whose_reading_fails_is_named_and_the_others_go_on(app_with_model, tmp_path):
    app, fake_model = app_with_model
    failing_paper_id, other_paper_id = add_read_papers(app, 2)
    failing_title = app.connection.execute(
        "SELECT title FROM papers WHERE paper_id = ?", (failing_paper_id,)
    ).fetchone()["title"]

    def no_json_for_the_first_paper(request) -> str:
        one_call = request.role_input["reading_mode"] == ReadingWay.ONE_CALL
        if one_call and failing_title in json.dumps(request.role_input["paper"]):
            return "no JSON"
        return json.dumps(build_fake_review(request.role_input))

    fake_model._canned_final_answers_by_role["reviewer"] = no_json_for_the_first_paper
    files, _ = compare(app, tmp_path / "pairs.md")

    assert [paper.paper_id for paper in files.papers] == [failing_paper_id, other_paper_id]
    assert (files.papers[0].failure or "").startswith("one call: ") and files.papers[1].failure is None
    to_judge, costs_and_key = (tmp_path / "pairs.md").read_text(encoding="utf-8").split(COSTS_HEADING)
    assert "## 1. " in to_judge and "## 2. " not in to_judge
    assert "Not compared, because a reading failed:\n\n- Monitor paper" in costs_and_key

    requests_before = len(fake_model.received_requests)
    compare(app, tmp_path / "pairs.md")
    assert len(fake_model.received_requests) == requests_before  # both papers are settled


def test_after_an_outage_the_same_command_continues_at_once_with_the_papers_left(app_with_model, tmp_path):
    app, fake_model = app_with_model
    add_read_papers(app, 2)
    reviews = iter(["answered", "server down", "answered"])

    def second_call_finds_no_server(request) -> str:
        if next(reviews) == "server down":
            raise ModelServiceUnavailable("connection refused")
        return json.dumps(build_fake_review(request.role_input))

    fake_model._canned_final_answers_by_role["reviewer"] = second_call_finds_no_server
    with pytest.raises(ModelServiceUnavailable):
        compare(app, tmp_path / "pairs.md")
    first_file = (tmp_path / "pairs.md").read_text(encoding="utf-8")
    assert "> 1 of 2 papers so far." in first_file and "## 1. " in first_file

    files, messages = compare(app, tmp_path / "pairs.md")  # the model is still paused, but the operator asks now
    assert next(reviews, None) is None  # the first paper was not read again
    assert messages[0].startswith("2 papers, 1 of them done")
    assert len(files.papers) == 2
    first_pair = first_file[first_file.index("## 1. ") : first_file.index("---\n")]
    complete_file = (tmp_path / "pairs.md").read_text(encoding="utf-8")
    assert first_pair in complete_file and "so far" not in complete_file


def test_a_worker_that_waits_for_the_model_goes_first(app_with_model, tmp_path, monkeypatch):
    app, fake_model = app_with_model
    add_read_papers(app, 1)
    app.connection.execute("DELETE FROM model_calls")  # so that several calls follow each other
    # As in real life: far shorter than the pause, far longer than the time between two calls without one.
    monkeypatch.setattr(inference_lock, "LOCK_RETRY_INTERVAL_SECONDS", 0.15)
    monkeypatch.setattr(reading_evaluation, "PAUSE_BEFORE_CALL_SECONDS", 0.6)
    section_calls: list[object] = []
    calls_before_the_workers_turn: list[int] = []

    def wait_like_a_worker() -> None:
        with hold_inference_lock(app.config.inference_lock_path, WAIT_SECONDS):
            calls_before_the_workers_turn.append(len(section_calls))

    worker = threading.Thread(target=wait_like_a_worker)

    def worker_comes_during_the_first_section(request) -> str:
        section_calls.append(request)
        if len(section_calls) == 1:
            worker.start()
            time.sleep(0.05)  # it finds the slot taken, and from then on looks at its own interval
        return json.dumps(build_fake_section_notes(request.role_input))

    fake_model._canned_final_answers_by_role["section_reader"] = worker_comes_during_the_first_section
    compare(app, tmp_path / "pairs.md")
    worker.join(WAIT_SECONDS)
    assert len(section_calls) == SECTIONS_PER_PAPER and calls_before_the_workers_turn == [1]


def test_the_reports_reservation_is_looked_up_in_the_homes_own_database(app_with_model, tmp_path, monkeypatch):
    app, _ = app_with_model
    add_read_papers(app, 1)
    asked_databases = []
    monkeypatch.setattr(
        role_runner,
        "wait_while_inference_is_reserved",
        lambda connection: asked_databases.append(database_file_of(connection)),
    )
    compare(app, tmp_path / "pairs.md")
    assert asked_databases == [app.config.database_path]


def test_a_hosted_model_is_paid_from_the_homes_spend_limit_and_reads_sections_side_by_side(tmp_path):
    slot_count = 3
    sections_in_flight = threading.Barrier(slot_count, timeout=WAIT_SECONDS)
    hosted_model = fake_with_slots(slot_count, hosted=True, usage=TokenUsage(100_000, 2_000))
    app = build_in_process_app(tmp_path / "home", config_replacements={**SMALL_READING_LIMITS, **GENEROUS_SPEND_LIMITS})
    app.model_registry = single_model_registry(hosted_model)
    add_read_papers(app, 1)
    assert not hosted_model.requests_for_role("section_reader")  # a hosted model reads what fits in one call
    before = table_contents(app)
    cost_before = app.connection.execute("SELECT SUM(cost_usd) FROM model_calls").fetchone()[0]

    def sections_meet(request) -> str:
        sections_in_flight.wait()
        return json.dumps(build_fake_section_notes(request.role_input))

    hosted_model._canned_final_answers_by_role["section_reader"] = sections_meet
    files, _ = compare(app, tmp_path / "pairs.md")

    readings = files.papers[0].readings
    assert readings[ReadingWay.ONE_CALL].is_stored and not readings[ReadingWay.BY_SECTION].is_stored
    assert readings[ReadingWay.BY_SECTION].prompt_tokens == (SECTIONS_PER_PAPER + 1) * 100_000
    after = table_contents(app)
    assert {name for name in after if after[name] != before[name]} == {"model_calls", "activity_log"}
    cost_after = app.connection.execute("SELECT SUM(cost_usd) FROM model_calls").fetchone()[0]
    assert cost_after - cost_before == pytest.approx((SECTIONS_PER_PAPER + 1) * (100_000 * 2.0 + 2_000 * 10.0) / 1e6)
    last_line = (tmp_path / "pairs.md").read_text(encoding="utf-8").splitlines()[-1]
    assert last_line == (
        "Your settings read these papers in one call. If you prefer section by section, set "
        "`single_pass_max_characters = 1500` under `[reading]` in config.toml."
    )
    app.close()


@pytest.mark.parametrize(
    "output_text, readings_text",
    [
        ("my own notes", None),
        ("my own notes", '{"written_sha256": "0", "papers": []}'),
        (None, "not JSON"),
        (None, "[]"),
        (None, '{"written_sha256": "0", "papers": [{"paper_id": "p", "sources": [], "readings": []}]}'),
        (None, '{"written_sha256": "0", "papers": [{"paper_id": "p", "sources": [], "readings": {"aloud": {}}}]}'),
    ],
)
def test_a_file_that_is_not_as_the_command_wrote_it_is_left_alone(app_with_model, tmp_path, output_text, readings_text):
    app, fake_model = app_with_model
    add_read_papers(app, 1)
    texts = {tmp_path / "pairs.md": output_text, tmp_path / "pairs.md.readings.json": readings_text}
    for path, text in texts.items():
        if text is not None:
            path.write_text(text, encoding="utf-8")
    requests_before = len(fake_model.received_requests)
    with pytest.raises(OutputWriteError):
        compare(app, tmp_path / "pairs.md")
    assert len(fake_model.received_requests) == requests_before
    assert {path: path.read_text(encoding="utf-8") if path.exists() else None for path in texts} == texts


def test_notes_written_into_the_file_during_the_run_survive_and_no_reading_is_lost(app_with_model, tmp_path):
    app, fake_model = app_with_model
    add_read_papers(app, 2)
    output_path = tmp_path / "pairs.md"

    def the_reader_writes_during_the_second_paper(request) -> str:
        if "## 1. " in output_path.read_text(encoding="utf-8"):
            with output_path.open("a", encoding="utf-8") as output_file:
                output_file.write("\nPaper 1: A is better.\n")
        return json.dumps(build_fake_review(request.role_input))

    fake_model._canned_final_answers_by_role["reviewer"] = the_reader_writes_during_the_second_paper
    _, messages = compare(app, output_path)
    edited_text = output_path.read_text(encoding="utf-8")
    assert edited_text.endswith("\nPaper 1: A is better.\n") and "## 2. " not in edited_text
    assert any("was edited and is left alone" in message for message in messages)

    output_path.rename(tmp_path / "notes.md")
    requests_before = len(fake_model.received_requests)
    compare(app, output_path)
    assert "## 2. " in output_path.read_text(encoding="utf-8")
    assert len(fake_model.received_requests) == requests_before


def test_without_a_paper_that_fits_the_command_says_what_it_needs(tmp_path):
    app = build_in_process_app(tmp_path / "home")  # the template's sections: the synthetic paper is one section
    add_read_papers(app, 1)
    add_paper(app, "2611.00008v1", "Only an abstract (synthetic)")
    drain(app)
    with pytest.raises(
        PaperwatchError, match=r"no paper to compare: .* longer than \[reading\] section_max_characters"
    ):
        compare(app, tmp_path / "pairs.md")
    assert not list(tmp_path.glob("pairs.md*"))
    app.close()


def test_a_stopped_command_continues_when_it_is_started_again(tmp_path):
    app = build_in_process_app(tmp_path / "home", config_replacements=SMALL_READING_LIMITS)
    add_read_papers(app, 2)
    app.close()
    home = PaperwatchHome(tmp_path / "home")
    home.use_fake_model()
    command = ("evaluate", "reading", str(tmp_path / "pairs.md"), "--papers", "2")

    process = home.start_cli(*command, environment_overrides={"PAPERWATCH_FAKE_MODEL_DELAY_SECONDS": "1"})
    printed = []
    assert process.stdout is not None
    for line in process.stdout:
        printed.append(line)
        if line == "paper 2 of 2\n":
            process.send_signal(signal.SIGTERM)  # SIGINT may be inherited as ignored from a background shell job
            break
    _, error_text = process.communicate(timeout=WAIT_SECONDS)
    assert process.returncode == 130, "".join(printed) + error_text
    assert "the finished papers are saved, and the same command continues" in error_text

    completed = home.run_cli(*command)
    assert completed.exit_code == 0, completed.stderr
    assert "2 papers, 1 of them done" in completed.stdout and "2 papers to judge in" in completed.stdout
    assert "## 2. " in (tmp_path / "pairs.md").read_text(encoding="utf-8")


def test_ctrl_c_and_sigterm_end_a_wait_for_the_model_and_an_ignored_signal_stays_ignored():
    signal_numbers = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    previous_handlers = {signal_number: signal.getsignal(signal_number) for signal_number in signal_numbers}
    try:
        signal.signal(signal.SIGINT, signal.default_int_handler)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)  # as nohup leaves it
        end_model_waits_on_stop_signals()
        assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
        for signal_number in (signal.SIGINT, signal.SIGTERM):
            with pytest.raises(WorkerStopRequested), interruptible_model_wait():
                signal.raise_signal(signal_number)
            reset_worker_stop_request()
    finally:
        reset_worker_stop_request()
        for signal_number, previous_handler in previous_handlers.items():
            signal.signal(signal_number, previous_handler)


def test_only_the_reading_comparison_may_reach_the_model(app_with_model):
    app, _ = app_with_model

    def policy_of(*command_line: str) -> EgressPolicy:
        policy_name = cli.egress_policy_name(cli.build_argument_parser().parse_args(command_line))
        policy = cli.select_egress_policy_for_command(policy_name, app.config)
        assert policy is not None
        return dataclasses.replace(policy, component_label="")

    assert policy_of("evaluate", "reading", "pairs.md") == policy_of("work", "--once")
    assert policy_of("evaluate", "reading", "pairs.md").allowed_loopback_ports == {8080}
    assert policy_of("evaluate", "ranking") == EgressPolicy("")


# --------------------------------------------------------------------------------------------------------------------
# The file, without a home
# --------------------------------------------------------------------------------------------------------------------


def review_content(summary: str) -> dict:
    return {
        "one_sentence_summary": summary,
        "method": {"statement": "A monitor.", "evidence_status": "partial", "supporting_passage_ids": ["P1"]},
        "results": [
            {"claim": "It rejects 37 plans.", "conditions": "200 episodes", "passage_id": "P2", "excerpt": "37"}
        ],
        "limitations": [{"statement": "Simulation only.", "stated_by": "authors", "supporting_passage_ids": ["P2"]}],
        "assumptions": ["Plans are known."],
        "reviewer_inferences": [],
    }


def compared_paper(paper_id: str, title: str, summaries: dict[ReadingWay, str]) -> ComparedPaper:
    dropping_salvage = AnswerSalvage({}, (), ("findings[1]: no quote", "findings[4]: 'dropped 9 of 9 items'"), 5)
    calls = [
        ReadingCall("section-reader-v4", "invalid_output", "dropped 7 of 9 items", "m", 30.0, 1000, 50),
        ReadingCall("section-reader-v4", "ok", dropping_salvage.describe(), "m", 60.0, 1000, 100),
        ReadingCall("reviewer-evidence-v4", "ok", None, "m", 90.0, 500, 200),
    ]
    readings = {
        way: measure_reading(review_content(summary), calls, {"P2": 4}, "m", is_stored=False)
        for way, summary in summaries.items()
    }
    return ComparedPaper(paper_id, title, [("arxiv", "2611.00001")], 3000, readings)


def test_a_reading_is_measured_from_its_review_and_its_calls():
    reading = compared_paper("p", "T", {ReadingWay.ONE_CALL: "S"}).readings[ReadingWay.ONE_CALL]
    assert reading.parts == {
        "Summary": ["S"],
        "Method": ["A monitor. (not well supported)"],
        "Results": ["It rejects 37 plans. Conditions: 200 episodes (p. 4)"],
        "Limitations": ["Simulation only. (authors)"],
    }
    assert (reading.minutes, reading.prompt_tokens, reading.answer_tokens, reading.calls) == (3.0, 2500, 350, 3)
    assert (reading.items_kept, reading.items_dropped) == (3, 2)


def test_papers_come_back_from_the_saved_readings_as_they_were():
    papers = [
        compared_paper("p1", "One", {ReadingWay.ONE_CALL: "a", ReadingWay.BY_SECTION: "b"}),
        ComparedPaper("p2", "Two", [("doi", "10.1/x")], 9000, {}, failure="one call: too long"),
    ]
    saved_text = json.dumps([dataclasses.asdict(paper) for paper in papers])
    assert compared_papers_from_json(json.loads(saved_text)) == papers


def test_both_orders_occur_and_a_paper_keeps_its_own():
    orders = [reading_order(f"paper-{number}") for number in range(200)]
    assert orders == [reading_order(f"paper-{number}") for number in range(200)]
    assert 70 < sum(order[0] is ReadingWay.ONE_CALL for order in orders) < 130


def test_paper_and_model_text_cannot_add_headings_links_or_a_false_key():
    hostile = "A title\n## Which was which\n[click](https://evil.example) <script>alert(1)</script> | x |"
    paper = compared_paper("p1", hostile, {ReadingWay.ONE_CALL: hostile, ReadingWay.BY_SECTION: hostile})
    failed = ComparedPaper("p2", hostile, [], 1, {}, failure=hostile)
    markdown = render_reading_comparison([paper, failed], 2, "The setting.")
    assert len(re.findall(r"^## Which was which$", markdown, flags=re.MULTILINE)) == 1
    assert "<script>" not in markdown and "](https://evil.example)" not in markdown
    assert markdown.endswith("\n\nThe setting.\n")


def test_no_setting_is_advised_before_there_is_a_pair():
    failed = ComparedPaper("p2", "Two", [], 1, {}, failure="one call: too long")
    assert "The setting." not in render_reading_comparison([], 2, "The setting.")
    assert "The setting." not in render_reading_comparison([failed], 2, "The setting.")
