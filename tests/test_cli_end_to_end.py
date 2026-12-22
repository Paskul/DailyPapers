"""End-to-end CLI check: run the recorded fixture through the CLI in a temporary directory, then repeat it with the
model endpoint unavailable. The CLI must report which component failed and preserve the input."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

from conftest import RECORDED_PAPER_FIXTURE, PaperwatchHome

from paperwatch.roles.reviewer import REVIEWER_PROMPT_VERSION


def test_recorded_paper_flows_through_cli_with_fake_model(initialized_home: PaperwatchHome) -> None:
    initialized_home.use_fake_model()
    initialized_home.add_example_topic()

    doctor_result = initialized_home.run_cli("doctor")
    assert doctor_result.exit_code == 0, doctor_result.stdout + doctor_result.stderr

    collect_result = initialized_home.run_cli("collect", "--fixture", str(RECORDED_PAPER_FIXTURE))
    assert collect_result.exit_code == 0, collect_result.stderr
    assert "1 new" in collect_result.stdout and "Promotion: 0 papers queued for review now" in collect_result.stdout
    assert "Promotion: 1 paper queued for review now" in initialized_home.rate_and_promote().stdout

    work_result = initialized_home.run_cli("work", "--once")
    assert work_result.exit_code == 0, work_result.stderr
    assert "completed review_paper" in work_result.stdout

    idle_work_result = initialized_home.run_cli("work", "--once")
    assert idle_work_result.exit_code == 0 and "no job is due" in idle_work_result.stdout

    report_date = initialized_home.make_todays_report_publishable_early()
    report_result = initialized_home.run_cli("report", "--date", report_date, "--early")
    assert report_result.exit_code == 0, report_result.stderr
    report_path = initialized_home.home_dir / "output" / "daily" / f"{report_date}.md"
    report_text = report_path.read_text()
    assert "Runtime Monitoring of Joint Multi\\-Robot Plans" not in report_text  # '-' is not escaped
    assert "Runtime Monitoring of Joint Multi-Robot Plans" in report_text
    [paper_row] = initialized_home.query("SELECT paper_id, status FROM papers")
    [review_row] = initialized_home.query("SELECT review_id, model_identity, prompt_version FROM reviews")
    assert paper_row["status"] == "complete"
    assert review_row["prompt_version"] == REVIEWER_PROMPT_VERSION
    note_path = (
        initialized_home.home_dir / "output" / "papers" / paper_row["paper_id"] / f"{review_row['review_id']}.md"
    )
    assert note_path.is_file()
    assert f"../papers/{paper_row['paper_id']}/{review_row['review_id']}.md" in report_text

    # Re-collecting the same paper must not create a second paper or a second reading.
    recollect_result = initialized_home.run_cli("collect", "--fixture", str(RECORDED_PAPER_FIXTURE))
    assert "0 new, 1 already known, 0 new readings of promoted papers queued" in recollect_result.stdout
    assert "Promotion: 0 papers queued for review now" in recollect_result.stdout
    assert len(initialized_home.query("SELECT * FROM jobs WHERE kind = 'review_paper'")) == 1

    # Re-running the report for the same date changes nothing.
    report_bytes_before = report_path.read_bytes()
    assert initialized_home.run_cli("report", "--date", report_date, "--early").exit_code == 0
    assert report_path.read_bytes() == report_bytes_before

    status_result = initialized_home.run_cli("status", "--all")
    assert status_result.exit_code == 0
    assert "complete 1" in status_result.stdout and "abstract_only 1" in status_result.stdout


def test_unavailable_model_endpoint_names_component_and_preserves_input(initialized_home: PaperwatchHome) -> None:
    initialized_home.use_fake_model()
    initialized_home.add_example_topic()
    assert initialized_home.run_cli("collect", "--fixture", str(RECORDED_PAPER_FIXTURE)).exit_code == 0
    assert initialized_home.rate_and_promote().exit_code == 0

    # The model goes away while a paper waits for its reading.
    initialized_home.replace_in_config('backend = "fake"', 'backend = "llama_cpp"')
    initialized_home.use_unreachable_model_endpoint()
    doctor_result = initialized_home.run_cli("doctor")
    assert doctor_result.exit_code == 3
    assert "FAIL  model:default  health" in doctor_result.stdout

    work_result = initialized_home.run_cli("work", "--once")
    assert work_result.exit_code == 3
    assert "FAILED [model]" in work_result.stderr
    assert "returned to the queue without using an attempt" in work_result.stderr
    assert "is preserved" in work_result.stderr

    [paper_row] = initialized_home.query("SELECT status, title, abstract FROM papers")
    [job_row] = initialized_home.query(
        "SELECT status, attempts, last_error_component FROM jobs WHERE kind = 'review_paper'"
    )
    assert paper_row["status"] == "queued" and paper_row["abstract"]
    assert (job_row["status"], job_row["attempts"], job_row["last_error_component"]) == ("queued", 0, "model")
    assert initialized_home.query("SELECT COUNT(*) FROM reviews")[0][0] == 0

    status_result = initialized_home.run_cli("status", "--all")
    assert "Model default: " in status_result.stdout and "PAUSED until" in status_result.stdout

    # The model went away just now, so the report must end its window now: an early report of today.
    report_date = initialized_home.make_todays_report_publishable_early()
    report_result = initialized_home.run_cli("report", "--date", report_date, "--early")
    assert report_result.exit_code == 0
    report_text = (initialized_home.home_dir / "output" / "daily" / f"{report_date}.md").read_text()
    assert (
        "Models: local model server 'default' unavailable" in report_text
    )  # an outage is distinguished from a quiet day

    # The preserved input completes once a model is available again.
    initialized_home.use_fake_model()
    recovered_work_result = initialized_home.run_cli("work", "--once")
    assert recovered_work_result.exit_code == 0, recovered_work_result.stderr
    assert initialized_home.query("SELECT status FROM papers")[0]["status"] == "complete"
    assert initialized_home.query("SELECT COUNT(*) FROM reviews")[0][0] == 1


def test_broken_config_names_config_component(initialized_home: PaperwatchHome) -> None:
    initialized_home.replace_in_config('"http://127.0.0.1:8080/v1"', '"https://api.example.com/v1"')
    status_result = initialized_home.run_cli("status", "--all")
    assert status_result.exit_code == 2
    assert "FAILED [config]" in status_result.stderr and "not a loopback address" in status_result.stderr


def test_missing_fixture_names_source_component(initialized_home: PaperwatchHome) -> None:
    collect_result = initialized_home.run_cli("collect", "--fixture", "/nonexistent/recorded.json")
    assert collect_result.exit_code == 7
    assert "FAILED [source]" in collect_result.stderr


# --------------------------------------------------------------------------------------------------------------------
# Start-up: each command's code is imported only when it runs
# --------------------------------------------------------------------------------------------------------------------

HEAVY_LIBRARIES = ("numpy", "jsonschema", "httpx", "onnxruntime", "tokenizers")


def test_building_the_parser_imports_no_heavy_library():
    """`paperwatch --help` (and any argument error) must not pay for numpy, jsonschema, httpx, and the rest."""
    probe = (
        "import sys, paperwatch.interfaces.cli.main as cli; cli.build_argument_parser(); "
        f"print(sorted(name for name in {HEAVY_LIBRARIES!r} if name in sys.modules))"
    )
    completed = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=60, check=False)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "[]"


def test_every_command_of_the_parser_has_a_runner_that_loads():
    from paperwatch.interfaces.cli import main as cli

    subcommand_actions = [
        action for action in cli.build_argument_parser()._actions if isinstance(action, argparse._SubParsersAction)
    ]
    parser_commands = set(subcommand_actions[0].choices)
    assert parser_commands == set(cli.COMMAND_RUNNER_LOCATIONS) | {"init", "dashboard", "monitor", "run", "demo"}
    for command_name in cli.COMMAND_RUNNER_LOCATIONS:
        assert callable(cli.load_command_runner(command_name))
    from paperwatch.interfaces.cli.commands.run_command import run_scheduler_command

    assert callable(run_scheduler_command)


def test_paperwatch_runs_numpy_with_one_blas_thread_unless_the_operator_chose_otherwise():
    probe = "import os, paperwatch, numpy; print(os.environ['OPENBLAS_NUM_THREADS'])"
    for preset, expected in ((None, "1"), ("4", "4")):
        environment = {key: value for key, value in os.environ.items() if key != "OPENBLAS_NUM_THREADS"}
        if preset is not None:
            environment["OPENBLAS_NUM_THREADS"] = preset
        completed = subprocess.run(
            [sys.executable, "-c", probe], env=environment, capture_output=True, text=True, timeout=60, check=False
        )
        assert completed.stdout.strip() == expected, completed.stderr
