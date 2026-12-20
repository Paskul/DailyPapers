"""On GitHub Actions the test run names every failed test in an annotation (conftest.py), because GitHub shows a
run's annotations to everyone and its log only to signed-in accounts."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from conftest import MAXIMUM_FAILURE_ANNOTATIONS, failure_annotations, github_error_annotation

TESTS_DIR = Path(__file__).resolve().parent


def test_an_annotation_escapes_what_would_end_a_field_or_start_a_second_command():
    annotation = github_error_annotation("tests/test_a.py::test_b", "first: line\r\n::warning::100%, done", "a,b.py", 7)
    assert annotation == (
        "::error file=a%2Cb.py,line=7,title=tests/test_a.py%3A%3Atest_b::first: line%0D%0A::warning::100%25, done"
    )
    assert "\n" not in annotation
    assert github_error_annotation("only a title", "text") == "::error title=only a title::text"


def test_a_long_message_keeps_its_start_and_its_end():
    annotation = github_error_annotation("title", "start " + "x" * 10_000 + " end")
    assert len(annotation) < 4200 and "::start xxx" in annotation and annotation.endswith("xxx end")
    assert "%0A[...]%0A" in annotation


def failed_report(index: int) -> Any:
    crash = SimpleNamespace(path="/somewhere/else/library.py", lineno=3, message=f"AssertionError: number {index}")
    return SimpleNamespace(
        nodeid=f"tests/test_many.py::test_{index}",
        longrepr=SimpleNamespace(reprcrash=crash),
        location=("tests/test_many.py", 10 * index, f"test_{index}"),
    )


def test_past_the_number_github_keeps_the_last_annotation_names_the_remaining_tests():
    few = failure_annotations([failed_report(index) for index in range(MAXIMUM_FAILURE_ANNOTATIONS)])
    assert len(few) == MAXIMUM_FAILURE_ANNOTATIONS
    # Raised outside the repository: the annotation points at the test itself (line numbers start at 1).
    assert (
        few[2]
        == "::error file=tests/test_many.py,line=21,title=tests/test_many.py%3A%3Atest_2::AssertionError: number 2"
    )

    many = failure_annotations([failed_report(index) for index in range(MAXIMUM_FAILURE_ANNOTATIONS + 3)])
    assert len(many) == MAXIMUM_FAILURE_ANNOTATIONS
    assert many[-1].startswith("::error title=4 more failed tests::tests/test_many.py::test_9%0A")
    assert many[-1].endswith("tests/test_many.py::test_12")
    assert failure_annotations([]) == []


def test_a_failed_test_is_annotated_on_github_actions_and_nowhere_else(tmp_path):
    (tmp_path / "test_sample.py").write_text(
        "def test_passes():\n    assert True\n\n\ndef test_fails():\n    assert 1 == 2, 'first line\\nsecond: line'\n"
    )
    environment = {name: value for name, value in os.environ.items() if name != "GITHUB_ACTIONS"}
    environment["PYTHONPATH"] = os.pathsep.join([str(TESTS_DIR), environment.get("PYTHONPATH", "")]).rstrip(os.pathsep)

    def run_the_sample(**extra_environment: str) -> str:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-p",
                "conftest",
                "-p",
                "no:cacheprovider",
                "--rootdir",
                str(tmp_path),
                "-q",
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
            cwd=tmp_path,
            env={**environment, **extra_environment},
        )
        assert completed.returncode == 1, completed.stdout + completed.stderr
        return completed.stdout

    on_github = run_the_sample(GITHUB_ACTIONS="true")
    assert (
        "::error file=test_sample.py,line=5,title=test_sample.py%3A%3Atest_fails::"  # the test: it is not in this
        "AssertionError: first line%0A  second: line%0Aassert 1 == 2"  # repository, where the raising line is named
    ) in on_github
    assert on_github.count("::error") == 1
    assert "::error" not in run_the_sample()
