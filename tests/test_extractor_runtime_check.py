"""`paperwatch doctor` asks the container runtime whether it answers and has the extractor image, and says exactly
what is missing; it never pulls or builds anything."""

from __future__ import annotations

import textwrap
from types import SimpleNamespace
from typing import cast

from paperwatch.app.context import AppContext
from paperwatch.config import ExtractorSettings
from paperwatch.interfaces.cli.commands.doctor_command import _check_extractor
from paperwatch.pipeline.fulltext.sandboxed_extractor import check_extractor_runtime_answers_and_has_image

IMAGE = "ab" * 32


def write_runtime(directory, body: str):
    runtime_path = directory / "fake-runtime"
    runtime_path.write_text(f"#!/bin/sh\necho \"$@\" >> '{directory}/calls'\n{textwrap.dedent(body)}\n")
    runtime_path.chmod(0o755)
    return runtime_path


def calls_of(directory) -> list[str]:
    calls_file = directory / "calls"
    return calls_file.read_text().splitlines() if calls_file.exists() else []


def settings_for(runtime_path) -> ExtractorSettings:
    return ExtractorSettings(container_runtime=str(runtime_path), image=IMAGE)


def test_a_runtime_that_has_the_image_is_ready_and_only_inspects_it(tmp_path):
    runtime_path = write_runtime(tmp_path, "exit 0")
    readiness = check_extractor_runtime_answers_and_has_image(settings_for(runtime_path))
    assert readiness.ready
    assert calls_of(tmp_path) == [f"image inspect {IMAGE}"]  # nothing is pulled, built or run


def test_a_runtime_without_the_image_is_reported_as_missing_the_image(tmp_path):
    runtime_path = write_runtime(tmp_path, "echo 'Error: no such image' >&2; exit 1")
    readiness = check_extractor_runtime_answers_and_has_image(settings_for(runtime_path))
    assert not readiness.ready and "has no image" in readiness.detail
    assert readiness.hint is not None and "build_extractor_image.sh" in readiness.hint


def test_a_runtime_whose_service_is_down_is_reported_as_not_answering_with_its_message(tmp_path):
    runtime_path = write_runtime(tmp_path, "echo 'Cannot connect to the daemon' >&2; exit 125")
    readiness = check_extractor_runtime_answers_and_has_image(settings_for(runtime_path))
    assert not readiness.ready and "did not answer" in readiness.detail and "Cannot connect" in readiness.detail


def test_a_runtime_that_hangs_is_reported_after_the_timeout(tmp_path):
    runtime_path = write_runtime(tmp_path, "sleep 5")
    readiness = check_extractor_runtime_answers_and_has_image(settings_for(runtime_path), timeout_seconds=0.3)
    assert not readiness.ready and "did not answer within 0.3 s" in readiness.detail


def test_doctor_warns_when_the_configured_runtime_lacks_the_image(tmp_path):
    runtime_path = write_runtime(tmp_path, "echo 'no such object' >&2; exit 1")
    application = SimpleNamespace(config=SimpleNamespace(extractor=settings_for(runtime_path)))
    [result] = _check_extractor(cast(AppContext, application))
    assert result.verdict == "WARN" and "has no image" in result.detail


def test_doctor_may_start_only_the_configured_container_runtime():
    from paperwatch.interfaces.cli.main import select_egress_policy_for_command

    application_config = SimpleNamespace(
        extractor=ExtractorSettings(container_runtime="podman", image=IMAGE), models_by_name={}
    )
    doctor_policy = select_egress_policy_for_command("doctor", application_config)  # type: ignore[arg-type]
    assert doctor_policy is not None
    assert doctor_policy.refusal_reason_for_program("podman") is None
    assert doctor_policy.refusal_reason_for_program("/bin/sh") is not None
    work_policy = select_egress_policy_for_command("work", application_config)  # type: ignore[arg-type]
    assert work_policy is not None and work_policy.refusal_reason_for_program("podman") is not None
