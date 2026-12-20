"""Run the pinned PDF/XML text extractor in a container (rootless Podman, or Docker) and return its text.

The container gets exactly what the plan allows and nothing more:
  * the digest-pinned image only (`--pull=never`: never downloaded at run time; build it once with
    deploy/build_extractor_image.sh),
  * no network (`--network=none`), a read-only root filesystem, no capabilities, no privilege escalation,
  * ONE read-only input: a cached source file (named by internal ids, see paperwatch.storage.source_cache),
  * bounded scratch space (tmpfs), memory, CPU, process count, and wall-clock time,
  * no environment from the host, no home directory, no database, no model socket, no keys,
  * a non-root user: rootless Podman maps the container's root to this account; Docker runs the container as this
    account's user and group ids (never root), because its daemon's root would be the host's root.
Docker lacks two Podman options: `--no-hosts` (Docker's generated /etc/hosts names only the container itself, and
there is no network anyway) and the runtime-side `--timeout` (the wall-clock limit below still kills the container).
The image's fixed entrypoint writes plain text to stdout (PDF pages separated by form feeds). Output is bounded too.
A timeout kills the container and is charged to that one source file; the next file extracts normally.
When the container cannot run at all (the runtime cannot be started, or it exits with one of its own failure codes,
125 to 127: its daemon is down, the image is missing or its id is wrong) the error is `ExtractorUnavailable`: a
problem of the setup, not of the file, which the caller keeps for a later run.
"""

from __future__ import annotations

import math
import os
import secrets
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from paperwatch.config import ExtractorSettings
from paperwatch.core.errors import ExtractionError, ExtractionTimedOut, ExtractorUnavailable
from paperwatch.storage.source_cache import require_cached_source_file

CONTAINER_INPUT_PATH = "/input/source"
CONTAINER_NAME_PREFIX = "paperwatch-extract-"
CONTAINER_PROCESS_LIMIT = 64
MAXIMUM_STDERR_BYTES = 16_384
CONTAINER_REMOVAL_TIMEOUT_SECONDS = 30
BYTES_PER_MEGABYTE = 1024 * 1024
IMAGE_INSPECTION_TIMEOUT_SECONDS = 10.0
MAXIMUM_RUNTIME_ERROR_CHARACTERS = 200
# The only host variables the container runtime itself needs to find its rootless storage. Never passed into the
# container (podman passes no host environment unless asked), and never containing provider keys.
RUNTIME_ENVIRONMENT_VARIABLES = (
    "PATH",
    "HOME",
    "XDG_RUNTIME_DIR",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "LANG",
    "DOCKER_HOST",
    "DOCKER_CONFIG",
    "DOCKER_CONTEXT",
)
DOCKER_RUNTIME_NAME = "docker"
# Exit codes with which `podman run` and `docker run` report their own failure before the extractor ran: 125 the
# runtime itself failed (daemon down, image not known), 126 the entrypoint could not be invoked, 127 it was not found.
CONTAINER_RUNTIME_FAILURE_EXIT_CODES = frozenset({125, 126, 127})
UNPRIVILEGED_USER_ID = 65534  # "nobody", for Docker when paperwatch itself runs as root


@dataclass(frozen=True)
class ExtractorReadiness:
    """Whether source files can be extracted now, and what to tell the operator if not."""

    ready: bool
    detail: str
    hint: str | None = None


def describe_extractor_readiness(extractor_settings: ExtractorSettings) -> ExtractorReadiness:
    """Checks the image setting and that the container runtime is installed; starts nothing."""
    runtime_name = extractor_settings.container_runtime
    without_runtime = (
        "papers are read from their abstracts until it is set up (PDF and XML files are parsed only in the sandbox)"
    )
    if shutil.which(runtime_name) is None:
        return ExtractorReadiness(
            False,
            f"no container runtime '{runtime_name}' on this machine: source files are skipped and {without_runtime}",
            hint=(
                'install Podman (or Docker, with [extractor] container_runtime = "docker"), then build the image with '
                'deploy/build_extractor_image.sh and put the image = "..." line it prints into the [extractor] table of '
                'config.toml, or run ./setup.sh, which does both (README.md, section "Full text")'
            ),
        )
    if not extractor_settings.image:
        return ExtractorReadiness(
            False,
            f"{runtime_name} is installed but [extractor] image is not set: {without_runtime}",
            hint=(
                'build the image with deploy/build_extractor_image.sh and put the image = "..." line it prints into the '
                '[extractor] table of config.toml, or run ./setup.sh, which does both (README.md, section "Full text")'
            ),
        )
    return ExtractorReadiness(True, f"{runtime_name} with image {extractor_settings.image[:19]}…")


def check_extractor_runtime_answers_and_has_image(
    extractor_settings: ExtractorSettings, *, timeout_seconds: float = IMAGE_INSPECTION_TIMEOUT_SECONDS
) -> ExtractorReadiness:
    """Asks the configured container runtime `<runtime> image inspect <image>` (no shell, short timeout) and says
    exactly what is missing: the runtime does not start or does not answer, or it has no such image. Starts no
    container, and never pulls or builds anything. Call it only for settings that `describe_extractor_readiness`
    accepted."""
    runtime_name = extractor_settings.container_runtime
    setup_check = describe_extractor_setup_check(extractor_settings)
    try:
        inspection = subprocess.run(  # noqa: S603  # fixed program and arguments, no shell
            [runtime_name, "image", "inspect", extractor_settings.image],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=timeout_seconds,
            env=_runtime_environment(),
            close_fds=True,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return ExtractorReadiness(
            False, f"{runtime_name} did not answer within {timeout_seconds:g} s (is its service running?)", setup_check
        )
    except OSError as launch_error:
        return ExtractorReadiness(False, f"cannot start '{runtime_name}': {launch_error}", setup_check)
    if inspection.returncode == 0:
        return ExtractorReadiness(True, f"{runtime_name} answers and has image {extractor_settings.image[:19]}…")
    error_text = " ".join(inspection.stderr.decode("utf-8", "replace").split())[:MAXIMUM_RUNTIME_ERROR_CHARACTERS]
    if "no such" in error_text.lower() or "not found" in error_text.lower() or "unable to find" in error_text.lower():
        return ExtractorReadiness(
            False,
            f"{runtime_name} answers but has no image {extractor_settings.image[:19]}… "
            "(papers are read from their abstracts until the image exists)",
            (
                'build the image with deploy/build_extractor_image.sh and put the image = "..." line it prints into the '
                "[extractor] table of config.toml, or run ./setup.sh, which does both"
            ),
        )
    return ExtractorReadiness(
        False,
        f"{runtime_name} did not answer 'image inspect' (exit status {inspection.returncode}): "
        f"{error_text or 'no message'}",
        setup_check,
    )


def describe_extractor_setup_check(extractor_settings: ExtractorSettings) -> str:
    """How the operator checks that the extractor can run: the runtime works for this account and has the image."""
    runtime_name = extractor_settings.container_runtime
    return (
        f"check that '{runtime_name}' runs for this account and has the image "
        f"('{runtime_name} image inspect {extractor_settings.image}'; build it with deploy/build_extractor_image.sh), "
        "then run 'paperwatch doctor'"
    )


def is_docker_runtime(container_runtime: str) -> bool:
    return os.path.basename(container_runtime) == DOCKER_RUNTIME_NAME


@dataclass(frozen=True)
class ExtractedText:
    text: str
    extractor_image: str  # the digest-pinned image that produced it (recorded with the passages)
    duration_seconds: float


def build_extractor_container_command(
    extractor_settings: ExtractorSettings, input_file_path: Path, container_name: str
) -> list[str]:
    """The complete, fixed `podman run` (or `docker run`) command. Nothing in it comes from paper text."""
    if "," in str(input_file_path) or "=" in str(input_file_path):
        raise ExtractionError(f"cache path {input_file_path} contains ',' or '=', which a bind mount cannot express")
    memory_limit = f"{extractor_settings.memory_megabytes}m"
    if is_docker_runtime(extractor_settings.container_runtime):
        user_id = os.getuid() or UNPRIVILEGED_USER_ID
        group_id = os.getgid() if os.getuid() else UNPRIVILEGED_USER_ID
        runtime_specific_options = [f"--user={user_id}:{group_id}"]
    else:
        runtime_specific_options = [
            "--no-hosts",
            f"--timeout={math.ceil(extractor_settings.timeout_seconds)}",  # runtime-side kill as a second guard
        ]
    return [
        extractor_settings.container_runtime,
        "run",
        "--rm",
        f"--name={container_name}",
        "--pull=never",  # preinstalled image only; no downloads at run time
        "--network=none",  # no network at all
        "--read-only",  # read-only root filesystem
        "--cap-drop=all",
        "--security-opt=no-new-privileges",
        "--hostname=extractor",
        f"--memory={memory_limit}",
        f"--memory-swap={memory_limit}",
        f"--pids-limit={CONTAINER_PROCESS_LIMIT}",
        f"--cpus={extractor_settings.cpu_limit}",
        f"--tmpfs=/tmp:rw,size={extractor_settings.temporary_space_megabytes}m,mode=1777,nosuid,nodev,noexec",
        *runtime_specific_options,
        f"--mount=type=bind,source={input_file_path},target={CONTAINER_INPUT_PATH},readonly",
        extractor_settings.image,  # the image's fixed entrypoint reads /input/source
    ]


def extract_text_in_sandbox(
    source_cache_dir: Path, source_file_path: Path, extractor_settings: ExtractorSettings
) -> ExtractedText:
    if not extractor_settings.image:
        raise ExtractionError(
            "the text extractor image is not configured",
            operator_hint="run deploy/build_extractor_image.sh and set extractor.image in "
            "config.toml to the image id it prints",
        )
    input_file_path = require_cached_source_file(source_cache_dir, source_file_path)
    input_bytes = input_file_path.stat().st_size
    if input_bytes > extractor_settings.max_input_megabytes * BYTES_PER_MEGABYTE:
        raise ExtractionError(f"source file of {input_bytes} bytes exceeds extractor.max_input_megabytes")

    container_name = CONTAINER_NAME_PREFIX + secrets.token_hex(6)
    command = build_extractor_container_command(extractor_settings, input_file_path, container_name)
    started_monotonic = time.monotonic()
    try:
        extractor_process = subprocess.Popen(  # noqa: S603  # fixed program and arguments, no shell
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=_runtime_environment(),
            close_fds=True,
        )
    except OSError as launch_error:
        raise ExtractorUnavailable(
            f"cannot start the container runtime '{extractor_settings.container_runtime}': {launch_error}",
            operator_hint=describe_extractor_setup_check(extractor_settings),
        ) from None

    stdout_reader = BoundedStreamReader(
        extractor_process.stdout,
        extractor_settings.max_output_megabytes * BYTES_PER_MEGABYTE,
        on_overflow=extractor_process.kill,
    )
    stderr_reader = BoundedStreamReader(extractor_process.stderr, MAXIMUM_STDERR_BYTES, on_overflow=None)
    try:
        extractor_process.wait(timeout=extractor_settings.timeout_seconds)
    except subprocess.TimeoutExpired:
        _stop_container(extractor_process, extractor_settings.container_runtime, container_name)
        raise ExtractionTimedOut(
            f"extractor exceeded its {extractor_settings.timeout_seconds:g} s limit; the container was stopped"
        ) from None
    finally:
        stdout_reader.join()
        stderr_reader.join()

    if stdout_reader.overflowed:
        _stop_container(extractor_process, extractor_settings.container_runtime, container_name)
        raise ExtractionError(
            f"extractor output exceeds extractor.max_output_megabytes ({extractor_settings.max_output_megabytes} MB)"
        )
    if extractor_process.returncode != 0:
        error_text = stderr_reader.collected_bytes.decode("utf-8", errors="replace").strip()
        message = (
            f"extractor exited with status {extractor_process.returncode}: "
            f"{' '.join(error_text.split())[:300] or 'no error output'}"
        )
        if extractor_process.returncode in CONTAINER_RUNTIME_FAILURE_EXIT_CODES:
            raise ExtractorUnavailable(message, operator_hint=describe_extractor_setup_check(extractor_settings))
        raise ExtractionError(message)
    return ExtractedText(
        text=stdout_reader.collected_bytes.decode("utf-8", errors="replace"),
        extractor_image=extractor_settings.image,
        duration_seconds=time.monotonic() - started_monotonic,
    )


class BoundedStreamReader:
    """Drain a pipe on a background thread, keeping at most `maximum_bytes`; call `on_overflow` once if exceeded."""

    def __init__(self, stream: IO[bytes] | None, maximum_bytes: int, on_overflow: Callable[[], None] | None) -> None:
        self._stream = stream
        self._maximum_bytes = maximum_bytes
        self._on_overflow = on_overflow
        self._collected = bytearray()
        self.overflowed = False
        self._thread = threading.Thread(target=self._drain, daemon=True)
        self._thread.start()

    @property
    def collected_bytes(self) -> bytes:
        return bytes(self._collected)

    def join(self) -> None:
        self._thread.join(timeout=CONTAINER_REMOVAL_TIMEOUT_SECONDS)

    def _drain(self) -> None:
        if self._stream is None:
            return
        read_available_bytes = getattr(self._stream, "read1", self._stream.read)  # read1: return what is ready
        while chunk := read_available_bytes(65_536):
            if len(self._collected) + len(chunk) > self._maximum_bytes:
                self.overflowed = True
                if self._on_overflow is not None:
                    self._on_overflow()
                break
            self._collected.extend(chunk)
        self._stream.close()


def _stop_container(extractor_process: subprocess.Popen[bytes], container_runtime: str, container_name: str) -> None:
    """Kill the runtime client and make sure the container itself is gone (it could outlive its client)."""
    extractor_process.kill()
    extractor_process.wait()
    try:
        subprocess.run(  # noqa: S603  # fixed program and arguments, no shell
            [container_runtime, "rm", "--force", container_name],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=_runtime_environment(),
            timeout=CONTAINER_REMOVAL_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        pass  # --rm and --timeout inside the runtime remain as the fallback


def _runtime_environment() -> dict[str, str]:
    return {name: os.environ[name] for name in RUNTIME_ENVIRONMENT_VARIABLES if name in os.environ}
