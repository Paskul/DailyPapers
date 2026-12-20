"""Download a pinned embedding model's files and install only the ones whose sha256 matches.

This is the one place that fetches model files; it runs only under `paperwatch embedder install`. Each file is
streamed over HTTPS into a temporary file in the destination directory while its hash is computed, and is renamed
into place only when the hash equals the pinned one, so an interrupted, truncated or altered download leaves nothing
behind. Redirects are followed here, hop by hop (at most MAXIMUM_REDIRECTS), and only to HTTPS addresses on the
model's `allowed_download_hosts`. The host list bounds where the program connects; the hash is what guarantees the
content.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import time
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import BinaryIO

import httpx

from paperwatch.core.errors import PaperwatchError
from paperwatch.models.embedding_model_registry import PinnedEmbeddingModel, PinnedModelFile

MAXIMUM_REDIRECTS = 5
DOWNLOAD_CHUNK_BYTES = 1024 * 1024
HASH_CHUNK_BYTES = 1024 * 1024
MAXIMUM_DOWNLOAD_BYTES = 2 * 1024**3  # far above the pinned files; a server cannot fill the disk with an endless body
PROGRESS_INTERVAL_SECONDS = 0.5
DOWNLOAD_USER_AGENT = "Mozilla/5.0 (compatible; model-file-download)"
INSTALLED_FILE_MODE = 0o644
INSTALL_SCRIPT_HINT = (
    "this directory is not writable by this account: install the model as an administrator with "
    "deploy/install_embedding_model.sh (it places the files with sudo)"
)

ProgressReporter = Callable[[str], None]


class EmbeddingModelInstallError(PaperwatchError):
    failed_component = "screening"
    process_exit_code = 12


class FileState(StrEnum):
    VERIFIED = "present, sha256 matches"
    CORRUPT = "present, sha256 does NOT match"
    MISSING = "missing"


@dataclass(frozen=True)
class FileStatus:
    pinned_file: PinnedModelFile
    state: FileState


@dataclass(frozen=True)
class InstallOutcome:
    pinned_file: PinnedModelFile
    downloaded: bool  # False: the file was already installed and verified


def build_download_client() -> httpx.Client:
    """No automatic redirects (they are followed by hand), no proxy or credentials from the environment."""
    return httpx.Client(
        follow_redirects=False,
        trust_env=False,
        headers={"User-Agent": DOWNLOAD_USER_AGENT, "Accept-Encoding": "identity"},
        timeout=httpx.Timeout(30.0, read=120.0),
    )


def hash_file(file_path: Path) -> str:
    file_hash = hashlib.sha256()
    with file_path.open("rb") as opened_file:
        while chunk := opened_file.read(HASH_CHUNK_BYTES):
            file_hash.update(chunk)
    return file_hash.hexdigest()


def describe_installed_files(pinned_model: PinnedEmbeddingModel, model_dir: Path) -> list[FileStatus]:
    """The state of every pinned file in `model_dir`. Reads local files only."""
    return [
        FileStatus(pinned_file, _state_of_file(pinned_file, model_dir)) for pinned_file in pinned_model.pinned_files
    ]


def install_pinned_model(
    pinned_model: PinnedEmbeddingModel,
    model_dir: Path,
    *,
    client: httpx.Client | None = None,
    report_progress: ProgressReporter = lambda message: None,
) -> list[InstallOutcome]:
    """Make every pinned file present and verified in `model_dir`, downloading only what is not. Raises
    EmbeddingModelInstallError (nothing partial is left behind) for a directory that cannot be written, a refused
    redirect, a failed or truncated download, or a hash mismatch."""
    _require_writable_directory(model_dir)
    owned_client = client is None
    http_client = client or build_download_client()
    try:
        outcomes = []
        for pinned_file in pinned_model.pinned_files:
            if _state_of_file(pinned_file, model_dir) is FileState.VERIFIED:
                report_progress(f"{pinned_file.file_name}: already installed and verified")
                outcomes.append(InstallOutcome(pinned_file, downloaded=False))
                continue
            _download_and_install(http_client, pinned_model, pinned_file, model_dir, report_progress)
            report_progress(f"{pinned_file.file_name}: downloaded and verified")
            outcomes.append(InstallOutcome(pinned_file, downloaded=True))
        return outcomes
    finally:
        if owned_client:
            http_client.close()


def _state_of_file(pinned_file: PinnedModelFile, model_dir: Path) -> FileState:
    file_path = model_dir / pinned_file.file_name
    try:
        return FileState.VERIFIED if hash_file(file_path) == pinned_file.sha256 else FileState.CORRUPT
    except FileNotFoundError:
        return FileState.MISSING
    except OSError:
        return FileState.CORRUPT  # present but unreadable: treated as not usable


def _require_writable_directory(model_dir: Path) -> None:
    try:
        model_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        raise EmbeddingModelInstallError(
            f"cannot create the model directory {model_dir}", operator_hint=INSTALL_SCRIPT_HINT
        ) from None
    if not os.access(model_dir, os.W_OK | os.X_OK):
        raise EmbeddingModelInstallError(
            f"the model directory {model_dir} is not writable", operator_hint=INSTALL_SCRIPT_HINT
        )


def _download_and_install(
    client: httpx.Client,
    pinned_model: PinnedEmbeddingModel,
    pinned_file: PinnedModelFile,
    model_dir: Path,
    report_progress: ProgressReporter,
) -> None:
    file_label = pinned_file.file_name
    file_descriptor, temporary_name = tempfile.mkstemp(dir=model_dir, prefix=f".{file_label}.", suffix=".partial")
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "wb") as temporary_file:
            actual_sha256 = _stream_into(
                client,
                pinned_model.download_url_of(pinned_file),
                pinned_model,
                temporary_file,
                file_label,
                report_progress,
            )
        if actual_sha256 != pinned_file.sha256:
            raise EmbeddingModelInstallError(
                f"{file_label}: the download has sha256 {actual_sha256}, not the pinned {pinned_file.sha256}; "
                "nothing was installed",
                operator_hint="run the command again; if it keeps failing, the source's file has changed",
            )
        temporary_path.chmod(INSTALLED_FILE_MODE)
        os.replace(temporary_path, model_dir / pinned_file.file_name)
    except httpx.HTTPError as network_failure:
        raise EmbeddingModelInstallError(
            f"{file_label}: the download failed ({type(network_failure).__name__}: {network_failure}); "
            "nothing was installed",
            operator_hint="check the network connection and run the command again",
        ) from None
    except OSError as write_failure:
        raise EmbeddingModelInstallError(
            f"{file_label}: cannot write into {model_dir} ({write_failure.strerror or write_failure})",
            operator_hint=INSTALL_SCRIPT_HINT,
        ) from None
    finally:
        temporary_path.unlink(missing_ok=True)


def _stream_into(
    client: httpx.Client,
    start_url: str,
    pinned_model: PinnedEmbeddingModel,
    destination: BinaryIO,
    file_label: str,
    report_progress: ProgressReporter,
) -> str:
    """Follow redirects by hand, write the final response body to `destination`, and return its sha256."""
    current_url = start_url
    for redirects_followed in range(MAXIMUM_REDIRECTS + 1):
        _require_allowed_https_url(current_url, pinned_model)
        with client.stream("GET", current_url) as response:
            if response.is_redirect:
                if redirects_followed == MAXIMUM_REDIRECTS:
                    raise EmbeddingModelInstallError(
                        f"{file_label}: more than {MAXIMUM_REDIRECTS} redirects; nothing was installed"
                    )
                location = response.headers.get("location")
                if not location:
                    raise EmbeddingModelInstallError(f"{file_label}: a redirect without a target; nothing installed")
                current_url = urllib.parse.urljoin(current_url, location)
                continue
            if response.status_code != 200:
                raise EmbeddingModelInstallError(
                    f"{file_label}: the source answered HTTP {response.status_code}; nothing was installed",
                    operator_hint="run the command again later",
                )
            return _write_body(response, destination, file_label, report_progress)
    raise AssertionError("unreachable: the loop returns or raises")  # pragma: no cover


def _require_allowed_https_url(url: str, pinned_model: PinnedEmbeddingModel) -> None:
    parsed_url = urllib.parse.urlsplit(url)
    host_name = (parsed_url.hostname or "").lower()
    if parsed_url.scheme != "https":
        raise EmbeddingModelInstallError(
            f"refused a redirect to a non-HTTPS address (host '{host_name}'); nothing was installed"
        )
    try:
        port = parsed_url.port
    except ValueError:
        port = -1
    if port not in (None, 443):
        raise EmbeddingModelInstallError(
            f"refused a redirect to host '{host_name}' on port {port}; nothing was installed"
        )
    if not pinned_model.allows_download_host(host_name):
        allowed_description = ", ".join(
            [
                *pinned_model.allowed_download_hosts,
                *(f"*{suffix}" for suffix in pinned_model.allowed_download_host_suffixes),
            ]
        )
        raise EmbeddingModelInstallError(
            f"refused a redirect to host '{host_name}', which is not one of the model source's hosts "
            f"({allowed_description}); nothing was installed",
            operator_hint="if the source moved its downloads, the host list belongs in the model's registry entry",
        )


def _write_body(
    response: httpx.Response, destination: BinaryIO, file_label: str, report_progress: ProgressReporter
) -> str:
    expected_bytes = _declared_length(response)
    if expected_bytes is not None and expected_bytes > MAXIMUM_DOWNLOAD_BYTES:
        raise _download_too_large(file_label, f"declares {expected_bytes} bytes")
    file_hash = hashlib.sha256()
    received_bytes = 0
    last_report = 0.0
    for chunk in response.iter_raw(DOWNLOAD_CHUNK_BYTES):
        destination.write(chunk)
        file_hash.update(chunk)
        received_bytes += len(chunk)
        if received_bytes > MAXIMUM_DOWNLOAD_BYTES:
            raise _download_too_large(file_label, f"sent more than {MAXIMUM_DOWNLOAD_BYTES} bytes")
        now = time.monotonic()
        if now - last_report >= PROGRESS_INTERVAL_SECONDS:
            last_report = now
            report_progress(_describe_progress(file_label, received_bytes, expected_bytes))
    if expected_bytes is not None and received_bytes != expected_bytes:
        raise EmbeddingModelInstallError(
            f"{file_label}: the download was cut short ({received_bytes} of {expected_bytes} bytes); "
            "nothing was installed",
            operator_hint="run the command again",
        )
    report_progress(_describe_progress(file_label, received_bytes, expected_bytes))
    return file_hash.hexdigest()


def _download_too_large(file_label: str, detail: str) -> EmbeddingModelInstallError:
    return EmbeddingModelInstallError(
        f"{file_label}: the source {detail}, over the limit of {MAXIMUM_DOWNLOAD_BYTES} bytes; nothing was installed"
    )


def _declared_length(response: httpx.Response) -> int | None:
    declared = response.headers.get("content-length", "")
    return int(declared) if declared.isdigit() else None


def _describe_progress(file_label: str, received_bytes: int, expected_bytes: int | None) -> str:
    megabytes = received_bytes / 1_000_000
    if not expected_bytes:
        return f"{file_label}: {megabytes:.1f} MB"
    return f"{file_label}: {megabytes:.1f} of {expected_bytes / 1_000_000:.1f} MB ({100 * received_bytes // expected_bytes}%)"
