"""`paperwatch embedder install [--model NAME]` and `paperwatch embedder status`.

`install` downloads the pinned model's files from the model's public source (a plain file request, nothing about the
user or the papers is sent), verifies every sha256, and installs them into the configured model directory.
`status` reads local files only. The command runs under its own egress policy (see paperwatch.security.egress_guard).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from paperwatch.app.context import AppContext
from paperwatch.config.sections.paths import resolve_against_home
from paperwatch.models.embedding_model_installer import (
    FileState,
    describe_installed_files,
    install_pinned_model,
)
from paperwatch.models.embedding_model_registry import PinnedEmbeddingModel, look_up_pinned_embedding_model


def run_embedder_command(app: AppContext, arguments: argparse.Namespace) -> int:
    requested_name = getattr(arguments, "model_name", None)
    pinned_model = look_up_pinned_embedding_model(requested_name or app.config.screening.embedding_model)
    model_dir = _model_directory(app, pinned_model, requested_name)
    if arguments.embedder_action == "status":
        return _print_status(pinned_model, model_dir)
    return _install(pinned_model, model_dir, app.config.home_dir)


def _model_directory(app: AppContext, pinned_model: PinnedEmbeddingModel, requested_name: str | None) -> Path:
    """The configured directory, unless `--model` names another model: that one gets its own directory next to it."""
    if requested_name is None or requested_name == app.config.screening.embedding_model:
        return app.config.embedding_model_dir
    return resolve_against_home(app.config.home_dir, f"models/{pinned_model.name}")


def _print_status(pinned_model: PinnedEmbeddingModel, model_dir: Path) -> int:
    print(f"embedding model {pinned_model.name} in {model_dir}")
    file_states = describe_installed_files(pinned_model, model_dir)
    for file_status in file_states:
        print(f"  {file_status.pinned_file.file_name}: {file_status.state}")
    if all(file_status.state is FileState.VERIFIED for file_status in file_states):
        return 0
    print("run `paperwatch embedder install` to download and verify the missing files")
    return 1


def _install(pinned_model: PinnedEmbeddingModel, model_dir: Path, home_dir: Path) -> int:
    def report_progress(message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    install_pinned_model(pinned_model, model_dir, report_progress=report_progress)  # failures reach main()
    print(f"embedding model {pinned_model.name} is installed and verified in {model_dir}")
    print(f"Next: paperwatch --home {home_dir} doctor")
    return 0
