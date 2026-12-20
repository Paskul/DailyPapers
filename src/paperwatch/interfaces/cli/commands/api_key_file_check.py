"""`doctor`: each hosted model's api_key_file must be private to the account that reads it (a regular file it owns,
no group or world access). The backend refuses to read the key otherwise; doctor says so before a call fails."""

from __future__ import annotations

from paperwatch.app.context import AppContext
from paperwatch.config import DEFAULT_MODEL_NAME
from paperwatch.config.sections.paths import resolve_against_home
from paperwatch.core.errors import ConfigurationError
from paperwatch.interfaces.cli.commands.check_results import FAIL, PASS, CheckResult
from paperwatch.models.anthropic_backend import API_KEY_FILE_OWNER
from paperwatch.security.secret_file_check import require_private_secret_file

API_KEY_FILE_CHECK_NAME = "API key file"


def check_api_key_files(app: AppContext) -> list[CheckResult]:
    """One result per hosted model that reads its key from a file; none for a key from the environment."""
    results: list[CheckResult] = []
    for model_name, model_settings in app.config.models_by_name.items():
        if not model_settings.is_hosted or not model_settings.api_key_file:
            continue
        model_label = "model" if model_name == DEFAULT_MODEL_NAME else f"models.{model_name}"
        key_path = resolve_against_home(app.config.home_dir, model_settings.api_key_file)
        try:
            require_private_secret_file(
                key_path, what=f"[{model_label}] api_key_file", owner_account=API_KEY_FILE_OWNER
            )
        except ConfigurationError as problem:
            results.append(CheckResult(f"model:{model_name}", API_KEY_FILE_CHECK_NAME, FAIL, str(problem), problem))
            continue
        results.append(
            CheckResult(f"model:{model_name}", API_KEY_FILE_CHECK_NAME, PASS, f"{key_path} is private to this account")
        )
    return results
