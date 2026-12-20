"""Settings rules that span sections, and the order in which every check runs when settings are loaded."""

from __future__ import annotations

from collections.abc import Callable, Collection
from functools import partial
from typing import TYPE_CHECKING

from paperwatch.config.problems import SettingsProblems, reject_non_finite_numbers, suggestion_text
from paperwatch.config.sections.access import validate_access_settings
from paperwatch.config.sections.batch import validate_batch_settings
from paperwatch.config.sections.collection import validate_collection_settings
from paperwatch.config.sections.comparisons import validate_comparison_settings
from paperwatch.config.sections.dashboard import validate_dashboard_settings
from paperwatch.config.sections.discovery import validate_discovery_settings
from paperwatch.config.sections.display import validate_display_settings
from paperwatch.config.sections.extractor import validate_extractor_settings
from paperwatch.config.sections.model import DEFAULT_MODEL_NAME, validate_model_settings, validate_spend_settings
from paperwatch.config.sections.paths import validate_path_settings
from paperwatch.config.sections.reading import validate_reading_settings
from paperwatch.config.sections.references import validate_reference_settings
from paperwatch.config.sections.report import validate_report_settings
from paperwatch.config.sections.roles import validate_role_limits
from paperwatch.config.sections.schedule import validate_schedule_settings
from paperwatch.config.sections.screening import validate_screening_settings
from paperwatch.config.sections.triage import validate_triage_settings
from paperwatch.config.sections.worker import validate_worker_settings
from paperwatch.core.errors import ConfigurationError

if TYPE_CHECKING:
    from paperwatch.config.app_config import AppConfig


# The sections that are plain settings objects of AppConfig: every number in them must be finite.
FINITE_NUMBER_SECTIONS = (
    "paths",
    "model",
    "spend",
    "worker",
    "report",
    "schedule",
    "collector",
    "collection",
    "screening",
    "reading",
    "extractor",
    "access",
    "references",
    "comparisons",
    "discovery",
    "display",
    "dashboard",
    "batch",
)


def validate_cross_section_rules(app_config: AppConfig, *, unusable_sections: Collection[str] = ()) -> None:
    """Run every section's own checks, then the rules that span sections, and report every problem together.

    `unusable_sections` names the sections that could not be built (the loader has already recorded why): the checks
    that need one of them are skipped, so they cannot add noise to the real problem."""
    problems = SettingsProblems()
    for needed_sections, check in _checks_of(app_config):
        if set(needed_sections).isdisjoint(unusable_sections):
            problems.check(check)
    problems.raise_if_any()


def _checks_of(app_config: AppConfig) -> list[tuple[tuple[str, ...], Callable[[], None]]]:
    """Each check with the names of the sections it reads."""
    checks: list[tuple[tuple[str, ...], Callable[[], None]]] = [
        ((section_name,), partial(reject_non_finite_numbers, section_name, getattr(app_config, section_name)))
        for section_name in FINITE_NUMBER_SECTIONS
    ]
    checks.append((("screening.triage",), partial(reject_non_finite_numbers, "screening.triage", app_config.triage)))
    checks += [
        (("paths",), partial(validate_path_settings, app_config.paths, app_config.home_dir)),
        (
            ("model", "privacy"),
            partial(validate_model_settings, DEFAULT_MODEL_NAME, app_config.model, app_config.privacy),
        ),
    ]
    for model_name, model_settings in app_config.named_models.items():
        checks.append(
            (("models", "privacy"), partial(validate_model_settings, model_name, model_settings, app_config.privacy))
        )
    checks += [
        (("spend",), partial(validate_spend_settings, app_config.spend)),
        (("roles",), partial(validate_role_limits, app_config.role_limits)),
        (("roles", "model", "models"), partial(validate_roles_name_configured_models, app_config)),
        (("report",), partial(validate_report_settings, app_config.report)),
        (("schedule",), partial(validate_schedule_settings, app_config.schedule)),
        (("extractor",), partial(validate_extractor_settings, app_config.extractor)),
        (("collection",), partial(validate_collection_settings, app_config.collection)),
        (("discovery",), partial(validate_discovery_settings, app_config.discovery)),
        (("screening",), partial(validate_screening_settings, app_config.screening)),
        (("screening.triage",), partial(validate_triage_settings, app_config.triage)),
        (("reading",), partial(validate_reading_settings, app_config.reading)),
        (("references",), partial(validate_reference_settings, app_config.references)),
        (("comparisons",), partial(validate_comparison_settings, app_config.comparisons)),
        (("worker",), partial(validate_worker_settings, app_config.worker)),
        (("display",), partial(validate_display_settings, app_config.display)),
        (("dashboard",), partial(validate_dashboard_settings, app_config.dashboard)),
        (("batch",), partial(validate_batch_settings, app_config.batch)),
        (("access",), partial(validate_access_settings, app_config.access)),
    ]
    return checks


def validate_roles_name_configured_models(app_config: AppConfig) -> None:
    configured_model_names = app_config.models_by_name
    for role_name, limits in app_config.role_limits.items():
        if limits.model not in configured_model_names:
            raise ConfigurationError(
                f"[roles.{role_name}] model = '{limits.model}' names no configured model",
                operator_hint=f"configured models: {', '.join(sorted(configured_model_names))}"
                f"{suggestion_text(limits.model, configured_model_names)}; add a [models.{limits.model}] table or "
                "correct the name",
            )
