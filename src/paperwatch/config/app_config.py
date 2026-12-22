"""AppConfig, the whole validated settings of one home directory, and load_app_config, which builds it once per
process.

Layout of a paperwatch home directory (relative paths in config.toml resolve against this directory):

    config.toml                       # Paths, models, limits, schedule
    topics.toml                       # Topics to import or apply; the database holds the topics in use
    state/paperwatch.sqlite3          # Catalog, jobs, reviews, report snapshots
    state/cache/                      # Source bytes and extracted passages
    state/run/<token>.lock            # One per live paperwatch process (tells a crashed step from a running one)
    state/logs/<command>.log          # Output of the commands `paperwatch run` starts
    output/papers/<id>/<revision>.md  # Stable, version-specific reading note
    output/daily/YYYY-MM-DD.md        # One report per reporting date

Unknown keys are rejected so a typo cannot silently fall back to a default.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from paperwatch.config.loading import build_settings_section, read_toml_file
from paperwatch.config.problems import InvalidSettings, SettingsProblems, suggestion_text
from paperwatch.config.removed_settings import retired_settings_in
from paperwatch.config.sections.access import AccessSettings
from paperwatch.config.sections.batch import BatchSettings
from paperwatch.config.sections.collection import CollectionSettings
from paperwatch.config.sections.collector import CollectorSettings
from paperwatch.config.sections.comparisons import ComparisonSettings
from paperwatch.config.sections.dashboard import DashboardSettings
from paperwatch.config.sections.discovery import DiscoverySettings
from paperwatch.config.sections.display import DisplaySettings
from paperwatch.config.sections.extractor import ExtractorSettings
from paperwatch.config.sections.model import (
    DEFAULT_MODEL_NAME,
    ModelSettings,
    PrivacySettings,
    SpendSettings,
    build_named_models,
    reject_api_key_in_settings,
)
from paperwatch.config.sections.paths import (
    CONFIG_FILE_NAME,
    DATABASE_FILE_NAME,
    INFERENCE_LOCK_FILE_NAME,
    LOGS_DIR_NAME,
    PROCESS_RUN_DIR_NAME,
    REPORT_PUBLICATION_LOCK_FILE_NAME,
    SCHEDULER_LOCK_FILE_NAME,
    PathSettings,
    resolve_against_home,
)
from paperwatch.config.sections.reading import ReadingSettings
from paperwatch.config.sections.references import ReferenceSettings
from paperwatch.config.sections.report import ReportSettings, resolve_report_timezone
from paperwatch.config.sections.roles import DEFAULT_ROLE_LIMITS, RoleLimits, build_role_limits
from paperwatch.config.sections.schedule import ScheduleSettings
from paperwatch.config.sections.screening import ScreeningSettings
from paperwatch.config.sections.triage import TriageSettings
from paperwatch.config.sections.worker import WorkerSettings
from paperwatch.config.validation import validate_cross_section_rules

KNOWN_SECTIONS = frozenset(
    {
        "paths",
        "model",
        "models",
        "privacy",
        "spend",
        "roles",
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
    }
)


@dataclass(frozen=True)
class AppConfig:
    home_dir: Path
    paths: PathSettings
    model: ModelSettings
    role_limits: dict[str, RoleLimits]
    worker: WorkerSettings
    report: ReportSettings
    schedule: ScheduleSettings
    collector: CollectorSettings
    collection: CollectionSettings
    screening: ScreeningSettings
    reading: ReadingSettings
    extractor: ExtractorSettings
    access: AccessSettings
    references: ReferenceSettings = field(default_factory=ReferenceSettings)
    comparisons: ComparisonSettings = field(default_factory=ComparisonSettings)
    discovery: DiscoverySettings = field(default_factory=DiscoverySettings)
    named_models: dict[str, ModelSettings] = field(default_factory=dict)  # [models.<name>]
    privacy: PrivacySettings = field(default_factory=PrivacySettings)
    spend: SpendSettings = field(default_factory=SpendSettings)
    display: DisplaySettings = field(default_factory=DisplaySettings)
    dashboard: DashboardSettings = field(default_factory=DashboardSettings)
    batch: BatchSettings = field(default_factory=BatchSettings)
    triage: TriageSettings = field(default_factory=TriageSettings)  # [screening.triage]
    retired_settings: tuple[str, ...] = ()  # lines of the file that no longer have an effect (removed_settings.py)

    @property
    def models_by_name(self) -> dict[str, ModelSettings]:
        """Every configured model: `default` is [model], the others are the [models.<name>] tables."""
        return {DEFAULT_MODEL_NAME: self.model, **self.named_models}

    @property
    def hosted_models_enabled(self) -> bool:
        return any(model_settings.is_hosted for model_settings in self.models_by_name.values())

    # ---- Derived paths --------------------------------------------------------------------------------------------
    @property
    def state_dir(self) -> Path:
        return resolve_against_home(self.home_dir, self.paths.state_dir)

    @property
    def output_dir(self) -> Path:
        return resolve_against_home(self.home_dir, self.paths.output_dir)

    @property
    def database_path(self) -> Path:
        return self.state_dir / DATABASE_FILE_NAME

    @property
    def source_cache_dir(self) -> Path:
        return self.state_dir / "cache"

    @property
    def collector_credentials_path(self) -> Path:
        return resolve_against_home(self.home_dir, self.collector.credentials_file)

    @property
    def local_sources_dir(self) -> Path:
        return resolve_against_home(self.home_dir, self.collection.local_sources_dir)

    @property
    def embedding_model_dir(self) -> Path:
        return resolve_against_home(self.home_dir, self.screening.embedding_model_dir)

    @property
    def inference_lock_path(self) -> Path:
        return self.state_dir / INFERENCE_LOCK_FILE_NAME

    @property
    def process_run_dir(self) -> Path:
        return self.state_dir / PROCESS_RUN_DIR_NAME

    @property
    def scheduler_logs_dir(self) -> Path:
        return self.state_dir / LOGS_DIR_NAME

    @property
    def scheduler_lock_path(self) -> Path:
        return self.state_dir / SCHEDULER_LOCK_FILE_NAME

    @property
    def paper_notes_dir(self) -> Path:
        return self.output_dir / "papers"

    @property
    def comparison_notes_dir(self) -> Path:
        return self.output_dir / "comparisons"

    @property
    def daily_reports_dir(self) -> Path:
        return self.output_dir / "daily"

    @property
    def report_publication_lock_path(self) -> Path:
        """One publication process at a time; a second `report` refuses instead of racing."""
        return self.state_dir / REPORT_PUBLICATION_LOCK_FILE_NAME

    @property
    def report_timezone(self) -> ZoneInfo:
        return ZoneInfo(self.report.timezone)


def load_app_config(home_dir: Path) -> AppConfig:
    """Read config.toml of `home_dir`, check every value, and return the settings. Topics are not settings: they
    live in the database (paperwatch.topics).

    Every unknown table or key and every invalid value of the file is found in one run and reported together."""
    home_dir = home_dir.expanduser().resolve()
    raw_config = read_toml_file(home_dir / CONFIG_FILE_NAME)
    problems = SettingsProblems()
    for unknown_name in sorted(set(raw_config) - KNOWN_SECTIONS):
        problems.add(
            f"unknown table or key `{unknown_name}` in {CONFIG_FILE_NAME}"
            f"{suggestion_text(unknown_name, KNOWN_SECTIONS)}; the tables are {', '.join(sorted(KNOWN_SECTIONS))}"
        )
    failed_sections: set[str] = set()

    def build[SectionT](section_name: str, step: Callable[[], SectionT], fallback: SectionT) -> SectionT:
        """The built section, or `fallback` (and a recorded problem) when its table is wrong."""
        built_section = problems.attempt(step, on_failure=None)
        if built_section is None:
            failed_sections.add(section_name)
            return fallback
        return built_section

    def table(section_name: str) -> Any:
        return raw_config.get(section_name, {})

    raw_screening, raw_triage = _split_triage_table(table("screening"))
    report_settings = build(
        "report",
        lambda: resolve_report_timezone(build_settings_section(ReportSettings, table("report"), "report")),
        ReportSettings(),
    )
    app_config = AppConfig(
        home_dir=home_dir,
        paths=build("paths", lambda: build_settings_section(PathSettings, table("paths"), "paths"), PathSettings()),
        model=build("model", lambda: _build_default_model(table("model")), ModelSettings()),
        role_limits=build("roles", lambda: build_role_limits(table("roles")), dict(DEFAULT_ROLE_LIMITS)),
        worker=build(
            "worker", lambda: build_settings_section(WorkerSettings, table("worker"), "worker"), WorkerSettings()
        ),
        report=report_settings,
        schedule=build(
            "schedule",
            lambda: build_settings_section(ScheduleSettings, table("schedule"), "schedule"),
            ScheduleSettings(),
        ),
        collector=build(
            "collector",
            lambda: build_settings_section(CollectorSettings, table("collector"), "collector"),
            CollectorSettings(),
        ),
        collection=build(
            "collection",
            lambda: build_settings_section(CollectionSettings, table("collection"), "collection"),
            CollectionSettings(),
        ),
        screening=build(
            "screening",
            lambda: build_settings_section(ScreeningSettings, raw_screening, "screening"),
            ScreeningSettings(),
        ),
        reading=build(
            "reading", lambda: build_settings_section(ReadingSettings, table("reading"), "reading"), ReadingSettings()
        ),
        extractor=build(
            "extractor",
            lambda: build_settings_section(ExtractorSettings, table("extractor"), "extractor"),
            ExtractorSettings(),
        ),
        access=build(
            "access", lambda: build_settings_section(AccessSettings, table("access"), "access"), AccessSettings()
        ),
        references=build(
            "references",
            lambda: build_settings_section(ReferenceSettings, table("references"), "references"),
            ReferenceSettings(),
        ),
        comparisons=build(
            "comparisons",
            lambda: build_settings_section(ComparisonSettings, table("comparisons"), "comparisons"),
            ComparisonSettings(),
        ),
        discovery=build(
            "discovery",
            lambda: build_settings_section(DiscoverySettings, table("discovery"), "discovery"),
            DiscoverySettings(),
        ),
        named_models=build("models", lambda: build_named_models(table("models")), {}),
        privacy=build(
            "privacy", lambda: build_settings_section(PrivacySettings, table("privacy"), "privacy"), PrivacySettings()
        ),
        spend=build("spend", lambda: build_settings_section(SpendSettings, table("spend"), "spend"), SpendSettings()),
        display=build(
            "display", lambda: build_settings_section(DisplaySettings, table("display"), "display"), DisplaySettings()
        ),
        dashboard=build(
            "dashboard",
            lambda: build_settings_section(DashboardSettings, table("dashboard"), "dashboard"),
            DashboardSettings(),
        ),
        batch=build("batch", lambda: build_settings_section(BatchSettings, table("batch"), "batch"), BatchSettings()),
        triage=build(
            "screening.triage",
            lambda: build_settings_section(TriageSettings, raw_triage, "screening.triage"),
            TriageSettings(),
        ),
        retired_settings=retired_settings_in(raw_config),
    )
    try:
        validate_cross_section_rules(app_config, unusable_sections=failed_sections)
    except InvalidSettings as invalid_settings:
        for problem in invalid_settings.problems:
            problems.add(problem.message, problem.operator_hint)
    problems.raise_if_any()
    return app_config


def _build_default_model(raw_model_section: Any) -> ModelSettings:
    reject_api_key_in_settings(raw_model_section, "model")
    return build_settings_section(ModelSettings, raw_model_section, "model")


def _split_triage_table(raw_screening: object) -> tuple[object, object]:
    """[screening] without its [screening.triage] sub-table, and that sub-table (empty when absent)."""
    if not isinstance(raw_screening, dict):
        return raw_screening, {}
    return {key: value for key, value in raw_screening.items() if key != "triage"}, raw_screening.get("triage", {})
