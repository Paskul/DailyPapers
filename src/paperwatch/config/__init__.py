"""Typed, validated settings: config.toml of a home directory, loaded into read-only objects.

`load_app_config` (config.app_config) builds `AppConfig` once per process. Each settings section lives in
config/sections/, the generic TOML loader in config/loading.py,
and the rules that span sections in config/validation.py. The names below are the package's public interface.
"""

from paperwatch.config.app_config import AppConfig, load_app_config
from paperwatch.config.sections.access import AccessSettings
from paperwatch.config.sections.batch import BatchSettings
from paperwatch.config.sections.collection import CollectionSettings
from paperwatch.config.sections.collector import CollectorSettings
from paperwatch.config.sections.comparisons import ComparisonSettings
from paperwatch.config.sections.discovery import DiscoverySettings
from paperwatch.config.sections.extractor import ExtractorSettings
from paperwatch.config.sections.model import (
    BACKEND_ANTHROPIC,
    BACKEND_FAKE,
    BACKEND_LLAMA_CPP,
    DEFAULT_MODEL_NAME,
    LOCAL_DEFAULT_CONTEXT_WINDOW_TOKENS,
    REFUSAL_FALLBACK_DEFAULT,
    REFUSAL_FALLBACK_OFF,
    SUPPORTED_MODEL_BACKENDS,
    ModelSettings,
    PrivacySettings,
    SpendSettings,
)
from paperwatch.config.sections.paths import (
    CONFIG_FILE_NAME,
    DATABASE_FILE_NAME,
    INFERENCE_LOCK_FILE_NAME,
    REPORT_PUBLICATION_LOCK_FILE_NAME,
    TOPICS_FILE_NAME,
    PathSettings,
)
from paperwatch.config.sections.reading import ReadingSettings
from paperwatch.config.sections.references import (
    MAXIMUM_REFERENCES_PER_LOOKUP_REQUEST,
    MAXIMUM_REFERENCES_PER_PAPER,
    ReferenceSettings,
)
from paperwatch.config.sections.report import ReportSettings
from paperwatch.config.sections.roles import (
    BATCH_AUTO,
    BATCH_NEVER,
    DEFAULT_ROLE_LIMITS,
    REASONING_EFFORT_SERVER_DEFAULT,
    RoleLimits,
    look_up_role_limits,
)
from paperwatch.config.sections.schedule import ScheduleSettings
from paperwatch.config.sections.screening import SUPPORTED_EMBEDDING_BACKENDS, ScreeningSettings
from paperwatch.config.sections.triage import TriageSettings
from paperwatch.config.sections.worker import WorkerSettings

__all__ = [
    "BACKEND_ANTHROPIC",
    "BACKEND_FAKE",
    "BACKEND_LLAMA_CPP",
    "BATCH_AUTO",
    "BATCH_NEVER",
    "CONFIG_FILE_NAME",
    "DATABASE_FILE_NAME",
    "DEFAULT_MODEL_NAME",
    "DEFAULT_ROLE_LIMITS",
    "INFERENCE_LOCK_FILE_NAME",
    "LOCAL_DEFAULT_CONTEXT_WINDOW_TOKENS",
    "MAXIMUM_REFERENCES_PER_LOOKUP_REQUEST",
    "MAXIMUM_REFERENCES_PER_PAPER",
    "REASONING_EFFORT_SERVER_DEFAULT",
    "REFUSAL_FALLBACK_DEFAULT",
    "REFUSAL_FALLBACK_OFF",
    "REPORT_PUBLICATION_LOCK_FILE_NAME",
    "SUPPORTED_EMBEDDING_BACKENDS",
    "SUPPORTED_MODEL_BACKENDS",
    "TOPICS_FILE_NAME",
    "AccessSettings",
    "AppConfig",
    "BatchSettings",
    "CollectionSettings",
    "CollectorSettings",
    "ComparisonSettings",
    "DiscoverySettings",
    "ExtractorSettings",
    "ModelSettings",
    "PathSettings",
    "PrivacySettings",
    "ReadingSettings",
    "ReferenceSettings",
    "ReportSettings",
    "RoleLimits",
    "ScheduleSettings",
    "ScreeningSettings",
    "SpendSettings",
    "TriageSettings",
    "WorkerSettings",
    "load_app_config",
    "look_up_role_limits",
]
