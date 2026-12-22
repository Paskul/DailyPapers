"""Everything a command needs, loaded once: validated config, an open database, and the model registry.

This module is also where the whole configuration is cut into the narrow inputs the lower packages take: each
`*_settings` function below builds one of them from `AppConfig`, so a stage never sees a section it does not use.
It is the one place that turns model settings into backends (`build_model_registry`).
"""

from __future__ import annotations

import dataclasses
import os
import sqlite3
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

from paperwatch.app.model_endpoint_policy import refuse_model_addresses_at_paper_provider_hosts
from paperwatch.app.scheduler.supervisor import SupervisorSettings
from paperwatch.config import (
    BACKEND_ANTHROPIC,
    BACKEND_FAKE,
    DEFAULT_MODEL_NAME,
    LOCAL_DEFAULT_CONTEXT_WINDOW_TOKENS,
    REASONING_EFFORT_SERVER_DEFAULT,
    AppConfig,
    ModelSettings,
    load_app_config,
)
from paperwatch.config.sections.paths import resolve_against_home
from paperwatch.core.clock import utc_now
from paperwatch.core.errors import ConfigurationError
from paperwatch.core.topic_records import ActiveTopic
from paperwatch.models.fake_client import FAKE_CAPABILITIES
from paperwatch.models.llama_cpp_backend import LlamaCppBackend
from paperwatch.models.registry import ModelRegistry, RegisteredModel
from paperwatch.models.text_embedders import configured_embedder_identity
from paperwatch.models.types import ModelBackend, ModelCapabilities
from paperwatch.pipeline.comparisons.comparison_queue import ComparisonQueueSettings
from paperwatch.pipeline.fulltext.paper_text import ExtractedTextSettings
from paperwatch.pipeline.fulltext.source_text import SourceTextSettings
from paperwatch.pipeline.reading.reading_plan import ReadingCapacity, passage_characters_that_fit
from paperwatch.providers.provider_gateway import ProviderGatewaySettings
from paperwatch.roles.base import WRITER_ROLE_NAME, ModelCallSettings, resolve_reasoning_effort
from paperwatch.roles.batch_route import BatchCallSettings
from paperwatch.roles.fake_answers import build_fake_model_client
from paperwatch.roles.healthcheck import HEALTHCHECK_EXPECTED_FINAL_ANSWER, HEALTHCHECK_ROLE
from paperwatch.storage.database import open_initialized_database
from paperwatch.storage.process_liveness import claim_process_token
from paperwatch.topics.active_topics import load_active_topics
from paperwatch.topics.topic_operations import pause_expired_topics

# Testing aid for the fake backend only: makes every fake answer take this long, so tests can kill or race workers
# in the middle of a "model call". Ignored by the real backends.
FAKE_MODEL_DELAY_ENVIRONMENT_VARIABLE = "PAPERWATCH_FAKE_MODEL_DELAY_SECONDS"
READING_ROLE_NAMES = ("section_reader", "reviewer")


def build_model_backend(model_name: str, model_settings: ModelSettings, home_dir: Path) -> ModelBackend:
    """The backend one model's settings name: a local llama.cpp server, the Anthropic API, or the offline fake."""
    model_label = "model" if model_name == DEFAULT_MODEL_NAME else f"models.{model_name}"
    if model_settings.backend == BACKEND_FAKE:
        context_window_tokens = model_settings.context_window_tokens or LOCAL_DEFAULT_CONTEXT_WINDOW_TOKENS
        return build_fake_model_client(
            {HEALTHCHECK_ROLE.role_name: HEALTHCHECK_EXPECTED_FINAL_ANSWER},
            response_delay_seconds=float(os.environ.get(FAKE_MODEL_DELAY_ENVIRONMENT_VARIABLE, "0")),
            capabilities=ModelCapabilities(
                context_window_tokens=context_window_tokens,
                max_output_tokens=model_settings.max_output_tokens or context_window_tokens,
                max_concurrent_requests=1,
                reasoning_levels=FAKE_CAPABILITIES.reasoning_levels,
                hosted=False,
            ),
        )
    if model_settings.backend == BACKEND_ANTHROPIC:
        from paperwatch.models.anthropic_backend import AnthropicBackend  # the SDK is an optional extra

        return AnthropicBackend(
            model_settings,
            model_label=model_label,
            api_key_file=(
                resolve_against_home(home_dir, model_settings.api_key_file) if model_settings.api_key_file else None
            ),
        )
    return LlamaCppBackend(model_settings)


def build_model_registry(app_config: AppConfig, *, replacement_backend: ModelBackend | None = None) -> ModelRegistry:
    """Every configured model with its backend, and which model runs which role. `replacement_backend` stands in
    for every model (tests and the offline slice: nothing then reaches a real model). Checks that each role fits
    its model: its output limit and its explicit reasoning effort."""
    registered_models = {
        model_name: RegisteredModel(
            model_name,
            model_settings,
            replacement_backend or build_model_backend(model_name, model_settings, app_config.home_dir),
        )
        for model_name, model_settings in app_config.models_by_name.items()
    }
    model_registry = ModelRegistry(
        registered_models, {role_name: limits.model for role_name, limits in app_config.role_limits.items()}
    )
    for role_name, role_limits in app_config.role_limits.items():
        model = model_registry.model_for_role(role_name)
        capabilities = model.backend.capabilities()
        if role_limits.max_output_tokens > capabilities.max_output_tokens:
            raise ConfigurationError(
                f"[roles.{role_name}] max_output_tokens = {role_limits.max_output_tokens} exceeds the output limit "
                f"{capabilities.max_output_tokens} of model '{model.name}'"
            )
        effort = resolve_reasoning_effort(model, role_limits)
        if (
            capabilities.hosted
            and capabilities.reasoning_levels
            and effort
            not in (
                *capabilities.reasoning_levels,
                REASONING_EFFORT_SERVER_DEFAULT,
            )
        ):
            raise ConfigurationError(
                f"role '{role_name}' would run model '{model.name}' at effort '{effort}', which it does not accept",
                operator_hint=f"use one of {', '.join(capabilities.reasoning_levels)} in the model's `effort` or "
                f"[roles.{role_name}] reasoning_effort",
            )
    return model_registry


def model_call_settings(app_config: AppConfig) -> ModelCallSettings:
    return ModelCallSettings(
        role_limits=app_config.role_limits,
        inference_lock_path=app_config.inference_lock_path,
        spend=app_config.spend,
        report_timezone_name=app_config.report.timezone,
        batch_calls=batch_call_settings(app_config),
        process_run_dir=app_config.process_run_dir,
    )


def batch_call_settings(app_config: AppConfig) -> BatchCallSettings:
    return BatchCallSettings(
        typical_duration=timedelta(minutes=app_config.batch.typical_duration_minutes),
        report_publish_time=app_config.report.publish_time,
        report_timezone_name=app_config.report.timezone,
    )


def reading_capacity(app_config: AppConfig, model_registry: ModelRegistry) -> ReadingCapacity:
    """How much of a paper the section reader's and the reviewer's models can take in one call."""
    section_reader_characters, reviewer_characters = (
        passage_characters_that_fit(
            model_registry.model_for_role(role_name).backend.capabilities().context_window_tokens,
            app_config.role_limits[role_name].max_output_tokens,
        )
        for role_name in READING_ROLE_NAMES
    )
    single_pass_max_characters = app_config.reading.single_pass_max_characters
    if single_pass_max_characters == 0 and not model_registry.model_for_role("reviewer").is_hosted:
        # A local model reads a long prompt slowly and less reliably: without an explicit limit it keeps the
        # one-section rule (a text longer than one section is read in sections).
        single_pass_max_characters = app_config.reading.section_max_characters
    return ReadingCapacity(
        section_reader_characters=section_reader_characters,
        reviewer_characters=reviewer_characters,
        single_pass_max_characters=single_pass_max_characters,
    )


def comparison_queue_settings(app_config: AppConfig, topics: tuple[ActiveTopic, ...]) -> ComparisonQueueSettings:
    return ComparisonQueueSettings(
        comparisons=app_config.comparisons,
        topics=topics,
        embedder_identity=configured_embedder_identity(app_config.screening),
        max_attempts_per_job=app_config.worker.max_attempts_per_job,
        minimum_reading_priority=app_config.report.minimum_reading_priority,
        report_timezone=app_config.report_timezone,
    )


def extracted_text_settings(app_config: AppConfig) -> ExtractedTextSettings:
    return ExtractedTextSettings(
        source_cache_dir=app_config.source_cache_dir, extractor=app_config.extractor, reading=app_config.reading
    )


def source_text_settings(app_config: AppConfig) -> SourceTextSettings:
    return SourceTextSettings(
        source_cache_dir=app_config.source_cache_dir,
        local_sources_dir=app_config.local_sources_dir,
        extractor=app_config.extractor,
    )


def provider_gateway_settings(app_config: AppConfig, topics: tuple[ActiveTopic, ...]) -> ProviderGatewaySettings:
    return ProviderGatewaySettings(
        topics=topics,
        collector=app_config.collector,
        collector_credentials_path=app_config.collector_credentials_path,
        source_cache_dir=app_config.source_cache_dir,
    )


def writer_shares_a_local_model(app_config: AppConfig) -> bool:
    """Whether the report writer runs on a model of this machine. Such a model serves one request at a time, so the
    worker stops while the report is written. A hosted writer takes nothing from the worker, which then keeps
    working through the report."""
    writer_model_name = app_config.role_limits[WRITER_ROLE_NAME].model
    return not app_config.models_by_name[writer_model_name].is_hosted


def supervisor_settings(app_config: AppConfig, *, dashboard_arguments: tuple[str, ...] | None) -> SupervisorSettings:
    return SupervisorSettings(
        schedule=app_config.schedule,
        report=app_config.report,
        pause_worker_for_report=writer_shares_a_local_model(app_config),
        dashboard_arguments=dashboard_arguments,
        logs_dir=app_config.scheduler_logs_dir,
        lock_path=app_config.scheduler_lock_path,
    )


@dataclass
class AppContext:
    config: AppConfig
    connection: sqlite3.Connection
    model_registry: ModelRegistry
    sends_model_calls_directly: bool = False  # `work --now`: no call waits for a batch
    pause_before_call_seconds: float = 0.0  # `evaluate reading`: a worker that waits for the model goes first

    @classmethod
    def load(cls, home_dir: Path, *, model_backend: ModelBackend | None = None) -> AppContext:
        """`model_backend`, when given, stands in for every configured model (tests and the offline slice)."""
        app_config = load_app_config(home_dir)
        refuse_model_addresses_at_paper_provider_hosts(app_config)
        model_registry = build_model_registry(app_config, replacement_backend=model_backend)
        connection = open_initialized_database(app_config.database_path)
        claim_process_token(app_config.process_run_dir)  # held until the process ends: the activity log's liveness
        return cls(config=app_config, connection=connection, model_registry=model_registry)

    @property
    def model_backend(self) -> ModelBackend:
        """The default model's backend."""
        return self.model_registry.default_model.backend

    @model_backend.setter
    def model_backend(self, replacement_backend: ModelBackend) -> None:
        """Let every configured model answer with `replacement_backend` (tests)."""
        self.model_registry = build_model_registry(self.config, replacement_backend=replacement_backend)

    def load_active_topics(self, *, pause_expired: bool = False) -> tuple[ActiveTopic, ...]:
        """The active topics as stored right now. Call once per run or job: topics change between runs.
        `pause_expired` (collect, work, report; outside any transaction) first pauses topics past their expiry date."""
        if pause_expired:
            pause_expired_topics(self.connection, utc_now().date())
        return load_active_topics(self.connection)

    @property
    def model_call_settings(self) -> ModelCallSettings:
        settings = dataclasses.replace(
            model_call_settings(self.config), pause_before_call_seconds=self.pause_before_call_seconds
        )
        if self.sends_model_calls_directly and settings.batch_calls is not None:
            return dataclasses.replace(settings, batch_calls=dataclasses.replace(settings.batch_calls, allowed=False))
        return settings

    def close(self) -> None:
        self.connection.close()
