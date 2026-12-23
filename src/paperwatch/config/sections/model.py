"""[model], [models.<name>], [privacy] and [spend]: the models paperwatch may use, and what hosted models may cost.

`[model]` is the default model, the one every role uses unless its `[roles.<name>] model` names another.
`[models.<name>]` tables add named models with the same keys. A hosted backend (the Anthropic API) sends the private
topic questions and paper text off this machine, so it is refused unless `[privacy] allow_hosted_models = true`, and
its calls stop at the `[spend]` limits.
"""

from __future__ import annotations

import ipaddress
import re
import urllib.parse
from dataclasses import dataclass
from functools import partial
from typing import Any

from paperwatch.config.loading import build_settings_section
from paperwatch.config.problems import (
    NOT_NEGATIVE,
    POSITIVE,
    SettingsProblems,
    reject_out_of_range_settings,
)
from paperwatch.core.errors import ConfigurationError

BACKEND_LLAMA_CPP = "llama_cpp"
BACKEND_ANTHROPIC = "anthropic"
BACKEND_FAKE = "fake"
SUPPORTED_MODEL_BACKENDS = (BACKEND_LLAMA_CPP, BACKEND_ANTHROPIC, BACKEND_FAKE)
HOSTED_MODEL_BACKENDS = frozenset({BACKEND_ANTHROPIC})
BATCH_CAPABLE_BACKENDS = (BACKEND_ANTHROPIC,)  # backends with a batch interface (`batch = true`)
DEFAULT_MODEL_NAME = "default"
ANTHROPIC_API_HOST = "api.anthropic.com"
DEFAULT_BASE_URL_BY_BACKEND = {
    BACKEND_LLAMA_CPP: "http://127.0.0.1:8080/v1",
    BACKEND_ANTHROPIC: f"https://{ANTHROPIC_API_HOST}",
    BACKEND_FAKE: "http://127.0.0.1:8080/v1",
}
# The context a local model gets unless model.context_window_tokens says otherwise. 81920 lets the writer's 15-paper
# prompt (about 32k tokens before passages), its 24k-token output and its repair fit with several passages per paper.
LOCAL_DEFAULT_CONTEXT_WINDOW_TOKENS = 81920
MODEL_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")  # used in lock file and service names
# The provider may answer a declined request with the model it recommends (not every model has such a fallback:
# paperwatch.models.anthropic_models.MODELS_WITHOUT_REFUSAL_FALLBACK).
REFUSAL_FALLBACK_DEFAULT = "default"
REFUSAL_FALLBACK_OFF = "off"
REFUSAL_FALLBACK_CHOICES = (REFUSAL_FALLBACK_DEFAULT, REFUSAL_FALLBACK_OFF)
# What an Anthropic API key looks like; such a value is never accepted inside config.toml.
API_KEY_VALUE_PATTERN = re.compile(r"sk-ant-[A-Za-z0-9_-]{8,}")


@dataclass(frozen=True)
class ModelSettings:
    """One model: the `[model]` table or a `[models.<name>]` table. Zero or empty values mean "the backend's own
    value" (its built-in table for a hosted model, LOCAL_DEFAULT_CONTEXT_WINDOW_TOKENS for a local one)."""

    backend: str = BACKEND_LLAMA_CPP  # "llama_cpp" (local server), "anthropic" (hosted API), "fake" (offline tests)
    base_url: str = ""  # empty: DEFAULT_BASE_URL_BY_BACKEND
    model_alias: str = "qwen-local"  # llama.cpp: the alias the server serves
    model: str = ""  # anthropic: the model id, e.g. "claude-opus-5-6"
    effort: str = ""  # anthropic: one of the model's reasoning levels for every role; empty: the role's own
    max_concurrent_requests: int = 1  # a local model always runs one request at a time
    api_key_file: str = ""  # anthropic: file holding the key; empty: the ANTHROPIC_API_KEY environment variable
    # anthropic: "default" lets the API answer a declined request with the model it recommends for the refusal's
    # category (server-side fallback, same provider), except for a model without one (claude-haiku-5-5), whose
    # refusal stands; "off" sends the request exactly as before.
    refusal_fallback: str = REFUSAL_FALLBACK_DEFAULT
    context_window_tokens: int = 0  # prompt plus output paperwatch may rely on; doctor checks it against the server
    max_output_tokens: int = 0
    input_usd_per_mtok: float = 0.0  # price overrides for a model the built-in table does not know
    output_usd_per_mtok: float = 0.0
    cache_read_usd_per_mtok: float = 0.0
    cache_write_usd_per_mtok: float = 0.0
    connect_timeout_seconds: float = 5.0
    allow_non_loopback_host: bool = False  # llama.cpp: only for a model server you control on your own network
    # anthropic: base_url may name a host other than the Anthropic API (or a loopback address) only with this set.
    # The API key and every prompt of the roles this model runs (private topic questions, paper text) then go to
    # that host, which can read, keep and pass them on.
    send_api_key_and_prompts_to_base_url_host: bool = False
    outage_backoff_initial_seconds: int = 30
    outage_backoff_max_seconds: int = 1800
    repair_attempts: int = 1  # how often an answer that fails the checks is sent back for correction, 0 to 5
    inference_lock_wait_seconds: int = 3600  # how long a role waits for a free inference slot of this model
    # anthropic: role calls that can wait go through the provider's batch interface at half the price ([batch]).
    batch: bool = False

    @property
    def is_hosted(self) -> bool:
        return self.backend in HOSTED_MODEL_BACKENDS

    @property
    def resolved_base_url(self) -> str:
        return self.base_url or DEFAULT_BASE_URL_BY_BACKEND[self.backend]

    @property
    def has_price_override(self) -> bool:
        return self.input_usd_per_mtok > 0 or self.output_usd_per_mtok > 0


@dataclass(frozen=True)
class PrivacySettings:
    # A hosted backend receives the private topic questions and paper text. Refused unless this is true.
    allow_hosted_models: bool = False


@dataclass(frozen=True)
class SpendSettings:
    """Hosted spend limits in USD per day and per month of the report timezone. 0 allows no hosted spending."""

    daily_limit_usd: float = 0.0
    monthly_limit_usd: float = 0.0


MODEL_RANGES = {
    "connect_timeout_seconds": POSITIVE,
    "input_usd_per_mtok": NOT_NEGATIVE,
    "output_usd_per_mtok": NOT_NEGATIVE,
    "cache_read_usd_per_mtok": NOT_NEGATIVE,
    "cache_write_usd_per_mtok": NOT_NEGATIVE,
}
SPEND_RANGES = {"daily_limit_usd": NOT_NEGATIVE, "monthly_limit_usd": NOT_NEGATIVE}
VALID_PORTS = range(1, 65536)
VALID_REPAIR_ATTEMPTS = range(6)


def build_named_models(raw_models_section: Any) -> dict[str, ModelSettings]:
    """The `[models.<name>]` tables. The name `default` is reserved for `[model]`. Every table that is wrong is
    reported, not only the first."""
    if not isinstance(raw_models_section, dict):
        raise ConfigurationError("[models] in config.toml must be a table of [models.<name>] sections")
    named_models: dict[str, ModelSettings] = {}
    problems = SettingsProblems()
    for model_name, raw_model_section in raw_models_section.items():
        if model_name == DEFAULT_MODEL_NAME or not MODEL_NAME_PATTERN.match(model_name):
            problems.add(
                f"[models.{model_name}]: a model name is 1-32 lowercase letters, digits, '-' or '_', starts with a "
                f"letter, and is not '{DEFAULT_MODEL_NAME}' (that is [model])"
            )
            continue
        built_model = problems.attempt(partial(_build_named_model, model_name, raw_model_section), on_failure=None)
        if built_model is not None:
            named_models[model_name] = built_model
    problems.raise_if_any()
    return named_models


def _build_named_model(model_name: str, raw_model_section: Any) -> ModelSettings:
    reject_api_key_in_settings(raw_model_section, f"models.{model_name}")
    return build_settings_section(ModelSettings, raw_model_section, f"models.{model_name}")


def reject_api_key_in_settings(raw_section: Any, section_label: str) -> None:
    """A key written into config.toml would end up in backups, diffs and support requests. Refuse it with a clear
    message instead of the generic unknown-key error."""
    if not isinstance(raw_section, dict):
        return
    for key, value in raw_section.items():
        if key in ("api_key", "key", "anthropic_api_key") or (
            isinstance(value, str) and API_KEY_VALUE_PATTERN.search(value)
        ):
            raise ConfigurationError(
                f"[{section_label}] holds an API key; keys never go into config.toml",
                operator_hint=f"put the key in a file readable only by the worker account and set "
                f'[{section_label}] api_key_file = "credentials/anthropic.key", or set ANTHROPIC_API_KEY',
            )


def validate_model_settings(model_name: str, model_settings: ModelSettings, privacy: PrivacySettings) -> None:
    label = "model" if model_name == DEFAULT_MODEL_NAME else f"models.{model_name}"
    if model_settings.backend not in SUPPORTED_MODEL_BACKENDS:
        raise ConfigurationError(
            f"{label}.backend must be one of {SUPPORTED_MODEL_BACKENDS}, got '{model_settings.backend}'"
        )
    for setting_name in (
        "max_concurrent_requests",
        "context_window_tokens",
        "max_output_tokens",
        "outage_backoff_initial_seconds",
        "outage_backoff_max_seconds",
        "inference_lock_wait_seconds",
    ):
        if getattr(model_settings, setting_name) < 0:
            raise ConfigurationError(f"{label}.{setting_name} must not be negative")
    reject_out_of_range_settings(label, model_settings, MODEL_RANGES)
    if model_settings.outage_backoff_max_seconds < model_settings.outage_backoff_initial_seconds:
        raise ConfigurationError(
            f"{label}.outage_backoff_max_seconds = {model_settings.outage_backoff_max_seconds} must not be below "
            f"{label}.outage_backoff_initial_seconds = {model_settings.outage_backoff_initial_seconds}"
        )
    if model_settings.refusal_fallback not in REFUSAL_FALLBACK_CHOICES:
        raise ConfigurationError(
            f"{label}.refusal_fallback must be one of {REFUSAL_FALLBACK_CHOICES}, got '{model_settings.refusal_fallback}'"
        )
    if model_settings.max_concurrent_requests < 1:
        raise ConfigurationError(f"{label}.max_concurrent_requests must be at least 1")
    if model_settings.repair_attempts not in VALID_REPAIR_ATTEMPTS:
        raise ConfigurationError(
            f"{label}.repair_attempts must be between 0 and {VALID_REPAIR_ATTEMPTS[-1]}, "
            f"got {model_settings.repair_attempts}"
        )
    parsed_model_url = urllib.parse.urlparse(model_settings.resolved_base_url)
    if parsed_model_url.scheme not in ("http", "https") or not parsed_model_url.hostname:
        raise ConfigurationError(f"{label}.base_url must be an http(s) URL, got '{model_settings.base_url}'")
    try:
        base_url_port = parsed_model_url.port
    except ValueError:
        base_url_port = 0
    if base_url_port is not None and base_url_port not in VALID_PORTS:
        raise ConfigurationError(
            f"{label}.base_url '{model_settings.resolved_base_url}' has a port outside the allowed range: "
            "a port must be between 1 and 65535"
        )
    if model_settings.is_hosted:
        _validate_hosted_model_settings(label, model_settings, privacy, parsed_model_url)
        return
    if model_settings.max_concurrent_requests != 1:
        raise ConfigurationError(
            f"{label}.max_concurrent_requests must be 1 for a local model",
            operator_hint="a local model runs one request at a time across every paperwatch process",
        )
    hosted_only_keys = [
        key
        for key in ("model", "effort", "api_key_file", "batch", "send_api_key_and_prompts_to_base_url_host")
        if getattr(model_settings, key)
    ]
    if hosted_only_keys:
        raise ConfigurationError(f"{label}: {', '.join(hosted_only_keys)} apply only to a hosted backend")
    if not model_settings.allow_non_loopback_host and not _is_loopback_host(parsed_model_url.hostname):
        raise ConfigurationError(
            f"{label}.base_url host '{parsed_model_url.hostname}' is not a loopback address",
            operator_hint=f"a local model must stay on this machine; set {label}.allow_non_loopback_host = true "
            "only for a model server you control on your own network",
        )


def _validate_hosted_model_settings(
    label: str, model_settings: ModelSettings, privacy: PrivacySettings, parsed_model_url: urllib.parse.ParseResult
) -> None:
    if not privacy.allow_hosted_models:
        raise ConfigurationError(
            f"{label} uses the hosted '{model_settings.backend}' backend, but hosted models are not allowed",
            operator_hint="a hosted model receives your private topic questions and paper text; set "
            "[privacy] allow_hosted_models = true only if that is acceptable",
        )
    if not model_settings.model:
        raise ConfigurationError(f'{label}.model must name the hosted model, e.g. "claude-opus-5-6"')
    _validate_hosted_model_host(label, model_settings, parsed_model_url)
    if model_settings.allow_non_loopback_host:
        raise ConfigurationError(f"{label}.allow_non_loopback_host applies only to a local model")
    if model_settings.batch and model_settings.backend not in BATCH_CAPABLE_BACKENDS:
        raise ConfigurationError(
            f"{label}.batch applies only to a backend with a batch interface ({BATCH_CAPABLE_BACKENDS})"
        )
    price_overrides = (model_settings.input_usd_per_mtok, model_settings.output_usd_per_mtok)
    if any(
        value < 0
        for value in (*price_overrides, model_settings.cache_read_usd_per_mtok, model_settings.cache_write_usd_per_mtok)
    ):
        raise ConfigurationError(f"{label}: prices must not be negative")
    if model_settings.has_price_override and not all(value > 0 for value in price_overrides):
        raise ConfigurationError(f"{label}: set both input_usd_per_mtok and output_usd_per_mtok, or neither")


def is_anthropic_api_url(parsed_model_url: urllib.parse.ParseResult) -> bool:
    """https://api.anthropic.com on the default port: the one non-loopback host a hosted model reaches by default."""
    return (
        parsed_model_url.scheme == "https"
        and (parsed_model_url.hostname or "").lower() == ANTHROPIC_API_HOST
        and parsed_model_url.port in (None, 443)
    )


def _validate_hosted_model_host(
    label: str, model_settings: ModelSettings, parsed_model_url: urllib.parse.ParseResult
) -> None:
    """The API key and the prompts go to base_url's host. Accepted: the Anthropic API, a loopback address (a local
    test server), or another https host when the operator set send_api_key_and_prompts_to_base_url_host. A paper
    provider's host is refused later, where the provider rules are known (app/model_endpoint_policy.py)."""
    hostname = parsed_model_url.hostname or ""
    if parsed_model_url.username is not None or parsed_model_url.password is not None:
        raise ConfigurationError(f"{label}.base_url must not hold a user name or password")
    if parsed_model_url.query or parsed_model_url.fragment:
        raise ConfigurationError(f"{label}.base_url must not hold a query or fragment")
    if _is_loopback_host(hostname):
        if model_settings.send_api_key_and_prompts_to_base_url_host:
            raise ConfigurationError(
                f"{label}.send_api_key_and_prompts_to_base_url_host applies only to a host that is not loopback"
            )
        return
    if parsed_model_url.scheme != "https":
        raise ConfigurationError(f"{label}.base_url must use https for a hosted model")
    if is_anthropic_api_url(parsed_model_url):
        if model_settings.send_api_key_and_prompts_to_base_url_host:
            raise ConfigurationError(
                f"{label}.send_api_key_and_prompts_to_base_url_host applies only to a host other than "
                f"{ANTHROPIC_API_HOST}"
            )
        return
    if not model_settings.send_api_key_and_prompts_to_base_url_host:
        raise ConfigurationError(
            f"{label}.base_url host '{hostname}' is not the Anthropic API ({ANTHROPIC_API_HOST}) or a loopback address",
            operator_hint=f"the API key and every prompt of the roles this model runs would go to '{hostname}'; set "
            f"{label}.send_api_key_and_prompts_to_base_url_host = true only if that host may receive them",
        )


def validate_spend_settings(spend: SpendSettings) -> None:
    reject_out_of_range_settings("spend", spend, SPEND_RANGES)
    if spend.daily_limit_usd < 0 or spend.monthly_limit_usd < 0:
        raise ConfigurationError("spend limits must not be negative")


def _is_loopback_host(hostname: str) -> bool:
    if hostname == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False
