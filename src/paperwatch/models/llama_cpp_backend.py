"""ModelBackend for a local llama.cpp server (OpenAI-compatible /v1 API plus /health, /props and /tools).

Only loopback addresses are allowed by config validation unless the operator approved a server on their own
network. There is deliberately no fallback to any other model: if this server is unavailable, the caller pauses
model work and keeps the input queued. Everything llama.cpp-specific (the alias, the per-slot context, built-in
tools, timings) stays in this module; `diagnose` reports it to `paperwatch doctor`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import PurePath
from typing import Any

import httpx

from paperwatch.config import (
    BACKEND_LLAMA_CPP,
    LOCAL_DEFAULT_CONTEXT_WINDOW_TOKENS,
    REASONING_EFFORT_SERVER_DEFAULT,
    ModelSettings,
)
from paperwatch.core.errors import (
    ModelCallTimedOut,
    ModelOutputInvalid,
    ModelRequestRejected,
    ModelServiceUnavailable,
    PaperwatchError,
)
from paperwatch.core.plurals import choose_by_count
from paperwatch.models.reasoning import separate_reasoning_from_final_answer
from paperwatch.models.types import (
    METRIC_DRAFT_TOKENS,
    METRIC_DRAFT_TOKENS_ACCEPTED,
    METRIC_GENERATION_SECONDS,
    METRIC_PROMPT_SECONDS,
    BackendCheck,
    BackendDescription,
    CheckStatus,
    ModelCapabilities,
    StopReason,
    StructuredRequest,
    StructuredResponse,
    TokenUsage,
)

METADATA_REQUEST_TIMEOUT_SECONDS = 10.0
# Request fields that would give the model tools or let it call functions. paperwatch never sends them: the model
# receives plain data and has zero tools. build_chat_completion_payload asserts their absence.
TOOL_REQUEST_FIELDS = frozenset({"tools", "tool_choice", "functions", "function_call", "parallel_tool_calls"})
MAX_ERROR_BODY_CHARACTERS = 300
UNKNOWN_VALUE = "unknown"


@dataclass(frozen=True)
class LlamaServerDescription:
    """What /v1/models, /props and /tools say about the running server."""

    served_model_names: tuple[str, ...]  # ids and aliases from /v1/models
    backend_build: str
    model_file_name: str
    context_tokens_per_slot: int | None
    parallel_slots: int | None
    supported_reasoning_effort_levels: tuple[str, ...]
    # Llama-server must run without agent mode, built-in tools, MCP servers, or the MCP proxy.
    mcp_proxy_enabled: bool | None = None  # /props cors_proxy_enabled; None if the server does not report it
    server_tools_enabled: bool | None = None  # True if /tools lists built-in tools


@dataclass(frozen=True)
class LlamaTimings:
    """llama.cpp's `timings` of one completion; None where a server reports nothing."""

    prompt_seconds: float | None = None  # processing the prompt tokens that were not in the server's cache
    generation_seconds: float | None = None  # generating the answer, reasoning included
    cached_prompt_tokens: int | None = None  # prompt tokens reused from the server's prompt cache
    draft_tokens: int | None = None  # speculative decoding: tokens the draft proposed ...
    draft_tokens_accepted: int | None = None  # ... and how many of them the model accepted

    def as_backend_metrics(self) -> dict[str, float]:
        named_values = {
            METRIC_PROMPT_SECONDS: self.prompt_seconds,
            METRIC_GENERATION_SECONDS: self.generation_seconds,
            METRIC_DRAFT_TOKENS: self.draft_tokens,
            METRIC_DRAFT_TOKENS_ACCEPTED: self.draft_tokens_accepted,
        }
        return {name: float(value) for name, value in named_values.items() if value is not None}


class LlamaCppBackend:
    def __init__(self, model_settings: ModelSettings) -> None:
        self._model_settings = model_settings
        self._openai_api_base_url = model_settings.resolved_base_url.rstrip("/")
        # /health and /props live at the server root, outside the /v1 prefix.
        self._server_root_url = self._openai_api_base_url.removesuffix("/v1")
        self._cached_description: LlamaServerDescription | None = None

    # ---- ModelBackend protocol ---------------------------------------------------------------------------------------

    def describe(self) -> BackendDescription:
        return BackendDescription(
            backend_name=BACKEND_LLAMA_CPP,
            model_id=self._model_settings.model_alias,
            build=self._cached_description.backend_build if self._cached_description else UNKNOWN_VALUE,
            hosted=False,
            endpoint=self._server_root_url,
        )

    def capabilities(self) -> ModelCapabilities:
        context_window_tokens = self._model_settings.context_window_tokens or LOCAL_DEFAULT_CONTEXT_WINDOW_TOKENS
        return ModelCapabilities(
            context_window_tokens=context_window_tokens,
            max_output_tokens=self._model_settings.max_output_tokens or context_window_tokens,
            max_concurrent_requests=1,
            reasoning_levels=(
                self._cached_description.supported_reasoning_effort_levels if self._cached_description else ()
            ),
            hosted=False,
            price=None,
        )

    def check_health(self) -> None:
        health_response = self._send(
            "GET", f"{self._server_root_url}/health", read_timeout_seconds=METADATA_REQUEST_TIMEOUT_SECONDS
        )
        if health_response.status_code != 200:
            raise ModelServiceUnavailable(
                f"llama.cpp /health returned HTTP {health_response.status_code} "
                f"(the model may still be loading): {_shorten(health_response.text)}"
            )

    def diagnose(self) -> list[BackendCheck]:
        """The served alias, built-in tools and MCP, and the per-slot context. Never runs inference."""
        try:
            server_description = self.describe_server()
        except PaperwatchError as describe_failure:
            return [BackendCheck("model alias", CheckStatus.FAIL, str(describe_failure))]
        alias = self._model_settings.model_alias
        alias_is_served = alias in server_description.served_model_names
        checks = [
            BackendCheck(
                "model alias",
                CheckStatus.PASS if alias_is_served else CheckStatus.FAIL,
                f"'{alias}' {'served' if alias_is_served else 'NOT served'} "
                f"(served: {', '.join(server_description.served_model_names) or 'none'}); model file "
                f"{server_description.model_file_name}; build {server_description.backend_build}",
            ),
            _check_server_exposes_no_tools(server_description),
        ]
        required_context_tokens = self.capabilities().context_window_tokens
        context_tokens = server_description.context_tokens_per_slot
        if context_tokens is None:
            checks.append(BackendCheck("context budget", CheckStatus.WARN, "server did not report n_ctx"))
        else:
            checks.append(
                BackendCheck(
                    "context budget",
                    CheckStatus.PASS if context_tokens >= required_context_tokens else CheckStatus.FAIL,
                    f"{context_tokens} tokens per slot across {server_description.parallel_slots} {choose_by_count(server_description.parallel_slots or 0, 'slot', 'slots')}; "
                    f"required {required_context_tokens} (context_window_tokens)",
                )
            )
        return checks

    def complete(self, request: StructuredRequest) -> StructuredResponse:
        request_payload = build_chat_completion_payload(request, self._model_settings.model_alias)
        request_started = time.monotonic()
        completion_response = self._send(
            "POST",
            f"{self._openai_api_base_url}/chat/completions",
            read_timeout_seconds=request.timeout_seconds,
            json_body=request_payload,
            role_name_for_timeout_message=request.role_name,
        )
        duration_seconds = time.monotonic() - request_started

        if 400 <= completion_response.status_code < 500:
            raise ModelRequestRejected(
                f"llama.cpp rejected the {request.role_name} request with HTTP "
                f"{completion_response.status_code}: {_shorten(completion_response.text)}"
            )
        if completion_response.status_code != 200:
            raise ModelServiceUnavailable(
                f"llama.cpp returned HTTP {completion_response.status_code} for the "
                f"{request.role_name} request: {_shorten(completion_response.text)}"
            )
        try:
            completion_payload = completion_response.json()
            first_choice = completion_payload["choices"][0]
            message = first_choice["message"]
        except (ValueError, KeyError, IndexError, TypeError) as parse_error:
            raise ModelOutputInvalid(
                f"llama.cpp response for {request.role_name} has an unexpected shape: {parse_error}"
            ) from parse_error

        final_answer_text, reasoning_text = separate_reasoning_from_final_answer(
            message.get("content"), message.get("reasoning_content")
        )
        finish_reason = first_choice.get("finish_reason") or UNKNOWN_VALUE
        usage = completion_payload.get("usage", {}) or {}
        timings = parse_server_timings(completion_payload.get("timings"))
        prompt_tokens = usage.get("prompt_tokens")
        cached_tokens = timings.cached_prompt_tokens
        return StructuredResponse(
            final_answer_text=final_answer_text,
            reasoning_text=reasoning_text,
            stop=StopReason.LENGTH if finish_reason == "length" else StopReason.COMPLETE,
            usage=TokenUsage(
                # llama.cpp counts cached tokens inside prompt_tokens; the neutral usage keeps them apart.
                input_tokens=(max(prompt_tokens - (cached_tokens or 0), 0) if isinstance(prompt_tokens, int) else None),
                output_tokens=usage.get("completion_tokens"),
                cache_read_tokens=cached_tokens,
            ),
            model_identity=self._model_identity(completion_payload.get("model")),
            backend_build=completion_payload.get("system_fingerprint") or UNKNOWN_VALUE,
            duration_seconds=duration_seconds,
            backend_metrics=timings.as_backend_metrics(),
        )

    # ---- llama.cpp specifics -----------------------------------------------------------------------------------------

    def describe_server(self) -> LlamaServerDescription:
        """Model names, build, and context per slot from the running server. Raises ModelServiceUnavailable."""
        models_payload = self._get_json(f"{self._openai_api_base_url}/models")
        served_model_names: list[str] = []
        for model_entry in models_payload.get("data", []):
            served_model_names.append(model_entry.get("id", ""))
            served_model_names.extend(model_entry.get("aliases", []) or [])

        properties_payload = self._get_json(f"{self._server_root_url}/props")
        # /tools lists built-in server tools when llama-server runs with --tools or --agent; otherwise it refuses.
        tools_response = self._send(
            "GET", f"{self._server_root_url}/tools", read_timeout_seconds=METADATA_REQUEST_TIMEOUT_SECONDS
        )
        generation_defaults = properties_payload.get("default_generation_settings", {}) or {}
        template_capabilities = properties_payload.get("chat_template_caps", {}) or {}
        server_description = LlamaServerDescription(
            served_model_names=tuple(dict.fromkeys(name for name in served_model_names if name)),  # dedupe, keep order
            backend_build=properties_payload.get("build_info", UNKNOWN_VALUE),
            model_file_name=PurePath(properties_payload.get("model_path", UNKNOWN_VALUE)).name,
            context_tokens_per_slot=generation_defaults.get("n_ctx"),
            parallel_slots=properties_payload.get("total_slots"),
            supported_reasoning_effort_levels=tuple(template_capabilities.get("reasoning_effort_levels", []) or []),
            mcp_proxy_enabled=properties_payload.get("cors_proxy_enabled"),
            server_tools_enabled=_server_tools_are_listed(tools_response),
        )
        self._cached_description = server_description
        return server_description

    def _model_identity(self, reported_model_name: str | None) -> str:
        """Alias plus the GGUF file name, so a swapped model file under the same alias is still recorded."""
        if self._cached_description is None:
            try:
                self.describe_server()
            except ModelServiceUnavailable:
                pass
        model_file_name = self._cached_description.model_file_name if self._cached_description else UNKNOWN_VALUE
        model_name = reported_model_name or self._model_settings.model_alias
        return f"{model_name} ({model_file_name})"

    def _get_json(self, url: str) -> dict[str, Any]:
        response = self._send("GET", url, read_timeout_seconds=METADATA_REQUEST_TIMEOUT_SECONDS)
        if response.status_code != 200:
            raise ModelServiceUnavailable(f"GET {url} returned HTTP {response.status_code}: {_shorten(response.text)}")
        try:
            decoded_body = response.json()
        except ValueError as decode_error:
            raise ModelServiceUnavailable(f"GET {url} did not return JSON") from decode_error
        if not isinstance(decoded_body, dict):
            raise ModelServiceUnavailable(f"GET {url} did not return a JSON object")
        return decoded_body

    def _send(
        self,
        method: str,
        url: str,
        *,
        read_timeout_seconds: float,
        json_body: dict[str, Any] | None = None,
        role_name_for_timeout_message: str | None = None,
    ) -> httpx.Response:
        timeouts = httpx.Timeout(
            connect=self._model_settings.connect_timeout_seconds,
            read=read_timeout_seconds,
            write=30.0,
            pool=self._model_settings.connect_timeout_seconds,
        )
        # trust_env=False: never route local model traffic through proxy settings from the environment.
        with httpx.Client(timeout=timeouts, follow_redirects=False, trust_env=False) as http_client:
            try:
                return http_client.request(method, url, json=json_body)
            except httpx.ConnectError as connect_error:
                raise ModelServiceUnavailable(
                    f"cannot connect to the llama.cpp server at {self._server_root_url}: {connect_error}",
                    operator_hint="start the llama.cpp server (or check model.base_url); queued papers are kept",
                ) from connect_error
            except httpx.ConnectTimeout as connect_timeout:
                raise ModelServiceUnavailable(f"timed out connecting to {self._server_root_url}") from connect_timeout
            except httpx.ReadTimeout as read_timeout:
                if role_name_for_timeout_message is None:
                    raise ModelServiceUnavailable(f"{method} {url} timed out") from read_timeout
                raise ModelCallTimedOut(
                    f"role '{role_name_for_timeout_message}' exceeded its {read_timeout_seconds:.0f} s time limit",
                    operator_hint=f"raise roles.{role_name_for_timeout_message}.timeout_seconds if this repeats",
                ) from read_timeout
            except httpx.HTTPError as other_http_error:
                raise ModelServiceUnavailable(f"{method} {url} failed: {other_http_error!r}") from other_http_error


def build_chat_completion_payload(request: StructuredRequest, model_alias: str) -> dict[str, Any]:
    """The exact JSON body sent to /v1/chat/completions: two fresh messages, a schema, limits. Never any tools."""
    request_payload: dict[str, Any] = {
        "model": model_alias,
        "messages": [  # a fresh context for every job: no conversation history is ever carried over
            {"role": "system", "content": request.system_prompt},
            {"role": "user", "content": request.user_message},
        ],
        "max_tokens": request.max_output_tokens,
        "stream": False,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": request.output_schema_name, "strict": True, "schema": request.output_schema},
        },
    }
    if request.reasoning_effort != REASONING_EFFORT_SERVER_DEFAULT:
        request_payload["reasoning_effort"] = request.reasoning_effort
    if TOOL_REQUEST_FIELDS & request_payload.keys():  # explicit check: survives `python -O`
        raise RuntimeError("model requests must never carry tools")
    return request_payload


def parse_server_timings(raw_timings: object) -> LlamaTimings:
    """llama.cpp's `timings` of one completion (milliseconds and token counts). A missing or malformed value stays
    None: the timings are measurements for `paperwatch capacity`, never inputs to a decision."""
    if not isinstance(raw_timings, dict):
        return LlamaTimings()

    def milliseconds_as_seconds(key: str) -> float | None:
        value = raw_timings.get(key)
        if isinstance(value, bool) or not isinstance(value, int | float) or value < 0:
            return None
        return float(value) / 1000.0

    def token_count(key: str) -> int | None:
        value = raw_timings.get(key)
        return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None

    return LlamaTimings(
        prompt_seconds=milliseconds_as_seconds("prompt_ms"),
        generation_seconds=milliseconds_as_seconds("predicted_ms"),
        cached_prompt_tokens=token_count("cache_n"),
        draft_tokens=token_count("draft_n"),
        draft_tokens_accepted=token_count("draft_n_accepted"),
    )


def _check_server_exposes_no_tools(server_description: LlamaServerDescription) -> BackendCheck:
    """The model must have zero tools: no llama-server built-in tools (--tools/--agent) and no MCP proxy."""
    reported_features = (
        ("built-in tools", server_description.server_tools_enabled),
        ("MCP proxy", server_description.mcp_proxy_enabled),
    )
    enabled_features = [label for label, is_enabled in reported_features if is_enabled]
    if enabled_features:
        return BackendCheck(
            "tools and MCP",
            CheckStatus.FAIL,
            f"server exposes {', '.join(enabled_features)}",
            hint="restart llama-server without --tools, --agent, --mcp-servers-*, or "
            "--ui-mcp-proxy; paperwatch requires a model with zero tools",
        )
    unknown_features = [label for label, is_enabled in reported_features if is_enabled is None]
    if unknown_features:
        return BackendCheck("tools and MCP", CheckStatus.WARN, f"server did not report: {', '.join(unknown_features)}")
    return BackendCheck("tools and MCP", CheckStatus.PASS, "no built-in tools, agent mode, or MCP proxy")


def _server_tools_are_listed(tools_response: httpx.Response) -> bool | None:
    """True if /tools lists at least one tool, False if refused/absent/empty, None if the answer is unreadable."""
    if tools_response.status_code in (401, 403, 404, 405, 501):
        return False
    if tools_response.status_code != 200:
        return None
    try:
        tools_payload = tools_response.json()
    except ValueError:
        return None
    listed_tools = (
        tools_payload.get("data", tools_payload.get("tools", [])) if isinstance(tools_payload, dict) else tools_payload
    )
    return bool(listed_tools)


def _shorten(text: str) -> str:
    collapsed_text = " ".join(text.split())
    return collapsed_text[:MAX_ERROR_BODY_CHARACTERS] + ("…" if len(collapsed_text) > MAX_ERROR_BODY_CHARACTERS else "")
