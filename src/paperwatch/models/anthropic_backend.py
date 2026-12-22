"""ModelBackend for the hosted Anthropic API, through the official `anthropic` SDK (the `anthropic` extra).

This backend sends the role's system prompt and the user message, which hold the private topic questions and paper
text, to a service outside this machine. Config validation refuses it unless `[privacy] allow_hosted_models = true`,
and roles/base.py checks the `[spend]` limits before every call.

One role call is one Messages request: the system prompt, one user message, the role's JSON schema as structured
output, the role's output limit, and the effort. The model gets no tools. The API's structured outputs reject some
JSON Schema keywords the role schemas use (`maxItems`, `minimum`, ...), so the schema is sent through the SDK's
`transform_schema()`, which moves them into descriptions; roles/base.py still validates every answer against the
original schema. For models later than Claude 5.5 the sent schema also closes every
array item with a short property, which is removed from the answer (models/anthropic_item_end.py). Requests with a large output limit are streamed, as the SDK documentation recommends, and only
the final message is used.

Outcomes: `refusal` and `max_tokens` stop reasons are returned as StopReason.REFUSAL and StopReason.LENGTH, and a
reason that does not say the answer is finished as StopReason.UNUSABLE (its text is dropped, its cost counted);
connection errors, 5xx and 529 are ModelServiceUnavailable (the caller pauses this model and backs off); 429 is
ModelServiceUnavailable with the service's Retry-After; 401, 402 and 403 are ModelCredentialsRejected.

The SDK never retries a message call or a batch creation: each would be a second request the provider may bill (or
a second batch it creates) without a spend reservation or a submission intent of its own. A failed call goes back to
the worker, whose retry reserves again (models/spend_limits.py); an uncertain batch creation is reconciled
(app/worker/batch_steps.py). Reads (model lookups, batch status, results, lists) keep the SDK's short retries. An
error the provider certainly did not bill (the connection never opened; HTTP 400, 401, 402, 403, 404, 413, 429) is
marked `request_certainly_unbilled`; a timeout, a connection broken after the request was sent and a 5xx or 529 are
not, so their reservation stays counted.

With `batch = true` the backend also offers the batch route (models/batch_interface.py): Message Batches
(platform.claude.com/docs/en/build-with-claude/batch-processing) through `client.messages.batches`. A batch request
carries the same parameters as the direct call except `fallbacks` and its beta, which the batch interface does not
accept, and is never streamed. Every batch result is priced at half the standard price.

The SDK is imported only here, and only when the backend is built, so paperwatch works without the extra.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import os
import time
from collections.abc import Callable, Iterator, Sequence
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any

from paperwatch.config import (
    BACKEND_ANTHROPIC,
    REASONING_EFFORT_SERVER_DEFAULT,
    REFUSAL_FALLBACK_DEFAULT,
    REFUSAL_FALLBACK_OFF,
    ModelSettings,
)
from paperwatch.core.errors import (
    ConfigurationError,
    ModelCallTimedOut,
    ModelCredentialsRejected,
    ModelRequestRejected,
    ModelServiceUnavailable,
    PaperwatchError,
)
from paperwatch.models.anthropic_item_end import with_item_end_property, without_item_end_property
from paperwatch.models.anthropic_models import (
    LATER_MODEL_DEFAULT_EFFORTS,
    anthropic_model_capabilities,
    may_cut_arrays_short,
    price_of_answering_model,
)
from paperwatch.models.batch_interface import BATCH_PRICE_FACTOR, ProviderBatch, ProviderBatchResult
from paperwatch.models.types import (
    BackendCheck,
    BackendDescription,
    CallCost,
    CheckStatus,
    FallbackRecord,
    ModelAttempt,
    ModelCapabilities,
    StopReason,
    StructuredRequest,
    StructuredResponse,
    TokenUsage,
)
from paperwatch.security.log_redaction import redact_api_keys
from paperwatch.security.secret_file_check import require_private_secret_file

API_KEY_ENVIRONMENT_VARIABLE = "ANTHROPIC_API_KEY"
API_KEY_FILE_OWNER = "the account that runs the worker"
INSTALL_HINT = "install the extra: `uv sync --extra anthropic` (or `pip install 'paperwatch[anthropic]'`)"
# Non-streaming requests above this output limit risk the SDK's long-request guard and idle-connection drops.
STREAMING_OUTPUT_TOKEN_THRESHOLD = 16_000
SDK_MAX_RETRIES = 2  # the SDK's own short retries of reads (connection errors, 408, 409, 429, 5xx)
NO_SDK_RETRIES = 0  # message calls and batch creations: one request each (module docstring)
# HTTP statuses the provider returns without billing the request: invalid request, credentials, billing, not found,
# request too large, rate limit.
UNBILLED_STATUS_CODES = frozenset({400, 401, 402, 403, 404, 413, 429})
# The HTTP library's errors for a connection that was never established, so no request left (httpx names).
CONNECTION_NEVER_OPENED_ERROR_NAMES = frozenset({"ConnectError", "ConnectTimeout"})
# A 429 whose Retry-After is longer than this is not retried inside the call: the model is paused instead, so a
# long wait never holds a worker inside one request.
MAXIMUM_IN_CALL_RETRY_WAIT_SECONDS = 30.0
METADATA_REQUEST_TIMEOUT_SECONDS = 15.0
STOP_REASON_BY_API_VALUE = {
    "end_turn": StopReason.COMPLETE,
    "stop_sequence": StopReason.COMPLETE,
    "max_tokens": StopReason.LENGTH,
    "model_context_window_exceeded": StopReason.LENGTH,
    "refusal": StopReason.REFUSAL,
}

# Every other stop reason (`schema_enforcement_failed`, `pause_turn`, one added later) is StopReason.UNUSABLE: an answer
# is only read when the API says it is finished.

# Server-side refusal fallback (platform.claude.com/docs/en/build-with-claude/refusals-and-fallback).
SERVER_SIDE_FALLBACK_BETA = "server-side-fallback-2026-07-01"
FALLBACKS_PARAMETER = "fallbacks"
ATTEMPT_ITERATION_TYPES = frozenset({"message", "fallback_message"})  # one entry per model attempt
MAXIMUM_API_MESSAGE_CHARACTERS = 300  # of the API's own reason for rejecting a request, kept in the error
BATCH_REQUEST_TIMEOUT_SECONDS = 120.0  # creating, retrieving or listing batches; results are streamed
BATCH_RESULTS_TIMEOUT_SECONDS = 600.0
BATCH_LIST_PAGE_SIZE = 100
MAXIMUM_LISTED_BATCHES = 2_000  # a reconciliation never pages through more of the provider's batches


def load_anthropic_sdk() -> ModuleType:
    """The `anthropic` package, or a ConfigurationError with the install hint when the extra is missing."""
    try:
        return importlib.import_module("anthropic")
    except ImportError as import_error:
        raise ConfigurationError(
            "an [model] or [models.<name>] table uses the 'anthropic' backend, but the anthropic SDK is not installed",
            operator_hint=INSTALL_HINT,
        ) from import_error


class AnthropicBackend:
    def __init__(
        self,
        model_settings: ModelSettings,
        *,
        model_label: str,
        api_key_file: Path | None,
        sdk_max_retries: int = SDK_MAX_RETRIES,
        read_environment: Callable[[str], str | None] = os.environ.get,
    ) -> None:
        """`api_key_file` is the resolved `api_key_file` setting (None: the ANTHROPIC_API_KEY environment variable).
        The key is read at the first request, so commands that never call the model work without one."""
        self._sdk = load_anthropic_sdk()
        self._model_settings = model_settings
        self._model_label = model_label
        self._capabilities = anthropic_model_capabilities(model_settings, model_label)
        self._api_key_file = api_key_file
        self._read_environment = read_environment
        self._sdk_max_retries = sdk_max_retries
        self._client: Any = None

    # ---- ModelBackend protocol ---------------------------------------------------------------------------------------

    def describe(self) -> BackendDescription:
        return BackendDescription(
            backend_name=BACKEND_ANTHROPIC,
            model_id=self._model_settings.model,
            build=f"api {_api_version()}; sdk {self._sdk.__version__}",
            hosted=True,
            endpoint=self._model_settings.resolved_base_url,
        )

    def capabilities(self) -> ModelCapabilities:
        return self._capabilities

    def check_health(self) -> None:
        """GET /v1/models/{model}: checks the key, the endpoint and the model id. Never billed."""
        self._retrieve_model_information()

    def diagnose(self) -> list[BackendCheck]:
        try:
            model_information = self._retrieve_model_information()
        except PaperwatchError as failure:
            return [BackendCheck("model", CheckStatus.FAIL, str(failure), hint=failure.operator_hint)]
        checks = [BackendCheck("model", CheckStatus.PASS, f"'{model_information.id}' is available to this key")]
        reported_context = getattr(model_information, "max_input_tokens", None)
        reported_output = getattr(model_information, "max_tokens", None)
        for check_name, reported_value, configured_value in (
            ("context window", reported_context, self._capabilities.context_window_tokens),
            ("output limit", reported_output, self._capabilities.max_output_tokens),
        ):
            if not isinstance(reported_value, int):
                checks.append(BackendCheck(check_name, CheckStatus.WARN, "the API did not report it"))
            elif configured_value > reported_value:
                checks.append(
                    BackendCheck(
                        check_name,
                        CheckStatus.FAIL,
                        f"paperwatch assumes {configured_value} tokens; the API reports {reported_value}",
                        hint=f"lower the value in [{self._model_label}]",
                    )
                )
            else:
                checks.append(
                    BackendCheck(check_name, CheckStatus.PASS, f"{configured_value} tokens (API: {reported_value})")
                )
        return checks

    def complete(self, request: StructuredRequest) -> StructuredResponse:
        request_parameters = build_messages_request(
            request, self._model_settings.model, refusal_fallback=self._model_settings.refusal_fallback
        )
        try:
            sdk_client = self._sdk_client()
        except PaperwatchError as not_sent:  # e.g. no API key: nothing left this machine
            not_sent.request_certainly_unbilled = True
            raise
        client = sdk_client.with_options(timeout=request.timeout_seconds, max_retries=NO_SDK_RETRIES)
        # The fallback is a beta of the Messages API: only the beta endpoint accepts `fallbacks` and `betas`.
        messages_endpoint = client.beta.messages if FALLBACKS_PARAMETER in request_parameters else client.messages
        request_started = time.monotonic()
        try:
            if request.max_output_tokens > STREAMING_OUTPUT_TOKEN_THRESHOLD:
                message = self._stream_until_final_message(
                    messages_endpoint, request_parameters, request, request_started
                )
            else:
                message = messages_endpoint.create(**request_parameters)
        except self._sdk.APIError as api_error:
            translated_error = self._translate_api_error(api_error, request.role_name, request.timeout_seconds)
            translated_error.request_certainly_unbilled = self._certainly_unbilled(api_error)
            raise translated_error from api_error
        return self._structured_response(message, time.monotonic() - request_started)

    def _certainly_unbilled(self, api_error: Exception) -> bool:
        """True only when the provider cannot have billed the request: the connection never opened, or the provider
        answered with a status it does not bill."""
        if isinstance(api_error, self._sdk.APIStatusError):
            return api_error.status_code in UNBILLED_STATUS_CODES
        if isinstance(api_error, self._sdk.APIConnectionError):  # APITimeoutError is one too
            # The SDK raises from the HTTP library's own error; matched by name, as the SDK may bundle its own copy.
            return type(api_error.__cause__).__name__ in CONNECTION_NEVER_OPENED_ERROR_NAMES
        return False

    # ---- batch route (models/batch_interface.py) -----------------------------------------------------------------------

    def batch_request_body(self, request: StructuredRequest) -> dict[str, Any]:
        """The direct call's parameters without the refusal fallback, which the batch interface does not accept. A
        refused batch result is sent again directly, where the fallback applies (roles/base.py)."""
        return build_messages_request(request, self._model_settings.model, refusal_fallback=REFUSAL_FALLBACK_OFF)

    def response_from_batch_result(self, result_json: str) -> StructuredResponse:
        # construct(), as the SDK reads a direct answer: validation would refuse a stop reason newer than the SDK.
        message = self._sdk.types.Message.construct(**json.loads(result_json))
        return self._batch_priced_response(message)

    def submit_batch(self, requests: Sequence[tuple[str, dict[str, Any]]]) -> ProviderBatch:
        batch_requests = [{"custom_id": request_id, "params": request_body} for request_id, request_body in requests]
        # Never retried by the SDK: a lost answer to a creation is what the submission intent and the reconciliation
        # are for, and a retry would create a second batch that nothing here knows of.
        client = self._sdk_client().with_options(timeout=BATCH_REQUEST_TIMEOUT_SECONDS, max_retries=NO_SDK_RETRIES)
        try:
            message_batch = client.messages.batches.create(requests=batch_requests)
        except self._sdk.APIError as api_error:
            raise self._translate_api_error(
                api_error, None, BATCH_REQUEST_TIMEOUT_SECONDS, doing_what="the batch submission"
            ) from api_error
        return _provider_batch(message_batch)

    def retrieve_batch(self, provider_batch_id: str) -> ProviderBatch:
        client = self._sdk_client().with_options(timeout=BATCH_REQUEST_TIMEOUT_SECONDS)
        try:
            return _provider_batch(client.messages.batches.retrieve(provider_batch_id))
        except self._sdk.APIError as api_error:
            raise self._translate_api_error(
                api_error, None, BATCH_REQUEST_TIMEOUT_SECONDS, doing_what="the batch status request"
            ) from api_error

    def fetch_batch_results(self, provider_batch_id: str) -> Iterator[ProviderBatchResult]:
        client = self._sdk_client().with_options(timeout=BATCH_RESULTS_TIMEOUT_SECONDS)
        try:
            for individual_response in client.messages.batches.results(provider_batch_id):
                yield self._provider_batch_result(individual_response)
        except self._sdk.APIError as api_error:
            raise self._translate_api_error(
                api_error, None, BATCH_RESULTS_TIMEOUT_SECONDS, doing_what="the batch results request"
            ) from api_error

    def list_batches_created_since(self, moment: datetime) -> list[ProviderBatch]:
        """The list is newest first, so paging stops at the first batch created before `moment`."""
        client = self._sdk_client().with_options(timeout=BATCH_REQUEST_TIMEOUT_SECONDS)
        recent_batches: list[ProviderBatch] = []
        try:
            for listed_count, message_batch in enumerate(client.messages.batches.list(limit=BATCH_LIST_PAGE_SIZE)):
                if message_batch.created_at < moment or listed_count >= MAXIMUM_LISTED_BATCHES:
                    break
                recent_batches.append(_provider_batch(message_batch))
        except self._sdk.APIError as api_error:
            raise self._translate_api_error(
                api_error, None, BATCH_REQUEST_TIMEOUT_SECONDS, doing_what="the batch list request"
            ) from api_error
        return recent_batches

    def _batch_priced_response(self, message: Any) -> StructuredResponse:
        response = self._structured_response(message, 0.0)
        full_price = response.cost or CallCost(usd=0.0)
        return dataclasses.replace(
            response, cost=CallCost(usd=full_price.usd * BATCH_PRICE_FACTOR, price_assumed=full_price.price_assumed)
        )

    def _provider_batch_result(self, individual_response: Any) -> ProviderBatchResult:
        result = individual_response.result
        request_id = str(individual_response.custom_id)
        if result.type == "succeeded":
            cost = self._batch_priced_response(result.message).cost
            return ProviderBatchResult(
                request_id=request_id,
                status="succeeded",
                result_json=result.message.model_dump_json(),
                error_message=None,
                cost_usd=round(cost.usd, 6) if cost else None,
            )
        if result.type == "errored":
            error_object = getattr(getattr(result, "error", None), "error", None)
            error_text = redact_api_keys(
                f"{getattr(error_object, 'type', 'error')}: {getattr(error_object, 'message', '')}"
            )[:MAXIMUM_API_MESSAGE_CHARACTERS]
            return ProviderBatchResult(request_id, "errored", None, f"the batch request errored ({error_text})", None)
        return ProviderBatchResult(request_id, str(result.type), None, f"the batch request was {result.type}", None)

    # ---- helpers -----------------------------------------------------------------------------------------------------

    def _stream_until_final_message(
        self,
        messages_endpoint: Any,
        request_parameters: dict[str, Any],
        request: StructuredRequest,
        request_started: float,
    ) -> Any:
        """Stream the request and return the final message. The role's time limit bounds the whole stream, not
        just the wait between two events."""
        with messages_endpoint.stream(**request_parameters) as message_stream:
            for _event in message_stream:
                if time.monotonic() - request_started > request.timeout_seconds:
                    raise ModelCallTimedOut(
                        f"role '{request.role_name}' exceeded its {request.timeout_seconds:.0f} s time limit",
                        operator_hint=f"raise roles.{request.role_name}.timeout_seconds if this repeats",
                    )
            return message_stream.get_final_message()

    def _structured_response(self, message: Any, duration_seconds: float) -> StructuredResponse:
        content_blocks = list(message.content)
        # The answer is every text block, in order: after a mid-stream handover the fallback model continues the
        # declined model's partial text. A `fallback` block only marks the handover.
        answer_parts = [block.text for block in content_blocks if getattr(block, "type", None) == "text"]
        reasoning_parts = [
            block.thinking for block in content_blocks if getattr(block, "type", None) == "thinking" and block.thinking
        ]
        stop = STOP_REASON_BY_API_VALUE.get(message.stop_reason or "", StopReason.UNUSABLE)
        stop_details = getattr(message, "stop_details", None)
        usage = _token_usage(message.usage)
        fallback = self._fallback_record(message, content_blocks)
        # After a mid-stream handover the stream's first event named the requested model; the last attempt is the
        # model that produced the returned message.
        answering_model = fallback.attempts[-1].model_identity if fallback and fallback.attempts else message.model
        return StructuredResponse(
            final_answer_text="" if stop == StopReason.UNUSABLE else without_item_end_property("".join(answer_parts)),
            reasoning_text="\n".join(reasoning_parts),
            stop=stop,
            usage=usage,
            model_identity=answering_model,
            backend_build=self.describe().build,
            duration_seconds=duration_seconds,
            refusal_category=getattr(stop_details, "category", None) if stop == StopReason.REFUSAL else None,
            unusable_because=str(message.stop_reason) if stop == StopReason.UNUSABLE else None,
            fallback=fallback,
            cost=self._call_cost(answering_model, usage, fallback),
        )

    def _fallback_record(self, message: Any, content_blocks: list[Any]) -> FallbackRecord | None:
        """Every attempt of a request the provider's fallback ran on, from `usage.iterations`; None otherwise."""
        iterations = getattr(message.usage, "iterations", None) or []
        attempts = tuple(
            ModelAttempt(
                model_identity=str(getattr(iteration, "model", None) or self._model_settings.model),
                usage=_token_usage(iteration),
                # Every attempt but the last declined; the last declined too when the refusal stands.
                declined=position < len(iterations) - 1 or message.stop_reason == "refusal",
            )
            for position, iteration in enumerate(iterations)
            if getattr(iteration, "type", None) in ATTEMPT_ITERATION_TYPES
        )
        if not any(getattr(iteration, "type", None) == "fallback_message" for iteration in iterations):
            return None
        first_handover = next((block for block in content_blocks if getattr(block, "type", None) == "fallback"), None)
        trigger = getattr(first_handover, "trigger", None)
        return FallbackRecord(
            requested_model=self._model_settings.model,
            trigger_category=getattr(trigger, "category", None),
            attempts=attempts,
        )

    def _call_cost(self, answering_model: str, usage: TokenUsage, fallback: FallbackRecord | None) -> CallCost:
        """Every attempt at the price of the model that ran it. A declined attempt counts in full even where the
        provider does not bill it, so the spend total can only be too high, never too low."""
        configured_price = self._capabilities.price
        if configured_price is None:  # unreachable: anthropic_model_capabilities always sets a price
            raise ConfigurationError(f"[{self._model_label}] has no price")
        priced_attempts = (
            [(attempt.model_identity, attempt.usage) for attempt in fallback.attempts]
            if fallback is not None and fallback.attempts
            else [(answering_model, usage)]
        )
        total_usd, any_price_assumed = 0.0, False
        for model_id, attempt_usage in priced_attempts:
            price, price_assumed = price_of_answering_model(model_id, self._model_settings.model, configured_price)
            total_usd += price.cost_usd(attempt_usage)
            any_price_assumed = any_price_assumed or price_assumed
        return CallCost(usd=total_usd, price_assumed=any_price_assumed)

    def _retrieve_model_information(self) -> Any:
        client = self._sdk_client().with_options(timeout=METADATA_REQUEST_TIMEOUT_SECONDS)
        try:
            return client.models.retrieve(self._model_settings.model)
        except self._sdk.APIError as api_error:
            raise self._translate_api_error(api_error, None, METADATA_REQUEST_TIMEOUT_SECONDS) from api_error

    def _sdk_client(self) -> Any:
        if self._client is None:
            api_key = self._read_api_key()
            sdk = self._sdk
            maximum_in_call_retry_wait_seconds = MAXIMUM_IN_CALL_RETRY_WAIT_SECONDS

            class PausingRetryClient(sdk.Anthropic):  # type: ignore[name-defined,misc]
                """Does not retry a 429 whose Retry-After is long: paperwatch pauses the model instead."""

                def _should_retry(self, response: Any) -> bool:
                    if response.status_code == 429:
                        retry_after_seconds = self._parse_retry_after_header(response.headers)
                        if retry_after_seconds is not None and retry_after_seconds > maximum_in_call_retry_wait_seconds:
                            return False
                    return bool(super()._should_retry(response))

            self._client = PausingRetryClient(
                api_key=api_key,
                base_url=self._model_settings.resolved_base_url,
                max_retries=self._sdk_max_retries,
                # No proxies from the environment and no redirects: requests go to the configured endpoint only.
                http_client=sdk.DefaultHttpxClient(trust_env=False, follow_redirects=False),
            )
        return self._client

    def _read_api_key(self) -> str:
        """The key from `api_key_file`, else from ANTHROPIC_API_KEY. Never logged, stored, or shown. The file is
        read only when it is private to this account (security/secret_file_check.py)."""
        if self._api_key_file is not None:
            require_private_secret_file(
                self._api_key_file,
                what=f"[{self._model_label}] api_key_file",
                owner_account=API_KEY_FILE_OWNER,
            )
            try:
                api_key = self._api_key_file.read_text(encoding="utf-8").strip()
            except OSError as read_error:
                raise ConfigurationError(
                    f"[{self._model_label}] api_key_file {self._api_key_file} cannot be read: {read_error.strerror}",
                    operator_hint=f"create the file, owned by {API_KEY_FILE_OWNER}, then run: chmod 600 "
                    f"{self._api_key_file}",
                ) from None
        else:
            api_key = (self._read_environment(API_KEY_ENVIRONMENT_VARIABLE) or "").strip()
        if not api_key:
            raise ConfigurationError(
                f"[{self._model_label}] has no API key",
                operator_hint=f"set api_key_file in [{self._model_label}] or the {API_KEY_ENVIRONMENT_VARIABLE} "
                "environment variable",
            )
        return api_key

    def _translate_api_error(
        self, api_error: Exception, role_name: str | None, timeout_seconds: float, *, doing_what: str | None = None
    ) -> PaperwatchError:
        """The SDK's error as the paperwatch error that drives the worker's recovery. Never includes the key."""
        sdk = self._sdk
        doing_what = doing_what or (f"the {role_name} request" if role_name else "the model lookup")
        if isinstance(api_error, sdk.APITimeoutError):
            if role_name is None:
                return ModelServiceUnavailable(f"the Anthropic API did not answer {doing_what} in time")
            return ModelCallTimedOut(
                f"role '{role_name}' exceeded its {timeout_seconds:.0f} s time limit",
                operator_hint=f"raise roles.{role_name}.timeout_seconds if this repeats",
            )
        if isinstance(api_error, sdk.APIConnectionError):
            return ModelServiceUnavailable(
                f"cannot reach the Anthropic API at {self._model_settings.resolved_base_url} for {doing_what}",
                operator_hint="check the network and the egress rules; queued papers are kept",
            )
        if not isinstance(api_error, sdk.APIStatusError):
            return ModelServiceUnavailable(f"the Anthropic SDK failed during {doing_what}: {type(api_error).__name__}")
        status_code = api_error.status_code
        error_summary = f"HTTP {status_code} ({_error_type(api_error)}) for {doing_what}"
        if status_code in (401, 403):
            return ModelCredentialsRejected(
                f"the Anthropic API refused the key: {error_summary}",
                operator_hint=f"check the key of [{self._model_label}] (api_key_file or "
                f"{API_KEY_ENVIRONMENT_VARIABLE}) and its workspace's access to {self._model_settings.model}",
            )
        if status_code == 402:
            return ModelCredentialsRejected(
                f"the Anthropic API refused the request for billing reasons: {error_summary}",
                operator_hint="check the organization's credits and billing in the Claude Console",
            )
        if status_code == 429:
            return ModelServiceUnavailable(
                f"the Anthropic API is rate-limiting: {error_summary}",
                retry_after_seconds=_retry_after_seconds(api_error),
            )
        if status_code >= 500:  # 500, 504, 529 overloaded
            return ModelServiceUnavailable(f"the Anthropic API is unavailable: {error_summary}")
        api_message = redact_api_keys(str(getattr(api_error, "message", "")))[:MAXIMUM_API_MESSAGE_CHARACTERS]
        return ModelRequestRejected(f"the Anthropic API rejected {doing_what}: {error_summary}: {api_message}")


def build_messages_request(
    request: StructuredRequest, model_id: str, *, refusal_fallback: str = REFUSAL_FALLBACK_OFF
) -> dict[str, Any]:
    """The exact Messages API parameters: one system prompt, one user message, a transformed schema, limits, and
    with `refusal_fallback = "default"` the provider's server-side fallback. Never any tools."""
    transform_schema = load_anthropic_sdk().transform_schema
    output_schema = request.output_schema
    if may_cut_arrays_short(model_id):
        output_schema = with_item_end_property(output_schema)
    output_config: dict[str, Any] = {
        "format": {"type": "json_schema", "schema": transform_schema(output_schema)},
    }
    effort = request.reasoning_effort
    if effort == REASONING_EFFORT_SERVER_DEFAULT:
        effort = LATER_MODEL_DEFAULT_EFFORTS.get(model_id, effort)
    if effort != REASONING_EFFORT_SERVER_DEFAULT:
        output_config["effort"] = effort
    request_parameters: dict[str, Any] = {
        "model": model_id,
        "max_tokens": request.max_output_tokens,
        "system": request.system_prompt,
        "messages": [{"role": "user", "content": request.user_message}],  # a fresh context for every call
        "output_config": output_config,
    }
    if refusal_fallback == REFUSAL_FALLBACK_DEFAULT:
        request_parameters[FALLBACKS_PARAMETER] = "default"
        request_parameters["betas"] = [SERVER_SIDE_FALLBACK_BETA]
    if {"tools", "tool_choice", "mcp_servers"} & request_parameters.keys():  # explicit check: survives `python -O`
        raise RuntimeError("model requests must never carry tools")
    return request_parameters


def _provider_batch(message_batch: Any) -> ProviderBatch:
    request_counts = message_batch.request_counts
    return ProviderBatch(
        provider_batch_id=str(message_batch.id),
        processing_status=str(message_batch.processing_status),
        created_at=message_batch.created_at,
        expires_at=message_batch.expires_at,
        request_total=sum(
            int(getattr(request_counts, count_name, 0) or 0)
            for count_name in ("processing", "succeeded", "errored", "canceled", "expired")
        ),
    )


def _token_usage(usage_like: Any) -> TokenUsage:
    """TokenUsage from a message's `usage` or one `usage.iterations` entry."""
    return TokenUsage(
        input_tokens=getattr(usage_like, "input_tokens", None),
        output_tokens=getattr(usage_like, "output_tokens", None),
        cache_read_tokens=getattr(usage_like, "cache_read_input_tokens", None) or 0,
        cache_write_tokens=getattr(usage_like, "cache_creation_input_tokens", None) or 0,
    )


def _api_version() -> str:
    try:
        return str(importlib.import_module("anthropic._constants").ANTHROPIC_API_VERSION)
    except (ImportError, AttributeError):
        return "unknown"


def _error_type(api_error: Any) -> str:
    body = getattr(api_error, "body", None)
    if isinstance(body, dict):
        error_object = body.get("error")
        if isinstance(error_object, dict) and isinstance(error_object.get("type"), str):
            return str(error_object["type"])
    return type(api_error).__name__


def _retry_after_seconds(api_error: Any) -> float | None:
    response = getattr(api_error, "response", None)
    raw_value = response.headers.get("retry-after") if response is not None else None
    try:
        return max(float(raw_value), 0.0) if raw_value is not None else None
    except ValueError:
        return None
