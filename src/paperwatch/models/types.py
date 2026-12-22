"""The contract between paperwatch and any model backend: the local llama.cpp server, the Anthropic API, or the fake
used in tests.

A role never talks HTTP. It builds a StructuredRequest; a ModelBackend turns it into exactly one fresh two-message
conversation (system + user) whose answer must follow the role's JSON schema, and returns a StructuredResponse with
the final answer separated from any reasoning. Nothing in this module knows a particular backend.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol


class StopReason(StrEnum):
    """Why the backend stopped generating."""

    COMPLETE = "complete"  # the answer is finished
    LENGTH = "length"  # the output-token limit cut the answer off
    REFUSAL = "refusal"  # the model declined the request; the answer is not an attempt at the schema
    UNUSABLE = "unusable"  # ended any other way: there is no answer to read (StructuredResponse.unusable_because)


@dataclass(frozen=True)
class StructuredRequest:
    role_name: str
    system_prompt: str
    user_message: str
    output_schema_name: str
    output_schema: dict[str, Any]  # JSON Schema; the backend constrains decoding to it where it can
    max_output_tokens: int  # hard limit, reasoning included
    timeout_seconds: float  # hard limit for the whole request
    reasoning_effort: str  # config.REASONING_EFFORT_SERVER_DEFAULT (send none) or one of the backend's levels
    # The plain data the user message was rendered from. NEVER sent to a backend (real backends send only the two
    # messages); the offline fake uses it to build valid answers (paperwatch.roles.fake_answers).
    role_input: Mapping[str, Any] | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class TokenUsage:
    """Tokens of one request as the backend counted them; None where a backend reports nothing."""

    input_tokens: int | None = None  # prompt tokens processed without a cache
    output_tokens: int | None = None  # generated tokens, reasoning included
    cache_read_tokens: int | None = None  # prompt tokens served from the backend's prompt cache
    cache_write_tokens: int | None = None  # prompt tokens written to the backend's prompt cache

    @property
    def prompt_tokens_in_total(self) -> int:
        return (self.input_tokens or 0) + (self.cache_read_tokens or 0) + (self.cache_write_tokens or 0)


@dataclass(frozen=True)
class ModelAttempt:
    """One model's attempt within a single request: a hosted provider can answer a declined request with another
    of its models (server-side fallback)."""

    model_identity: str
    usage: TokenUsage
    declined: bool  # True: this model declined and handed over (or, for the last attempt, the refusal stands)


@dataclass(frozen=True)
class FallbackRecord:
    """A request on which the provider's fallback ran: which model was asked, why it declined, every attempt."""

    requested_model: str
    trigger_category: str | None  # the declining model's refusal category; None when the provider names none
    attempts: tuple[ModelAttempt, ...]


@dataclass(frozen=True)
class CallCost:
    """What a request cost, priced per attempt at each model's own price."""

    usd: float
    price_assumed: bool = False  # an answering model had no known price and was priced as the configured one


@dataclass(frozen=True)
class StructuredResponse:
    final_answer_text: str  # what the model answered, with any reasoning removed
    reasoning_text: str  # kept for debugging only; never parsed as the answer
    stop: StopReason
    usage: TokenUsage
    model_identity: str  # as reported, e.g. "qwen-local (Qwen3.8-27B-Q8_0.gguf)" or "claude-opus-5-5"
    backend_build: str  # server build or API version, as reported
    duration_seconds: float
    refusal_category: str | None = None  # set only for StopReason.REFUSAL, when the backend names one
    unusable_because: str | None = None  # set only for StopReason.UNUSABLE: the backend's own stop reason
    fallback: FallbackRecord | None = None  # set when the provider's fallback ran during this request
    cost: CallCost | None = None  # set by a backend that prices its own attempts; otherwise priced from `usage`
    # Backend-specific measurements, never inputs to a decision (llama.cpp: prompt and generation seconds, draft
    # tokens). Keys are the constants in BACKEND_METRIC_NAMES.
    backend_metrics: Mapping[str, float] = field(default_factory=dict)


# Names of the backend metrics paperwatch records in model_calls (other keys are ignored).
METRIC_PROMPT_SECONDS = "prompt_seconds"
METRIC_GENERATION_SECONDS = "generation_seconds"
METRIC_DRAFT_TOKENS = "draft_tokens"
METRIC_DRAFT_TOKENS_ACCEPTED = "draft_tokens_accepted"
BACKEND_METRIC_NAMES = (
    METRIC_PROMPT_SECONDS,
    METRIC_GENERATION_SECONDS,
    METRIC_DRAFT_TOKENS,
    METRIC_DRAFT_TOKENS_ACCEPTED,
)


@dataclass(frozen=True)
class ModelPrice:
    """USD per million tokens. A provider with a long-prompt tier charges the `long_prompt_*` prices for a whole
    request whose prompt exceeds `long_prompt_threshold_tokens`."""

    input_usd_per_mtok: float
    output_usd_per_mtok: float
    cache_read_usd_per_mtok: float
    cache_write_usd_per_mtok: float  # the 5-minute cache write
    long_prompt_threshold_tokens: int | None = None
    long_prompt_price: ModelPrice | None = None

    def cost_usd(self, usage: TokenUsage) -> float:
        """The price of one request. Missing counts are zero."""
        price = self
        if (
            self.long_prompt_threshold_tokens is not None
            and self.long_prompt_price is not None
            and usage.prompt_tokens_in_total > self.long_prompt_threshold_tokens
        ):
            price = self.long_prompt_price
        return (
            (usage.input_tokens or 0) * price.input_usd_per_mtok
            + (usage.output_tokens or 0) * price.output_usd_per_mtok
            + (usage.cache_read_tokens or 0) * price.cache_read_usd_per_mtok
            + (usage.cache_write_tokens or 0) * price.cache_write_usd_per_mtok
        ) / 1_000_000


@dataclass(frozen=True)
class ModelCapabilities:
    context_window_tokens: int  # prompt and output together, as paperwatch may rely on it
    max_output_tokens: int  # the largest output limit one request may ask for
    max_concurrent_requests: int  # requests paperwatch may run at once on this model
    reasoning_levels: tuple[str, ...]  # effort values the backend accepts; empty: not known without asking it
    hosted: bool  # True: requests leave this machine for a service run by someone else
    price: ModelPrice | None = None  # None: the backend does not charge per token


@dataclass(frozen=True)
class BackendDescription:
    backend_name: str  # "llama_cpp", "anthropic", "fake"
    model_id: str  # the model the backend is asked for
    build: str  # server build or API version; "unknown" when not reported
    hosted: bool
    endpoint: str  # where requests go, without credentials


class CheckStatus(StrEnum):
    PASS = "PASS"  # noqa: S105 (a check verdict, not a password)
    WARN = "WARN"
    FAIL = "FAIL"
    SKIP = "SKIP"


@dataclass(frozen=True)
class BackendCheck:
    """One backend-specific check for `paperwatch doctor`."""

    check_name: str
    status: CheckStatus
    detail: str
    hint: str | None = None


class ModelBackend(Protocol):
    def describe(self) -> BackendDescription:
        """Backend name, model id, build, and whether it is hosted. Never contacts the model."""

    def capabilities(self) -> ModelCapabilities:
        """Context window, output limit, concurrency, reasoning levels, price. Never contacts the model."""

    def check_health(self) -> None:
        """Return if the backend is ready; raise ModelServiceUnavailable otherwise. Cheap and never billed."""

    def diagnose(self) -> list[BackendCheck]:
        """The backend's own checks for `paperwatch doctor` (for llama.cpp: alias served, context per slot, no
        tools). Never billed."""

    def complete(self, request: StructuredRequest) -> StructuredResponse:
        """One inference request. Raises ModelServiceUnavailable, ModelCallTimedOut, ModelRequestRejected, or
        ConfigurationError. A cut-off or refused answer is returned with its `stop`; JSON parsing and schema
        validation happen in the role layer."""
