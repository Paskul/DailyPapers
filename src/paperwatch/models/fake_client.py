"""Deterministic stand-in for a model backend (the `fake` backend), used by tests and the offline vertical slice.

It answers a role with the answer builder it was given for that role (the evidence-reading roles pass theirs in from
paperwatch.roles.fake_answers), and every other role with the smallest JSON instance that satisfies its output
schema, so new roles work with the fake without extra code. Tests can script answers per role (including invalid ones) to
exercise validation, repair, and failure paths through the real role pipeline. A scripted answer is
    a string                          the same final answer every time,
    a list of strings or callables    one per call, in order; the last one repeats,
    a callable(request) -> string     computed from the request (e.g. from request.role_input).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from typing import Any

from paperwatch.config import BACKEND_FAKE, LOCAL_DEFAULT_CONTEXT_WINDOW_TOKENS
from paperwatch.models.types import (
    BackendCheck,
    BackendDescription,
    CheckStatus,
    ModelCapabilities,
    StopReason,
    StructuredRequest,
    StructuredResponse,
    TokenUsage,
)

AnswerFunction = Callable[[StructuredRequest], str]
# Builds a valid answer object from a role's input; the fake serializes it as the final answer.
AnswerBuilder = Callable[[Mapping[str, Any]], dict[str, Any]]
ScriptedAnswer = str | AnswerFunction | list[str | AnswerFunction]

FAKE_MODEL_IDENTITY = "fake-model (no weights)"
FAKE_BACKEND_BUILD = "fake-build"
FAKE_CAPABILITIES = ModelCapabilities(
    context_window_tokens=LOCAL_DEFAULT_CONTEXT_WINDOW_TOKENS,
    max_output_tokens=LOCAL_DEFAULT_CONTEXT_WINDOW_TOKENS,
    max_concurrent_requests=1,
    reasoning_levels=("low", "medium", "xhigh"),
    hosted=False,
)


NO_TOKENS = TokenUsage(input_tokens=0, output_tokens=0)


class FakeModelClient:
    def __init__(
        self,
        canned_final_answers_by_role: dict[str, ScriptedAnswer] | None = None,
        *,
        answer_builders_by_role: Mapping[str, AnswerBuilder] | None = None,
        response_delay_seconds: float = 0.0,
        capabilities: ModelCapabilities = FAKE_CAPABILITIES,
        usage_per_call: TokenUsage = NO_TOKENS,
    ) -> None:
        """`canned_final_answers_by_role` scripts answers per role and wins over `answer_builders_by_role`.
        `capabilities` lets a test pose as another kind of model (a hosted one with a price, a small context), and
        `usage_per_call` is the usage every answer reports."""
        self._answer_builders_by_role = dict(answer_builders_by_role or {})
        self._canned_final_answers_by_role = {
            role_name: (list(answer) if isinstance(answer, list) else answer)
            for role_name, answer in (canned_final_answers_by_role or {}).items()
        }
        self._response_delay_seconds = response_delay_seconds  # simulates a slow model in crash/lease tests
        self._capabilities = capabilities
        self._usage_per_call = usage_per_call
        self.received_requests: list[StructuredRequest] = []  # lets tests count inference calls

    def describe(self) -> BackendDescription:
        return BackendDescription(
            backend_name=BACKEND_FAKE,
            model_id=FAKE_MODEL_IDENTITY,
            build=FAKE_BACKEND_BUILD,
            hosted=self._capabilities.hosted,
            endpoint="(in process)",
        )

    def capabilities(self) -> ModelCapabilities:
        return self._capabilities

    def check_health(self) -> None:
        return None

    def diagnose(self) -> list[BackendCheck]:
        return [BackendCheck("offline fake", CheckStatus.WARN, "the offline fake backend answers; no real model runs")]

    def complete(self, request: StructuredRequest) -> StructuredResponse:
        self.received_requests.append(request)
        if self._response_delay_seconds > 0:
            time.sleep(self._response_delay_seconds)
        final_answer_text = self._next_final_answer(request)
        return StructuredResponse(
            final_answer_text=final_answer_text,
            reasoning_text="(fake reasoning)",
            stop=StopReason.COMPLETE,
            usage=self._usage_per_call,
            model_identity=FAKE_MODEL_IDENTITY,
            backend_build=FAKE_BACKEND_BUILD,
            duration_seconds=0.0,
        )

    def requests_for_role(self, role_name: str) -> list[StructuredRequest]:
        return [request for request in self.received_requests if request.role_name == role_name]

    def _next_final_answer(self, request: StructuredRequest) -> str:
        scripted_answer = self._canned_final_answers_by_role.get(request.role_name)
        if isinstance(scripted_answer, list):
            scripted_answer = scripted_answer.pop(0) if len(scripted_answer) > 1 else scripted_answer[0]
        if callable(scripted_answer):
            return scripted_answer(request)
        if isinstance(scripted_answer, str):
            return scripted_answer
        answer_builder = self._answer_builders_by_role.get(request.role_name)
        if answer_builder is not None and request.role_input is not None:
            return json.dumps(answer_builder(request.role_input), ensure_ascii=False)
        return json.dumps(build_minimal_instance_for_schema(request.output_schema))


def build_minimal_instance_for_schema(schema: dict[str, Any]) -> Any:
    """Smallest value satisfying the subset of JSON Schema the role schemas use."""
    if "const" in schema:
        return schema["const"]
    if "enum" in schema:
        return schema["enum"][0]
    schema_type = schema.get("type")
    if schema_type == "object":
        return {
            property_name: build_minimal_instance_for_schema(schema["properties"][property_name])
            for property_name in schema.get("required", [])
        }
    if schema_type == "array":
        return [build_minimal_instance_for_schema(schema.get("items", {})) for _ in range(schema.get("minItems", 0))]
    if schema_type == "string":
        minimum_length = schema.get("minLength", 0)
        return ("fake text " * (1 + minimum_length // 10))[: max(minimum_length, 9)]
    if schema_type == "integer":
        return schema.get("minimum", 0)
    if schema_type == "number":
        return float(schema.get("minimum", 0))
    if schema_type == "boolean":
        return False
    return None
