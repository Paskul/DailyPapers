"""The hosted Anthropic backend against a local fake of the Messages API, through the real `anthropic` SDK."""

from __future__ import annotations

import importlib
import json
import sqlite3
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from conftest import build_in_process_app
from fake_anthropic_server import FakeAnthropicServer

from paperwatch.config import ModelSettings
from paperwatch.core.clock import utc_now
from paperwatch.core.errors import (
    ConfigurationError,
    ModelCredentialsRejected,
    ModelOutputInvalid,
    ModelOutputRejectedAfterRepair,
    ModelOutputTruncated,
    ModelRefusedRequest,
    ModelServiceUnavailable,
)
from paperwatch.models import anthropic_backend
from paperwatch.models.anthropic_backend import (
    INSTALL_HINT,
    STREAMING_OUTPUT_TOKEN_THRESHOLD,
    AnthropicBackend,
)
from paperwatch.models.anthropic_models import anthropic_model_capabilities
from paperwatch.models.types import CheckStatus, StopReason, StructuredRequest
from paperwatch.roles.base import run_role_once, run_role_with_one_repair
from paperwatch.roles.comparison import COMPARISON_ROLE
from paperwatch.roles.healthcheck import (
    HEALTHCHECK_EXPECTED_FINAL_ANSWER,
    HEALTHCHECK_OUTPUT_SCHEMA,
    HEALTHCHECK_ROLE,
)
from paperwatch.roles.research import RESEARCH_ROLE
from paperwatch.roles.reviewer import REVIEWER_ROLE
from paperwatch.roles.section_reader import SECTION_READER_ROLE
from paperwatch.roles.topic_assessor import TOPIC_ASSESSOR_ROLE
from paperwatch.roles.writer import WRITER_ROLE
from paperwatch.storage.service_health import read_service_health_state

DUMMY_API_KEY = "sk-ant-test-dummy-key-0000"
MODEL_ID = "claude-sonnet-5-5"


@pytest.fixture
def fake_server() -> Iterator[FakeAnthropicServer]:
    with FakeAnthropicServer() as server:
        yield server


@pytest.fixture
def api_key_file(tmp_path: Path) -> Path:
    key_file = tmp_path / "anthropic.key"
    key_file.write_text(DUMMY_API_KEY + "\n", encoding="utf-8")
    key_file.chmod(0o600)  # the backend reads only a key file private to this account
    return key_file


def build_backend(
    fake_server: FakeAnthropicServer, api_key_file: Path | None, *, sdk_max_retries: int = 0, **settings: Any
) -> AnthropicBackend:
    return AnthropicBackend(
        ModelSettings(**{"backend": "anthropic", "model": MODEL_ID, "base_url": fake_server.base_url, **settings}),
        model_label="models.hosted",
        api_key_file=api_key_file,
        sdk_max_retries=sdk_max_retries,
        read_environment=lambda variable_name: None,
    )


def build_request(**changes: Any) -> StructuredRequest:
    request_fields: dict[str, Any] = {
        "role_name": "healthcheck",
        "system_prompt": "Reply only with the requested JSON object.",
        "user_message": "Compute 17 + 25.",
        "output_schema_name": "healthcheck_output",
        "output_schema": HEALTHCHECK_OUTPUT_SCHEMA,
        "max_output_tokens": 2048,
        "timeout_seconds": 30.0,
        "reasoning_effort": "low",
    }
    return StructuredRequest(**{**request_fields, **changes})


@pytest.fixture
def no_sdk_retries_in_built_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    """Backends built by the app get no SDK retries, so a scripted 5xx is answered once and the test stays fast."""

    def build_without_retries(*arguments: Any, **keyword_arguments: Any) -> AnthropicBackend:
        return AnthropicBackend(*arguments, **{**keyword_arguments, "sdk_max_retries": 0})

    monkeypatch.setattr(anthropic_backend, "AnthropicBackend", build_without_retries)


HOSTED_TABLE_TEXT = """[models.hosted]
backend = "anthropic"
model = "{model}"
base_url = "{base_url}"
api_key_file = "{key_file}"

[privacy]
allow_hosted_models = true"""
SPEND_TABLE_TEXT = "[spend]\ndaily_limit_usd = 5.0\nmonthly_limit_usd = 50.0"
HEALTHCHECK_ROLE_TEXT = """[roles.healthcheck]
max_output_tokens = 2048
timeout_seconds = 120
reasoning_effort = "low"
model = "{model_name}\""""


def build_hosted_app(tmp_path: Path, fake_server: FakeAnthropicServer, api_key_file: Path, *, extra: str = ""):
    """An app whose healthcheck role runs on a hosted model that talks to the fake server."""
    return build_in_process_app(
        tmp_path / "home",
        use_configured_model_backend=True,
        config_replacements={
            "[privacy]\nallow_hosted_models = false": HOSTED_TABLE_TEXT.format(
                model=MODEL_ID, base_url=fake_server.base_url, key_file=api_key_file
            )
            + extra,
            "[spend]\ndaily_limit_usd = 0.0\nmonthly_limit_usd = 0.0": SPEND_TABLE_TEXT,
            HEALTHCHECK_ROLE_TEXT.format(model_name="default"): HEALTHCHECK_ROLE_TEXT.format(model_name="hosted"),
        },
    )


def run_healthcheck(app: Any, *, repair: bool = False) -> Any:
    run = run_role_with_one_repair if repair else run_role_once
    return run(
        role_definition=HEALTHCHECK_ROLE,
        role_input={},
        model_call_settings=app.model_call_settings,
        model_registry=app.model_registry,
        connection=app.connection,
    )


def stored_calls(app: Any) -> list[sqlite3.Row]:
    return app.connection.execute("SELECT * FROM model_calls ORDER BY started_at").fetchall()


# ---- the request and the response ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model_id", "input_price", "cache_read_price"),
    [
        ("claude-opus-5-6", 4.0, 0.20),
        ("claude-sonnet-5-6", 2.0, 0.10),
    ],
)
def test_the_5_6_models_need_no_limits_or_prices_in_the_settings(model_id, input_price, cache_read_price):
    capabilities = anthropic_model_capabilities(ModelSettings(backend="anthropic", model=model_id), "model")
    assert (capabilities.context_window_tokens, capabilities.max_output_tokens) == (1_000_000, 128_000)
    assert capabilities.price is not None
    assert (capabilities.price.input_usd_per_mtok, capabilities.price.cache_read_usd_per_mtok) == (
        input_price,
        cache_read_price,
    )


def test_a_normal_request_returns_the_answer_usage_and_identity(fake_server, api_key_file):
    fake_server.include_thinking = True
    response = build_backend(fake_server, api_key_file).complete(build_request())

    assert response.final_answer_text == HEALTHCHECK_EXPECTED_FINAL_ANSWER
    assert response.reasoning_text == "(fake reasoning)"
    assert response.stop == StopReason.COMPLETE
    assert response.refusal_category is None
    assert (
        response.usage.input_tokens,
        response.usage.output_tokens,
        response.usage.cache_read_tokens,
        response.usage.cache_write_tokens,
    ) == (120, 40, 30, 10)
    assert response.model_identity == MODEL_ID
    assert response.backend_build.startswith("api ") and "sdk " in response.backend_build


def test_the_request_carries_one_system_prompt_one_user_message_the_schema_and_no_tools(fake_server, api_key_file):
    build_backend(fake_server, api_key_file).complete(build_request())

    assert len(fake_server.received_message_requests) == 1
    request_body = fake_server.received_message_requests[0]
    assert request_body["model"] == MODEL_ID
    assert request_body["max_tokens"] == 2048
    assert request_body["system"] == "Reply only with the requested JSON object."
    assert request_body["messages"] == [{"role": "user", "content": "Compute 17 + 25."}]
    assert request_body["output_config"]["format"]["type"] == "json_schema"
    assert request_body["output_config"]["format"]["schema"]["properties"]["sum"] == {"type": "integer"}
    assert request_body["output_config"]["effort"] == "low"
    assert not {"tools", "tool_choice", "mcp_servers"} & request_body.keys()
    assert not request_body.get("stream")


def test_the_server_default_effort_sends_no_effort(fake_server, api_key_file):
    build_backend(fake_server, api_key_file).complete(build_request(reasoning_effort="server-default"))

    assert "effort" not in fake_server.received_message_requests[0]["output_config"]


ARRAY_SCHEMA = {
    "type": "object",
    "properties": {
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"claim": {"type": "string"}},
                "required": ["claim"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["findings"],
    "additionalProperties": False,
}


@pytest.mark.parametrize(
    ("model_id", "required", "effort"),
    [("claude-sonnet-5-6", ["claim", "end_of_item"], "medium"), ("claude-sonnet-5-5", ["claim"], None)],
)
def test_only_a_later_model_is_asked_to_close_each_array_item_and_gets_its_effort(model_id, required, effort):
    parameters = anthropic_backend.build_messages_request(
        build_request(output_schema=ARRAY_SCHEMA, reasoning_effort="server-default"), model_id
    )

    sent_schema = parameters["output_config"]["format"]["schema"]
    assert sent_schema["properties"]["findings"]["items"]["required"] == required
    assert parameters["output_config"].get("effort") == effort
    assert "thinking" not in parameters and "temperature" not in parameters


@pytest.mark.parametrize("max_output_tokens", [2048, 32_000])
def test_the_closing_property_never_reaches_the_role(fake_server, api_key_file, max_output_tokens):
    fake_server._choose_final_answer = lambda request_body: '{"findings": [{"claim": "a", "end_of_item": "end"}]}'

    response = build_backend(fake_server, api_key_file, model="claude-opus-5-6").complete(
        build_request(output_schema=ARRAY_SCHEMA, max_output_tokens=max_output_tokens)
    )

    assert json.loads(response.final_answer_text) == {"findings": [{"claim": "a"}]}


def test_the_api_key_travels_in_the_credentials_header(fake_server, api_key_file):
    build_backend(fake_server, api_key_file).complete(build_request())

    assert fake_server.received_message_request_api_keys == [DUMMY_API_KEY]


def test_a_large_output_limit_is_streamed_and_gives_the_same_response(fake_server, api_key_file):
    fake_server.include_thinking = True
    backend = build_backend(fake_server, api_key_file)
    plain_response = backend.complete(build_request())
    streamed_response = backend.complete(build_request(max_output_tokens=STREAMING_OUTPUT_TOKEN_THRESHOLD + 1))

    plain_request, streamed_request = fake_server.received_message_requests
    assert not plain_request.get("stream")
    assert streamed_request["stream"] is True
    assert streamed_response.final_answer_text == plain_response.final_answer_text
    assert streamed_response.reasoning_text == plain_response.reasoning_text
    assert streamed_response.stop == plain_response.stop
    assert streamed_response.usage == plain_response.usage
    assert streamed_response.model_identity == plain_response.model_identity


def test_a_streamed_refusal_keeps_its_category(fake_server, api_key_file):
    fake_server.scripted_outcomes = ["refusal"]
    response = build_backend(fake_server, api_key_file).complete(
        build_request(max_output_tokens=STREAMING_OUTPUT_TOKEN_THRESHOLD + 1)
    )

    assert (response.stop, response.refusal_category) == (StopReason.REFUSAL, "cyber")


def test_a_refusal_is_a_response_with_its_category_not_an_error(fake_server, api_key_file):
    fake_server.scripted_outcomes = ["refusal"]
    response = build_backend(fake_server, api_key_file).complete(build_request())

    assert response.stop == StopReason.REFUSAL
    assert response.refusal_category == "cyber"
    assert response.final_answer_text == ""


def test_a_cut_off_answer_is_the_length_stop(fake_server, api_key_file):
    fake_server.scripted_outcomes = ["max_tokens"]
    response = build_backend(fake_server, api_key_file).complete(build_request())

    assert response.stop == StopReason.LENGTH
    assert response.final_answer_text == '{"status": "rea'
    assert response.refusal_category is None


# ---- failures --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("stop_reason", ["schema_enforcement_failed", "pause_turn", "a_reason_added_later"])
@pytest.mark.parametrize("max_output_tokens", [2048, 32_000])  # a plain and a streamed request
def test_an_answer_that_did_not_finish_is_never_read_as_complete(
    fake_server, api_key_file, stop_reason, max_output_tokens
):
    fake_server.scripted_outcomes = [f"stop:{stop_reason}"]

    response = build_backend(fake_server, api_key_file).complete(build_request(max_output_tokens=max_output_tokens))

    assert (response.stop, response.unusable_because) == (StopReason.UNUSABLE, stop_reason)
    assert response.final_answer_text == ""
    assert response.cost is not None
    assert response.cost.usd > 0


def test_a_rejected_key_is_credentials_rejected_and_the_message_never_shows_the_key(fake_server, api_key_file):
    fake_server.scripted_outcomes = ["401"]
    with pytest.raises(ModelCredentialsRejected) as raised:
        build_backend(fake_server, api_key_file).complete(build_request())

    assert raised.value.is_service_outage
    assert DUMMY_API_KEY not in str(raised.value)
    assert DUMMY_API_KEY not in (raised.value.operator_hint or "")
    assert "HTTP 401" in str(raised.value)


def test_a_rate_limit_with_a_long_retry_after_is_not_retried_inside_the_call(fake_server, api_key_file):
    fake_server.scripted_outcomes = ["429", "normal"]
    fake_server.retry_after_seconds = 120
    with pytest.raises(ModelServiceUnavailable) as raised:
        build_backend(fake_server, api_key_file, sdk_max_retries=2).complete(build_request())

    assert raised.value.retry_after_seconds == 120
    assert raised.value.is_service_outage
    assert len(fake_server.received_message_requests) == 1


def test_a_message_call_is_never_retried_by_the_sdk_even_after_a_short_retry_after(fake_server, api_key_file):
    """Every request the provider may bill needs its own spend reservation, so the SDK sends exactly one."""
    fake_server.scripted_outcomes = ["429", "normal"]
    fake_server.retry_after_seconds = 1
    with pytest.raises(ModelServiceUnavailable) as raised:
        build_backend(fake_server, api_key_file, sdk_max_retries=2).complete(build_request())

    assert raised.value.retry_after_seconds == 1
    assert raised.value.request_certainly_unbilled
    assert len(fake_server.received_message_requests) == 1


def test_an_overloaded_api_is_service_unavailable(fake_server, api_key_file):
    fake_server.scripted_outcomes = ["529"]
    with pytest.raises(ModelServiceUnavailable) as raised:
        build_backend(fake_server, api_key_file).complete(build_request())

    assert raised.value.is_service_outage
    assert raised.value.retry_after_seconds is None
    assert "overloaded_error" in str(raised.value)


def test_a_dropped_connection_is_service_unavailable(fake_server, api_key_file):
    fake_server.scripted_outcomes = ["drop"]
    with pytest.raises(ModelServiceUnavailable) as raised:
        build_backend(fake_server, api_key_file).complete(build_request())

    assert raised.value.is_service_outage
    assert "cannot reach the Anthropic API" in str(raised.value)


# ---- health and diagnosis never make a billed request ----------------------------------------------------------------


def test_the_health_check_looks_up_the_model_and_never_sends_a_message(fake_server, api_key_file):
    build_backend(fake_server, api_key_file).check_health()

    assert fake_server.received_model_lookup_paths == [f"/v1/models/{MODEL_ID}"]
    assert fake_server.received_message_requests == []
    assert fake_server.received_message_request_api_keys == []


def test_the_diagnosis_passes_when_the_reported_limits_cover_the_configured_ones(fake_server, api_key_file):
    checks = build_backend(fake_server, api_key_file).diagnose()

    assert {check.check_name: check.status for check in checks} == {
        "model": CheckStatus.PASS,
        "context window": CheckStatus.PASS,
        "output limit": CheckStatus.PASS,
    }
    assert fake_server.received_message_requests == []


def test_the_diagnosis_fails_when_the_api_reports_smaller_limits(fake_server, api_key_file):
    fake_server.model_limits = {"max_input_tokens": 200_000, "max_tokens": 64_000}
    checks = {check.check_name: check for check in build_backend(fake_server, api_key_file).diagnose()}

    assert checks["context window"].status == CheckStatus.FAIL
    assert checks["output limit"].status == CheckStatus.FAIL
    assert "models.hosted" in (checks["output limit"].hint or "")


def test_the_diagnosis_reports_a_rejected_key_as_a_failed_model_check(fake_server, api_key_file):
    fake_server.scripted_model_lookup_outcomes = ["401"]
    checks = build_backend(fake_server, api_key_file).diagnose()

    assert [(check.check_name, check.status) for check in checks] == [("model", CheckStatus.FAIL)]
    assert DUMMY_API_KEY not in checks[0].detail
    assert fake_server.received_message_requests == []


# ---- construction and the key ----------------------------------------------------------------------------------------


def test_a_missing_sdk_is_a_configuration_error_with_the_install_hint(fake_server, api_key_file, monkeypatch):
    real_import_module = importlib.import_module

    def import_module_without_anthropic(name: str, *arguments: Any, **keyword_arguments: Any):
        if name == "anthropic":
            raise ImportError("No module named 'anthropic'")
        return real_import_module(name, *arguments, **keyword_arguments)

    monkeypatch.setattr(importlib, "import_module", import_module_without_anthropic)
    with pytest.raises(ConfigurationError) as raised:
        build_backend(fake_server, api_key_file)

    assert INSTALL_HINT in (raised.value.operator_hint or "")
    assert "uv sync --extra anthropic" in (raised.value.operator_hint or "")


def test_a_missing_key_fails_at_the_first_request_not_at_construction(fake_server):
    backend = build_backend(fake_server, None)  # construction without a key works

    with pytest.raises(ConfigurationError) as raised:
        backend.complete(build_request())

    assert "ANTHROPIC_API_KEY" in (raised.value.operator_hint or "")
    assert fake_server.received_message_requests == []


def test_an_unreadable_key_file_is_a_configuration_error_without_a_request(fake_server, tmp_path):
    with pytest.raises(ConfigurationError):
        build_backend(fake_server, tmp_path / "missing.key").complete(build_request())

    assert fake_server.received_message_requests == []


def test_the_key_is_read_from_the_environment_when_no_file_is_set(fake_server):
    backend = AnthropicBackend(
        ModelSettings(backend="anthropic", model=MODEL_ID, base_url=fake_server.base_url),
        model_label="models.hosted",
        api_key_file=None,
        sdk_max_retries=0,
        read_environment=lambda variable_name: DUMMY_API_KEY if variable_name == "ANTHROPIC_API_KEY" else None,
    )
    backend.complete(build_request())

    assert fake_server.received_message_request_api_keys == [DUMMY_API_KEY]


# ---- through the app: outcomes of a role call ------------------------------------------------------------------------


def test_a_role_call_through_the_app_is_logged_with_tokens_and_cost(
    tmp_path, fake_server, api_key_file, no_sdk_retries_in_built_backends
):
    app = build_hosted_app(tmp_path, fake_server, api_key_file)
    result = run_healthcheck(app)

    assert result.validated_output == {"status": "ready", "sum": 42}
    (call,) = stored_calls(app)
    assert (call["outcome"], call["backend"], call["hosted"], call["model_name"]) == ("ok", "anthropic", 1, "hosted")
    assert (call["input_tokens"], call["output_tokens"], call["cache_read_tokens"], call["cache_write_tokens"]) == (
        120,
        40,
        30,
        10,
    )
    expected_cost = (120 * 2.0 + 40 * 10.0 + 30 * 0.10 + 10 * 2.50) / 1_000_000
    assert call["cost_usd"] == pytest.approx(expected_cost)
    assert call["model_identity"] == MODEL_ID
    app.close()


def test_a_refusal_is_its_own_outcome_and_is_never_repaired(
    tmp_path, fake_server, api_key_file, no_sdk_retries_in_built_backends
):
    fake_server.scripted_outcomes = ["refusal", "normal"]
    app = build_hosted_app(tmp_path, fake_server, api_key_file)

    with pytest.raises(ModelRefusedRequest):
        run_healthcheck(app, repair=True)

    assert len(fake_server.received_message_requests) == 1
    (call,) = stored_calls(app)
    assert (call["outcome"], call["refusal_category"]) == ("refused", "cyber")
    app.close()


def test_a_cut_off_answer_is_recorded_as_truncated_with_its_cost(
    tmp_path, fake_server, api_key_file, no_sdk_retries_in_built_backends
):
    fake_server.scripted_outcomes = ["max_tokens"]
    app = build_hosted_app(tmp_path, fake_server, api_key_file)

    with pytest.raises(ModelOutputTruncated):
        run_healthcheck(app)

    (call,) = stored_calls(app)
    assert call["outcome"] == "truncated"
    assert call["cost_usd"] is not None and call["cost_usd"] > 0
    assert call["output_tokens"] == 40
    app.close()


def test_a_cut_off_answer_gets_one_repair_request(
    tmp_path, fake_server, api_key_file, no_sdk_retries_in_built_backends
):
    fake_server.scripted_outcomes = ["max_tokens", "normal"]
    app = build_hosted_app(tmp_path, fake_server, api_key_file)

    result = run_healthcheck(app, repair=True)

    assert result.validated_output["sum"] == 42
    assert len(fake_server.received_message_requests) == 2
    assert [call["outcome"] for call in stored_calls(app)] == ["truncated", "ok"]
    app.close()


def test_a_rate_limit_pauses_the_model_for_at_least_the_retry_after(
    tmp_path, fake_server, api_key_file, no_sdk_retries_in_built_backends
):
    fake_server.scripted_outcomes = ["429"]
    fake_server.retry_after_seconds = 120
    app = build_hosted_app(tmp_path, fake_server, api_key_file)

    with pytest.raises(ModelServiceUnavailable):
        run_healthcheck(app)

    health_state = read_service_health_state(app.connection, "model:hosted")
    assert health_state.paused_until is not None
    assert health_state.paused_until >= utc_now() + timedelta(seconds=110)
    (call,) = stored_calls(app)
    assert call["outcome"] == "unavailable"

    # while paused, the next call is refused without any request
    with pytest.raises(ModelServiceUnavailable):
        run_healthcheck(app)
    assert len(fake_server.received_message_requests) == 1
    app.close()


def test_an_overloaded_api_pauses_the_model(tmp_path, fake_server, api_key_file, no_sdk_retries_in_built_backends):
    fake_server.scripted_outcomes = ["529"]
    app = build_hosted_app(tmp_path, fake_server, api_key_file)

    with pytest.raises(ModelServiceUnavailable):
        run_healthcheck(app)

    health_state = read_service_health_state(app.connection, "model:hosted")
    assert health_state.paused_until is not None and health_state.paused_until > utc_now()
    assert health_state.consecutive_failures == 1
    app.close()


def test_rejected_credentials_pause_the_model_and_leave_the_key_out_of_the_database(
    tmp_path, fake_server, api_key_file, no_sdk_retries_in_built_backends
):
    fake_server.scripted_outcomes = ["401"]
    app = build_hosted_app(tmp_path, fake_server, api_key_file)

    with pytest.raises(ModelCredentialsRejected):
        run_healthcheck(app)

    assert read_service_health_state(app.connection, "model:hosted").paused_until is not None
    assert_key_is_nowhere_in_the_database(app.connection)
    app.close()


def assert_key_is_nowhere_in_the_database(connection: sqlite3.Connection) -> None:
    table_names = [
        row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    ]
    assert "model_calls" in table_names and "service_state" in table_names
    for table_name in table_names:
        for row in connection.execute(f'SELECT * FROM "{table_name}"').fetchall():  # noqa: S608 (names from sqlite_master)
            for value in tuple(row):
                text = value.decode("utf-8", "replace") if isinstance(value, bytes) else str(value)
                assert DUMMY_API_KEY not in text, f"the API key was stored in {table_name}"


def test_the_api_key_is_never_stored_in_the_database(
    tmp_path, fake_server, api_key_file, no_sdk_retries_in_built_backends
):
    app = build_hosted_app(tmp_path, fake_server, api_key_file)
    run_healthcheck(app)
    fake_server.scripted_outcomes = ["refusal"]
    with pytest.raises(ModelRefusedRequest):
        run_healthcheck(app)

    assert fake_server.received_message_request_api_keys == [DUMMY_API_KEY, DUMMY_API_KEY]
    assert_key_is_nowhere_in_the_database(app.connection)
    app.close()


# ---- the role schemas fit the structured-output limits ---------------------------------------------------------------

MAXIMUM_OPTIONAL_PROPERTIES = 24
MAXIMUM_UNION_TYPED_PROPERTIES = 16
UNSUPPORTED_SCHEMA_KEYWORDS = (
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "maxItems",
    "uniqueItems",
    "oneOf",
    "not",
)
ROLE_DEFINITIONS = (
    HEALTHCHECK_ROLE,
    SECTION_READER_ROLE,
    REVIEWER_ROLE,
    TOPIC_ASSESSOR_ROLE,
    RESEARCH_ROLE,
    COMPARISON_ROLE,
    WRITER_ROLE,
)


def walk_schema(schema: Any, definitions: dict[str, Any], visiting: tuple[str, ...] = ()) -> Iterator[dict[str, Any]]:
    """Every sub-schema, following $ref into $defs; a $ref cycle is yielded as {"recursive_ref": name}."""
    if not isinstance(schema, dict):
        return
    reference = schema.get("$ref")
    if isinstance(reference, str):
        definition_name = reference.rsplit("/", 1)[-1]
        if definition_name in visiting:
            yield {"recursive_ref": definition_name}
            return
        yield from walk_schema(definitions.get(definition_name), definitions, (*visiting, definition_name))
        return
    yield schema
    for property_schema in (schema.get("properties") or {}).values():
        yield from walk_schema(property_schema, definitions, visiting)
    yield from walk_schema(schema.get("items"), definitions, visiting)
    if isinstance(schema.get("additionalProperties"), dict):
        yield from walk_schema(schema["additionalProperties"], definitions, visiting)
    for keyword in ("anyOf", "allOf", "prefixItems"):
        for member_schema in schema.get(keyword) or []:
            yield from walk_schema(member_schema, definitions, visiting)


@pytest.mark.parametrize("role_definition", ROLE_DEFINITIONS, ids=lambda role: role.role_name)
def test_every_role_schema_fits_the_structured_output_limits_after_the_sdk_transform(role_definition):
    transform_schema = importlib.import_module("anthropic").transform_schema
    transformed_schema = transform_schema(role_definition.output_schema)
    definitions = transformed_schema.get("$defs") or {}
    optional_properties = 0
    union_typed_properties = 0
    violations: list[str] = []
    for sub_schema in walk_schema(transformed_schema, definitions):
        if "recursive_ref" in sub_schema:
            violations.append(f"recursive $ref to {sub_schema['recursive_ref']}")
            continue
        for keyword in UNSUPPORTED_SCHEMA_KEYWORDS:
            if keyword in sub_schema:
                violations.append(f"unsupported keyword '{keyword}'")
        if isinstance(sub_schema.get("minItems"), int) and sub_schema["minItems"] > 1:
            violations.append(f"minItems {sub_schema['minItems']} (only 0 and 1 are supported)")
        properties = sub_schema.get("properties")
        if isinstance(properties, dict) and properties:
            if sub_schema.get("additionalProperties") is not False:
                violations.append(
                    f"an object with properties {sorted(properties)[:3]}... lacks additionalProperties: false"
                )
            required_names = set(sub_schema.get("required") or [])
            optional_properties += len(set(properties) - required_names)
            for property_schema in properties.values():
                if isinstance(property_schema, dict) and (
                    isinstance(property_schema.get("type"), list) or "anyOf" in property_schema
                ):
                    union_typed_properties += 1
    if optional_properties > MAXIMUM_OPTIONAL_PROPERTIES:
        violations.append(f"{optional_properties} optional properties (limit {MAXIMUM_OPTIONAL_PROPERTIES})")
    if union_typed_properties > MAXIMUM_UNION_TYPED_PROPERTIES:
        violations.append(f"{union_typed_properties} union-typed properties (limit {MAXIMUM_UNION_TYPED_PROPERTIES})")

    assert not violations, (
        f"role '{role_definition.role_name}' breaks structured-output limits: {sorted(set(violations))}"
    )


# ---- server-side refusal fallback -------------------------------------------------------------------------------------

SONNET_5_5_PER_TOKEN = (2.0e-6, 10.0e-6, 0.10e-6, 2.50e-6)  # input, output, cache read, cache write
OPUS_4_8_PER_TOKEN = (5.0e-6, 25.0e-6, 0.50e-6, 6.25e-6)


def priced(usage: dict[str, int], per_token: tuple[float, float, float, float]) -> float:
    return (
        usage["input_tokens"] * per_token[0]
        + usage["output_tokens"] * per_token[1]
        + usage["cache_read_input_tokens"] * per_token[2]
        + usage["cache_creation_input_tokens"] * per_token[3]
    )


def test_the_fallback_is_requested_on_the_beta_endpoint_by_default_and_never_with_tools(fake_server, api_key_file):
    build_backend(fake_server, api_key_file).complete(build_request())
    [body] = fake_server.received_message_requests
    assert body["fallbacks"] == "default"
    assert fake_server.received_message_request_betas == ["server-side-fallback-2026-07-01"]
    assert not {"tools", "tool_choice", "mcp_servers"} & body.keys()


def test_refusal_fallback_off_sends_neither_the_header_nor_the_parameter(fake_server, api_key_file):
    fake_server.scripted_outcomes = ["fallback"]  # without `fallbacks` the fake answers with a plain refusal
    response = build_backend(fake_server, api_key_file, refusal_fallback="off").complete(build_request())
    [body] = fake_server.received_message_requests
    assert "fallbacks" not in body and fake_server.received_message_request_betas == [None]
    assert response.stop == StopReason.REFUSAL and response.fallback is None


@pytest.mark.parametrize("streamed", [False, True])
def test_a_fallback_served_answer_is_priced_per_attempt_at_each_models_own_price(fake_server, api_key_file, streamed):
    fake_server.scripted_outcomes = ["fallback"]
    request = build_request(max_output_tokens=20_000) if streamed else build_request()
    response = build_backend(fake_server, api_key_file).complete(request)
    assert fake_server.received_message_requests[0].get("stream", False) is streamed
    assert response.stop == StopReason.COMPLETE
    assert response.final_answer_text == HEALTHCHECK_EXPECTED_FINAL_ANSWER  # the fallback block is not answer text
    assert response.model_identity == "claude-opus-4-8"
    assert response.fallback is not None
    assert (response.fallback.requested_model, response.fallback.trigger_category) == (MODEL_ID, "cyber")
    assert [(attempt.model_identity, attempt.declined) for attempt in response.fallback.attempts] == [
        (MODEL_ID, True),
        ("claude-opus-4-8", False),
    ]
    assert response.cost is not None and not response.cost.price_assumed
    assert response.cost.usd == pytest.approx(
        priced(fake_server.declined_attempt_usage, SONNET_5_5_PER_TOKEN) + priced(fake_server.usage, OPUS_4_8_PER_TOKEN)
    )


def test_a_mid_stream_handover_keeps_the_whole_answer_and_names_the_model_that_finished_it(fake_server, api_key_file):
    fake_server.scripted_outcomes = ["fallback_mid_stream"]
    response = build_backend(fake_server, api_key_file).complete(build_request(max_output_tokens=20_000))
    assert response.final_answer_text == HEALTHCHECK_EXPECTED_FINAL_ANSWER
    assert response.model_identity == "claude-opus-4-8"  # message_start named the requested model


def test_an_answering_model_without_a_known_price_is_priced_as_the_configured_model(fake_server, api_key_file):
    fake_server.scripted_outcomes = ["fallback"]
    fake_server.fallback_model = "claude-future-9"
    response = build_backend(fake_server, api_key_file).complete(build_request())
    assert response.cost is not None and response.cost.price_assumed
    assert response.cost.usd == pytest.approx(
        priced(fake_server.declined_attempt_usage, SONNET_5_5_PER_TOKEN)
        + priced(fake_server.usage, SONNET_5_5_PER_TOKEN)
    )


def test_a_fallback_served_call_is_accepted_validated_and_recorded(
    tmp_path, fake_server, api_key_file, no_sdk_retries_in_built_backends
):
    fake_server.scripted_outcomes = ["fallback"]
    app = build_hosted_app(tmp_path, fake_server, api_key_file)
    role_result = run_healthcheck(app)
    assert role_result.validated_output == json.loads(HEALTHCHECK_EXPECTED_FINAL_ANSWER)
    (call,) = stored_calls(app)
    assert (call["outcome"], call["model_identity"], call["requested_model"]) == ("ok", "claude-opus-4-8", MODEL_ID)
    assert (call["fallback_used"], call["fallback_category"], call["price_assumed"]) == (1, "cyber", 0)
    assert call["cost_usd"] == pytest.approx(
        priced(fake_server.declined_attempt_usage, SONNET_5_5_PER_TOKEN)
        + priced(fake_server.usage, OPUS_4_8_PER_TOKEN),
        abs=1e-6,
    )
    app.close()


def test_a_fallback_answer_that_breaks_the_roles_schema_is_still_rejected(
    tmp_path, fake_server, api_key_file, no_sdk_retries_in_built_backends
):
    fake_server.scripted_outcomes = ["fallback"]
    fake_server._choose_final_answer = lambda request_body: json.dumps({"status": "ready", "sum": 42, "extra": 1})
    app = build_hosted_app(tmp_path, fake_server, api_key_file)
    with pytest.raises(ModelOutputInvalid):
        run_healthcheck(app)
    (call,) = stored_calls(app)
    assert (call["outcome"], call["fallback_used"]) == ("invalid_output", 1)
    app.close()


def test_a_refusal_the_fallback_model_shares_is_final_and_recorded_with_both_attempts_priced(
    tmp_path, fake_server, api_key_file, no_sdk_retries_in_built_backends
):
    fake_server.scripted_outcomes = ["fallback_refusal", "normal"]
    app = build_hosted_app(tmp_path, fake_server, api_key_file)
    with pytest.raises(ModelRefusedRequest, match=r"declined by the model \(cyber\)") as raised:
        run_healthcheck(app, repair=True)
    assert not raised.value.is_service_outage and raised.value.ends_job_immediately
    assert len(fake_server.received_message_requests) == 1  # no repair, no retry
    (call,) = stored_calls(app)
    assert (call["outcome"], call["refusal_category"], call["fallback_used"]) == ("refused", "cyber", 1)
    assert call["cost_usd"] > priced(fake_server.declined_attempt_usage, SONNET_5_5_PER_TOKEN)
    assert read_service_health_state(app.connection, "model:hosted").paused_until is None
    app.close()


def test_a_refusal_without_a_category_is_named_as_such(
    tmp_path, fake_server, api_key_file, no_sdk_retries_in_built_backends
):
    fake_server.scripted_outcomes = ["refusal"]
    fake_server.refusal_category = None
    app = build_hosted_app(tmp_path, fake_server, api_key_file)
    with pytest.raises(ModelRefusedRequest, match=r"declined by the model \(no category given\)"):
        run_healthcheck(app)
    (call,) = stored_calls(app)
    assert (call["outcome"], call["refusal_category"], call["fallback_used"]) == ("refused", None, 0)
    app.close()


def test_an_unfinished_answer_is_sent_once_more_and_both_calls_are_counted(tmp_path, fake_server, api_key_file):
    app = build_hosted_app(tmp_path, fake_server, api_key_file)
    fake_server.scripted_outcomes = ["stop:schema_enforcement_failed"]

    run_healthcheck(app, repair=True)

    calls = stored_calls(app)
    assert [call["outcome"] for call in calls] == ["invalid_output", "ok"]
    assert all(call["cost_usd"] > 0 for call in calls)


def test_an_answer_that_never_finishes_ends_after_one_repair(tmp_path, fake_server, api_key_file):
    app = build_hosted_app(tmp_path, fake_server, api_key_file)
    fake_server.scripted_outcomes = ["stop:schema_enforcement_failed"] * 5

    with pytest.raises(ModelOutputRejectedAfterRepair, match="schema_enforcement_failed"):
        run_healthcheck(app, repair=True)

    assert len(fake_server.received_message_requests) == 2
