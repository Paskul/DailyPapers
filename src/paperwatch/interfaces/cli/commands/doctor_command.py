"""`paperwatch doctor`: check every component the unattended service depends on, and name what is broken.

Models: every configured model (`[model]` and each `[models.<name>]`) is listed with its backend, where it runs,
its limits, its price and the roles it runs; then (later checks are skipped once a model is unreachable):
  1. its health check answers (for a hosted model a free model lookup, never billed),
  2. the backend's own diagnosis (local llama.cpp: the served alias, no built-in tools or MCP proxy, the per-slot
     context; hosted: the model is available to the key and its limits are at least what paperwatch assumes),
  3. the reasoning levels the roles ask for are supported,
  4. a short schema-constrained request succeeds, with reasoning returned separately from the final answer. A
     hosted model gets it only with `doctor --live`, because the request is billed.
For a hosted model doctor also states what leaves the machine, and shows the hosted spend against `[spend]`.
Screening: the pinned sentence-embedding model's files match their sha256 hashes, it loads on the CPU,
and it ranks a related sentence above an unrelated one.
The process flags and account of a local model server are checked by `paperwatch access-check`.
Extractor: whether a container runtime and the pinned image are there (without them, papers are read from their
abstracts). Every failed check prints one hint line that says what to do.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import time

from paperwatch.app.context import AppContext
from paperwatch.config import REASONING_EFFORT_SERVER_DEFAULT
from paperwatch.config.removed_settings import describe_retired_settings
from paperwatch.core.errors import PaperwatchError
from paperwatch.core.plurals import count_noun
from paperwatch.interfaces.cli.commands.api_key_file_check import check_api_key_files
from paperwatch.interfaces.cli.commands.check_results import FAIL, PASS, SKIP, WARN, CheckResult, print_check_results
from paperwatch.interfaces.cli.commands.dashboard_sign_in_check import check_dashboard_sign_in
from paperwatch.interfaces.cli.commands.home_privacy_check import check_home_privacy
from paperwatch.interfaces.cli.commands.model_overview import (
    any_hosted_model,
    describe_hosted_spend,
    describe_model,
    hosted_disclosure,
    read_current_hosted_spend,
    roles_run_by_model,
)
from paperwatch.interfaces.cli.commands.provider_pause_lines import check_provider_pauses
from paperwatch.models.registry import RegisteredModel
from paperwatch.models.text_embedders import EMBEDDING_BACKEND_HASHING, load_text_embedder
from paperwatch.pipeline.fulltext.sandboxed_extractor import (
    check_extractor_runtime_answers_and_has_image,
    describe_extractor_readiness,
)
from paperwatch.roles.base import resolve_reasoning_effort, run_role_once
from paperwatch.roles.healthcheck import HEALTHCHECK_ROLE
from paperwatch.storage.database import read_application_id, read_journal_mode, read_schema_version
from paperwatch.storage.schema import APPLICATION_ID, SCHEMA_VERSION


def run_doctor_command(app: AppContext, arguments: argparse.Namespace) -> int:
    check_results = [
        *_check_configuration_and_paths(app),
        *check_home_privacy(app),
        *_check_database(app),
        *_check_screening_embedder(app),
        *_check_extractor(app),
        *check_api_key_files(app),
        *check_provider_pauses(app.connection),
        *check_dashboard_sign_in(app),
        *_check_models(app, send_billed_requests=getattr(arguments, "live", False)),
    ]
    return print_check_results([_with_hint_if_failed(result) for result in check_results], "doctor")


# What to do about a failed check whose failure carries no hint of its own, by component.
DEFAULT_FAILURE_HINTS = {
    "config": "fix the setting named above in config.toml (or settings/paperwatch.toml, then ./setup.sh)",
    "paths": "run `paperwatch init` to create the directories, or fix their owner and permissions",
    "database": "run `paperwatch init` (it creates or upgrades the database); keep a backup of state/ first",
    "screening": (
        "run `paperwatch embedder install` (it downloads and verifies the pinned screening model), "
        "or deploy/install_embedding_model.sh"
    ),
    "model-server": "start the model server named by [model] base_url, then run `paperwatch doctor` again",
    "model-output": "the model answered but not as required: check the model alias and the server's chat template",
    "topics": "fix the topic named above with `paperwatch topic edit`, or fix the topics file and run "
    "`paperwatch topic apply FILE`",
}
GENERIC_FAILURE_HINT = "see the message above; `paperwatch status` shows the recent failures"


def _with_hint_if_failed(result: CheckResult) -> CheckResult:
    if result.verdict != FAIL or result.hint or (result.failure is not None and result.failure.operator_hint):
        return result
    return dataclasses.replace(result, hint=DEFAULT_FAILURE_HINTS.get(result.component, GENERIC_FAILURE_HINT))


def _check_extractor(app: AppContext) -> list[CheckResult]:
    readiness = describe_extractor_readiness(app.config.extractor)
    if readiness.ready:  # configured: now ask the runtime whether it answers and has the image
        readiness = check_extractor_runtime_answers_and_has_image(app.config.extractor)
    return [
        CheckResult("extractor", "sandbox", PASS if readiness.ready else WARN, readiness.detail, hint=readiness.hint)
    ]


def _check_configuration_and_paths(app: AppContext) -> list[CheckResult]:
    app_config = app.config
    results = [CheckResult("config", "load", PASS, f"{app_config.home_dir / 'config.toml'} is valid")]
    if app_config.retired_settings:
        results.append(
            CheckResult("config", "old settings", PASS, describe_retired_settings(app_config.retired_settings))
        )
    results.append(
        CheckResult(
            "config",
            "time zone",
            PASS,
            f"report time zone {app_config.report.timezone} (report days, collection times and spend periods)",
        )
    )
    active_topics = app.load_active_topics()
    results.append(
        CheckResult(
            "topics",
            "active topics",
            PASS if active_topics else WARN,
            f"{count_noun(len(active_topics), 'active topic')}: {', '.join(topic.topic_key for topic in active_topics)}"
            if active_topics
            else "no active topic; add one with `paperwatch topic add` or `paperwatch topic apply FILE`",
        )
    )
    if app_config.output_dir.resolve() in app_config.state_dir.resolve().parents:
        results.append(
            CheckResult(
                "paths", "state location", WARN, "state_dir is inside output_dir; keep the database out of synced notes"
            )
        )
    for directory_label, directory_path in (("state_dir", app_config.state_dir), ("output_dir", app_config.output_dir)):
        is_writable = directory_path.is_dir() and os.access(directory_path, os.W_OK)
        results.append(
            CheckResult(
                "paths",
                directory_label,
                PASS if is_writable else FAIL,
                f"{directory_path} {'is writable' if is_writable else 'is missing or not writable'}",
            )
        )
    return results


def _check_database(app: AppContext) -> list[CheckResult]:
    journal_mode = read_journal_mode(app.connection)
    schema_version = read_schema_version(app.connection)
    is_paperwatch_database = read_application_id(app.connection) == APPLICATION_ID
    return [
        CheckResult(
            "database",
            "schema",
            PASS if is_paperwatch_database and schema_version == SCHEMA_VERSION else FAIL,
            f"{'paperwatch' if is_paperwatch_database else 'not a paperwatch'} database, schema version "
            f"{schema_version} (expected {SCHEMA_VERSION})",
        ),
        CheckResult("database", "journal mode", PASS if journal_mode == "wal" else WARN, journal_mode),
    ]


SCREENING_PROBE_QUESTION = "Can a runtime monitor stop a robot before it collides with a person?"
SCREENING_PROBE_RELATED_TEXT = "Runtime verification of mobile robot motion plans with human safety constraints."
SCREENING_PROBE_UNRELATED_TEXT = "A survey of medieval grain prices in northern European market towns."


def _check_screening_embedder(app: AppContext) -> list[CheckResult]:
    component = "screening"
    if app.config.screening.embedding_backend == EMBEDDING_BACKEND_HASHING:
        return [
            CheckResult(
                component,
                "embedding model",
                WARN,
                "the offline word-hashing test embedder is "
                'configured; set screening.embedding_backend = "onnx" for real screening',
            )
        ]
    try:
        loading_started = time.monotonic()
        embedder = load_text_embedder(app.config.screening, app.config.embedding_model_dir)
        probe_vectors = embedder.embed_texts(
            [
                embedder.prepare_query_text(SCREENING_PROBE_QUESTION),
                SCREENING_PROBE_RELATED_TEXT,
                SCREENING_PROBE_UNRELATED_TEXT,
            ]
        )
        seconds_taken = time.monotonic() - loading_started
    except PaperwatchError as embedder_failure:
        return [CheckResult(component, "embedding model", FAIL, str(embedder_failure), embedder_failure)]
    related_similarity = float(probe_vectors[0] @ probe_vectors[1])
    unrelated_similarity = float(probe_vectors[0] @ probe_vectors[2])
    ranks_sensibly = related_similarity > unrelated_similarity
    return [
        CheckResult(
            component,
            "embedding model",
            PASS if ranks_sensibly else FAIL,
            f"{embedder.identity} ({embedder.dimensions} dimensions) verified and loaded in "
            f"{seconds_taken:.1f} s; probe cosine related {related_similarity:.2f} vs unrelated "
            f"{unrelated_similarity:.2f}",
        )
    ]


def _check_models(app: AppContext, *, send_billed_requests: bool) -> list[CheckResult]:
    results: list[CheckResult] = []
    for model in app.model_registry.models:
        results += _check_one_model(app, model, send_billed_requests=send_billed_requests)
    if any_hosted_model(app):
        results.append(
            CheckResult(
                "spend",
                "hosted spend",
                PASS,
                describe_hosted_spend(app, read_current_hosted_spend(app)),
                hint="a hosted call is refused, and its work waits, once a limit is reached",
            )
        )
    else:
        results.append(
            CheckResult(
                "privacy",
                "hosted models",
                PASS,
                "off ([privacy] allow_hosted_models = false): no prompt or paper text is sent to a hosted service",
            )
        )
    return results


def _check_one_model(app: AppContext, model: RegisteredModel, *, send_billed_requests: bool) -> list[CheckResult]:
    component = model.service_name
    role_names = roles_run_by_model(app, model.name)
    capabilities = model.backend.capabilities()
    results = [
        CheckResult(component, "configuration", PASS, describe_model(model, role_names, connection=app.connection))
    ]
    if capabilities.hosted:
        results.append(CheckResult(component, "what leaves this machine", WARN, hosted_disclosure(role_names)))

    try:
        model.backend.check_health()
    except PaperwatchError as health_failure:
        results.append(CheckResult(component, "health", FAIL, str(health_failure), health_failure))
        for skipped_check_name in ("diagnosis", "structured request"):
            results.append(CheckResult(component, skipped_check_name, SKIP, "skipped because the model is unreachable"))
        return results
    results.append(CheckResult(component, "health", PASS, f"answers at {model.backend.describe().endpoint}"))

    for backend_check in model.backend.diagnose():
        results.append(
            CheckResult(
                component,
                backend_check.check_name,
                str(backend_check.status),
                backend_check.detail,
                hint=backend_check.hint,
            )
        )
    results.append(_check_reasoning_levels(app, model, role_names))

    if capabilities.hosted and not send_billed_requests:
        results.append(
            CheckResult(
                component,
                "structured request",
                SKIP,
                "not sent: a request to a hosted model is billed; run `paperwatch doctor --live` to send one",
            )
        )
        return results
    try:
        role_result = run_role_once(
            role_definition=HEALTHCHECK_ROLE,
            role_input={},
            model_call_settings=app.model_call_settings,
            model_registry=app.model_registry.routing_every_role_to(model.name),
            connection=app.connection,
        )
    except PaperwatchError as request_failure:
        results.append(CheckResult(component, "structured request", FAIL, str(request_failure), request_failure))
        return results
    model_response = role_result.model_response
    results.append(
        CheckResult(
            component,
            "structured request",
            PASS,
            f"schema-constrained answer validated in {model_response.duration_seconds:.1f} s "
            f"({model_response.usage.output_tokens} output tokens) from {model_response.model_identity}",
        )
    )
    if not capabilities.hosted:  # a hosted API may keep its reasoning to itself; a local server should return it
        results.append(
            CheckResult(
                component,
                "reasoning output",
                PASS if model_response.reasoning_text else WARN,
                f"reasoning returned separately ({len(model_response.reasoning_text)} characters) and excluded "
                "from the parsed answer"
                if model_response.reasoning_text
                else "no reasoning text returned; is the server running with --reasoning on?",
            )
        )
    return results


def _check_reasoning_levels(app: AppContext, model: RegisteredModel, role_names: tuple[str, ...]) -> CheckResult:
    supported_levels = model.backend.capabilities().reasoning_levels  # known once diagnose() asked the backend
    unsupported_role_levels = [
        f"{role_name}={effort}"
        for role_name in role_names
        if (effort := resolve_reasoning_effort(model, app.config.role_limits[role_name]))
        != REASONING_EFFORT_SERVER_DEFAULT
        and supported_levels
        and effort not in supported_levels
    ]
    return CheckResult(
        model.service_name,
        "reasoning levels",
        WARN if unsupported_role_levels else PASS,
        f"unsupported ({', '.join(supported_levels)}): {', '.join(unsupported_role_levels)}"
        if unsupported_role_levels
        else f"supports {', '.join(supported_levels) or 'unspecified levels'}",
    )
