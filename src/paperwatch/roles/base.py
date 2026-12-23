"""What a model role is, and the single code path that runs one.

A role is plain data: a name, a prompt version, a system prompt, an output JSON Schema, a function that renders the
user message from the role input, and a host-side semantic check (e.g. "only topic ids from the input"). The model
receives plain data and has zero tools.

`run_role_once` is the only place that sends inference requests. It
  1. asks the model registry which model runs the role, and refuses a prompt that would not leave the role's output
     limit (reasoning + final answer) free inside that model's context window ("reserve context space for reasoning
     and the final answer"),
  2. for a hosted model, gives up at once if the call's worst case (models/hosted_call_worst_case.py) cannot fit
     under today's or this month's [spend] limit (SpendLimitReached; nothing is sent),
  3. waits for a free inference slot of that model (models/inference_gate.py: a local model serves one request at a
     time across roles and processes and yields to the report writer's reservation; a hosted one allows its
     max_concurrent_requests),
  4. for a hosted model, decides and reserves the worst case in one write transaction immediately before the request
     (models/spend_limits.py), then sends one fresh-context request with the role's hard time and output limits; the
     reservation is released when the call's cost is logged or the request certainly cost nothing, and kept as an
     unknown outcome otherwise (a timeout, a connection broken after sending, a stop),
  5. treats a refusal as its own outcome (ModelRefusedRequest, never repaired), a cut-off answer as truncated and an
     answer the backend calls unusable as invalid,
     then parses the final answer (never the reasoning) as JSON and validates schema + semantics,
  6. logs the call (role, model, backend, identity, build, tokens, cost, outcome) to `model_calls`, and records it
     in the activity log while it runs (the monitor shows the call in progress, including the wait for a slot).
`run_role_with_repairs` adds bounded repair attempts (`repair_attempts` of the model, 1 by default): an invalid answer
is sent back, in a new fresh context, with its problems listed; when the last repair is invalid too, the job ends
(ModelOutputRejectedAfterRepair).
Roles with a `salvage_answer` (the evidence readers, roles/answer_salvage.py: "fix, then drop") first try to correct an answer that fails only in some list items. The corrected answer must pass the
role's complete checks again. It is used without a repair call when at most half of its items were dropped. After the
last repair call it is used whatever the share, and the earliest corrected answer is the fallback when the repairs fail.
Every correction is logged with the call (model_calls.error_message, outcome ok). The answer as received is kept in
model_calls.answer_text whenever the host rejected or corrected it, so changed checks can be replayed on real answers.
The wait for the model (reservation, lock, request) is an `interruptible_model_wait`, so a worker stop request aborts
it at once instead of waiting for the end of the generation (paperwatch.core.worker_stop).
Persisting the validated output is the caller's job, inside its own lease-checked transaction.
A caller with an overall deadline (the report writer) passes `deadline_monotonic`: the lock wait and the call's time
limit shrink to the time left, and no call starts after the deadline (ModelCallDeadlineExceeded).
"""

from __future__ import annotations

import dataclasses
import functools
import json
import sqlite3
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from jsonschema import Draft202012Validator

from paperwatch.config import REASONING_EFFORT_SERVER_DEFAULT, RoleLimits, SpendSettings, look_up_role_limits
from paperwatch.core.clock import utc_now, utc_now_timestamp
from paperwatch.core.errors import (
    ModelBatchRequestFailed,
    ModelCallDeadlineExceeded,
    ModelOutputInvalid,
    ModelOutputRejectedAfterRepair,
    ModelOutputTruncated,
    ModelPromptExceedsContextBudget,
    ModelRefusedRequest,
    PaperwatchError,
    SpendLimitReached,
)
from paperwatch.core.worker_stop import interruptible_model_wait, wait_for_stop_request
from paperwatch.models.hosted_call_worst_case import worst_case_call_cost_usd
from paperwatch.models.inference_gate import inference_slot_paths, waits_for_report_reservation
from paperwatch.models.inference_lock import hold_one_inference_slot
from paperwatch.models.inference_reservation import wait_while_inference_is_reserved
from paperwatch.models.registry import ModelRegistry, RegisteredModel
from paperwatch.models.service_guard import ensure_model_service_available, record_model_outage
from paperwatch.models.spend_limits import (
    HostedCallToReserve,
    refusal_fallback_price,
    refuse_hosted_call_over_spend_limit,
    reserve_hosted_call_within_spend_limits,
)
from paperwatch.models.types import (
    METRIC_DRAFT_TOKENS,
    METRIC_DRAFT_TOKENS_ACCEPTED,
    METRIC_GENERATION_SECONDS,
    METRIC_PROMPT_SECONDS,
    ModelPrice,
    StopReason,
    StructuredRequest,
    StructuredResponse,
)
from paperwatch.roles.batch_route import (
    BatchCallContext,
    BatchCallSettings,
    FailedBatchRequest,
    StoredBatchAnswer,
    resolve_batch_route,
)
from paperwatch.storage.activity_log import finish_activity, start_activity
from paperwatch.storage.batch_requests import record_batch_result_use
from paperwatch.storage.database import write_transaction_unless_open
from paperwatch.storage.hosted_call_reservations import (
    mark_reservation_outcome_unknown,
    record_model_call_keeping_reservation,
    record_model_call_releasing_reservation,
)
from paperwatch.storage.model_calls import ModelCallRecord
from paperwatch.storage.process_liveness import current_process_token, is_process_token_alive
from paperwatch.storage.service_health import record_service_success

if TYPE_CHECKING:
    from paperwatch.roles.answer_salvage import AnswerSalvage

MAX_REPORTED_SCHEMA_ERRORS = 3
MAX_REPORTED_SEMANTIC_PROBLEMS = 8
# Conservative characters-per-token estimate for English research text with JSON around it (common tokenizers
# average about 4). Used only to refuse prompts that clearly cannot fit; the backend enforces the real limit.
CHARACTERS_PER_TOKEN_ESTIMATE = 3.5
CHAT_TEMPLATE_OVERHEAD_TOKENS = 200
MAXIMUM_REJECTED_ANSWER_CHARACTERS_IN_REPAIR = 12_000
MAXIMUM_SAVED_ANSWER_CHARACTERS = 200_000  # model_calls.answer_text; answers are bounded by max_output_tokens anyway
REPAIR_PROMPT_VERSION_SUFFIX = "+repair"
WRITER_ROLE_NAME = "writer"  # holds the reservation of the next slot on its model (inference_reservation.py)

RoleInput = Mapping[str, Any]

# When a salvaged (corrected) answer may be used instead of rejecting the call.
SALVAGE_NEVER = "never"
SALVAGE_IF_AT_MOST_HALF_DROPPED = "at_most_half_dropped"  # a repair is left: it is cheaper than losing more
SALVAGE_ALWAYS = "always"  # the last repair call: there is no further attempt


def _no_semantic_problems(validated_output: dict[str, Any], role_input: RoleInput) -> list[str]:
    return []


@dataclass(frozen=True)
class RoleDefinition:
    role_name: str
    prompt_version: str  # bump whenever the prompt or schema changes; stored with every output
    system_prompt: str
    output_schema: dict[str, Any]
    render_user_message: Callable[[RoleInput], str]
    find_semantic_problems: Callable[[dict[str, Any], RoleInput], list[str]] = field(default=_no_semantic_problems)
    # "Fix, then drop" (roles/answer_salvage.py); None: an answer that fails a host check is rejected as a whole.
    salvage_answer: Callable[[dict[str, Any], RoleInput], AnswerSalvage | None] | None = None
    # The checks a corrected answer must pass; None: find_semantic_problems. The writer's corrected answer may leave
    # out a paper's reason (the report then shows that paper's saved topic rationale), which a first answer may not.
    find_salvage_problems: Callable[[dict[str, Any], RoleInput], list[str]] | None = None
    # Earlier prompt versions whose saved stage results may still be reused, after passing today's checks again
    # (paperwatch.storage.reading_stage_results). Only for a prompt change that tightens guidance, never for a schema change.
    reusable_earlier_prompt_versions: tuple[str, ...] = ()
    # True: the role's answer is not needed at once, so its job may be parked while the call waits for its model's
    # batch interface (roles/batch_route.py). The one place a role says so.
    calls_can_wait: bool = False

    def __post_init__(self) -> None:
        Draft202012Validator.check_schema(self.output_schema)  # fail at import time on a malformed schema


@dataclass(frozen=True)
class ModelCallSettings:
    """What running a role needs from the settings: every role's hard limits, the default model's inference lock
    file (other models' slot files sit next to it), the hosted spend limits, and the report timezone whose days
    and months the limits count."""

    role_limits: Mapping[str, RoleLimits]
    inference_lock_path: Path
    spend: SpendSettings = field(default_factory=SpendSettings)
    report_timezone_name: str = "UTC"
    batch_calls: BatchCallSettings | None = None  # None: no call waits for a batch
    # Where the processes' liveness locks are (storage.process_liveness); None: a running reservation is taken as
    # running whatever happened to its process.
    process_run_dir: Path | None = None
    # How long to leave the model's slot free before each call. The lock is not fair (models/inference_reservation.py):
    # a long run beside the worker (app/reading_evaluation.py) sets this, so that a waiting worker goes first.
    pause_before_call_seconds: float = 0.0

    def limits_for_role(self, role_name: str) -> RoleLimits:
        return look_up_role_limits(self.role_limits, role_name)

    @property
    def report_timezone(self) -> ZoneInfo:
        return ZoneInfo(self.report_timezone_name)

    @property
    def process_is_alive(self) -> Callable[[str | None], bool] | None:
        run_dir = self.process_run_dir
        if run_dir is None:
            return None
        return functools.partial(is_process_token_alive, run_dir)


@dataclass(frozen=True)
class RoleRunResult:
    validated_output: dict[str, Any]
    model_response: StructuredResponse
    role_name: str
    prompt_version: str
    host_corrections: str | None = None  # what "fix, then drop" changed, if anything


def estimate_prompt_tokens(*texts: str) -> int:
    return CHAT_TEMPLATE_OVERHEAD_TOKENS + int(sum(len(text) for text in texts) / CHARACTERS_PER_TOKEN_ESTIMATE) + 1


def run_role_with_repairs(
    *,
    role_definition: RoleDefinition,
    role_input: RoleInput,
    model_call_settings: ModelCallSettings,
    model_registry: ModelRegistry,
    connection: sqlite3.Connection,
    job_id: str | None = None,
    deadline_monotonic: float | None = None,
    holds_inference_reservation: bool = False,
) -> RoleRunResult:
    """Run the role; while its answer is invalid, ask again with the problems of the latest answer listed, up to the
    model's `repair_attempts`. Outages, timeouts and lock waits propagate unchanged (they are retried by the worker).
    When the last repair is invalid too, the job ends with the first and the last reason."""
    run_this_role_once = functools.partial(
        run_role_once,
        role_definition=role_definition,
        role_input=role_input,
        model_call_settings=model_call_settings,
        model_registry=model_registry,
        connection=connection,
        job_id=job_id,
        deadline_monotonic=deadline_monotonic,
        holds_inference_reservation=holds_inference_reservation,
    )
    repair_attempts = model_registry.model_for_role(role_definition.role_name).settings.repair_attempts
    rejections: list[ModelOutputInvalid] = []
    for attempt_number in range(repair_attempts + 1):
        is_last_attempt = attempt_number == repair_attempts
        try:
            return run_this_role_once(
                rejected_answer=rejections[-1] if rejections else None,
                salvage_policy=SALVAGE_ALWAYS if is_last_attempt else SALVAGE_IF_AT_MOST_HALF_DROPPED,
            )
        except ModelOutputInvalid as rejection:
            rejections.append(rejection)
        except PaperwatchError as repair_failure:  # e.g. a repair call timed out: a corrected answer is still valid
            salvageable_rejection = _first_salvageable(rejections)
            if salvageable_rejection is None:
                raise
            return _result_from_salvaged_answer(
                role_definition, salvageable_rejection, f"the repair call failed ({repair_failure})"
            )
    last_rejection = rejections[-1]
    salvageable_rejection = _first_salvageable(rejections)
    if salvageable_rejection is not None:
        return _result_from_salvaged_answer(
            role_definition, salvageable_rejection, f"the repair was rejected too ({last_rejection})"
        )
    attempts_text = "one repair attempt" if repair_attempts == 1 else f"{repair_attempts} repair attempts"
    raise ModelOutputRejectedAfterRepair(
        f"role '{role_definition.role_name}' answer still invalid after {attempts_text}: "
        f"{last_rejection} (first answer: {rejections[0]})",
        rejected_answer_text=last_rejection.rejected_answer_text,
        problems=last_rejection.problems,
    ) from last_rejection


def _first_salvageable(rejections: list[ModelOutputInvalid]) -> ModelOutputInvalid | None:
    """The earliest rejected answer that has a corrected version passing every check."""
    return next((rejection for rejection in rejections if rejection.salvage is not None), None)


def _result_from_salvaged_answer(
    role_definition: RoleDefinition, rejection: ModelOutputInvalid, why_not_the_repair: str
) -> RoleRunResult:
    salvage = rejection.salvage
    return RoleRunResult(
        validated_output=salvage.salvaged_output,
        model_response=rejection.model_response,
        role_name=role_definition.role_name,
        prompt_version=role_definition.prompt_version,
        host_corrections=f"{salvage.describe()}; used the corrected earlier answer because {why_not_the_repair}",
    )


def _salvage_is_acceptable(salvage: AnswerSalvage | None, salvage_policy: str) -> bool:
    if salvage is None or salvage_policy == SALVAGE_NEVER:
        return False
    return salvage_policy == SALVAGE_ALWAYS or salvage.dropped_at_most_half


def run_role_once(
    *,
    role_definition: RoleDefinition,
    role_input: RoleInput,
    model_call_settings: ModelCallSettings,
    model_registry: ModelRegistry,
    connection: sqlite3.Connection,
    job_id: str | None = None,
    rejected_answer: ModelOutputInvalid | None = None,
    deadline_monotonic: float | None = None,
    holds_inference_reservation: bool = False,
    salvage_policy: str = SALVAGE_NEVER,
) -> RoleRunResult:
    """One request. With `rejected_answer` it is the repair request: the same input plus the rejected answer
    and its problems, in a new fresh context. `holds_inference_reservation` is True only for the holder of the
    reservation (the report writer); every other caller yields to a reservation before taking the lock.
    `salvage_policy` says when a corrected answer (roles/answer_salvage.py) is returned instead of the rejection."""
    role_limits = model_call_settings.limits_for_role(role_definition.role_name)
    model = model_registry.model_for_role(role_definition.role_name)
    capabilities = model.backend.capabilities()
    user_message = role_definition.render_user_message(role_input)
    logged_prompt_version = role_definition.prompt_version
    if rejected_answer is not None:
        user_message += _render_repair_request(rejected_answer)
        logged_prompt_version += REPAIR_PROMPT_VERSION_SUFFIX
    estimated_prompt_tokens = estimate_prompt_tokens(role_definition.system_prompt, user_message)
    if estimated_prompt_tokens + role_limits.max_output_tokens > capabilities.context_window_tokens:
        raise ModelPromptExceedsContextBudget(
            f"role '{role_definition.role_name}': about {estimated_prompt_tokens} prompt tokens plus "
            f"{role_limits.max_output_tokens} reserved for reasoning and the answer exceed the "
            f"{capabilities.context_window_tokens}-token context window of model '{model.name}'",
            operator_hint="lower reading.section_max_characters, or raise context_window_tokens of the model if "
            "its server allows it",
        )
    lock_wait_seconds = float(model.settings.inference_lock_wait_seconds)
    call_timeout_seconds = float(role_limits.timeout_seconds)
    writer_model = model_registry.model_for_role(WRITER_ROLE_NAME)

    # A call that can wait is recorded for its model's batch interface and the job parked (JobWaitsForBatch); when the
    # job runs again, the stored result is used here exactly as if the call had just returned.
    batch_outcome = resolve_batch_route(
        connection,
        BatchCallContext(
            role_name=role_definition.role_name,
            calls_can_wait=role_definition.calls_can_wait,
            role_limits=role_limits,
            model=model,
            job_id=job_id,
            has_caller_deadline=deadline_monotonic is not None,
            holds_inference_reservation=holds_inference_reservation,
            estimated_prompt_tokens=estimated_prompt_tokens,
        ),
        model_call_settings.batch_calls,
        _build_structured_request(role_definition, role_input, user_message, role_limits, call_timeout_seconds, model),
        utc_now(),
    )
    if batch_outcome is not None:
        batch_call_log = functools.partial(
            _log_batch_result_use, connection, role_definition.role_name, logged_prompt_version, job_id, model
        )
        if isinstance(batch_outcome, FailedBatchRequest):
            batch_call_log(
                batch_outcome.request_id,
                batch_outcome.result_at,
                None,
                None,
                outcome="batch_" + batch_outcome.status.value,
                error_message=batch_outcome.error_message,
            )
            raise ModelBatchRequestFailed(
                f"role '{role_definition.role_name}': {batch_outcome.error_message}",
                operator_hint="the job retries under the usual rules with a new batch request",
            )
        if batch_outcome.response.stop != StopReason.REFUSAL:
            return _use_stored_batch_answer(
                role_definition, role_input, role_limits, batch_outcome, salvage_policy, batch_call_log
            )
        # A refused batch item is not a final refusal: the batch ran without the refusal fallback, so the request is
        # sent again directly below, where the fallback applies, and only that answer decides.
        batch_call_log(
            batch_outcome.request_id,
            batch_outcome.result_at,
            batch_outcome.response,
            batch_outcome.cost_usd,
            outcome="refused",
            error_message="declined in the batch; sent again directly",
        )

    # Neither check contacts a model or writes a model_calls row: a paused model or a spend limit that this call's
    # worst case cannot fit under means the call is not made at all. The spend check here only saves a pointless
    # wait for a slot; what decides is the reservation right before the request is sent.
    ensure_model_service_available(connection, model, probe_now_even_if_backing_off=False)
    hosted_call = hosted_call_to_reserve(model_call_settings, model, role_definition, role_limits, user_message, job_id)
    if hosted_call is not None:
        refuse_hosted_call_over_spend_limit(
            connection,
            model_call_settings.spend,
            model_call_settings.report_timezone,
            utc_now(),
            role_definition.role_name,
            hosted_call.worst_case_usd,
            model_call_settings.process_is_alive,
        )
    wait_for_stop_request(model_call_settings.pause_before_call_seconds)  # a stop is raised by the model wait below
    call_started_at = utc_now_timestamp()
    call_started_monotonic = time.monotonic()
    model_response: StructuredResponse | None = None
    reservation_id: str | None = None
    activity_id = start_activity(
        connection,
        "model_call",
        {
            "role": role_definition.role_name,
            "repair": rejected_answer is not None,
            "job_id": job_id,
            "estimated_prompt_tokens": estimated_prompt_tokens,
            "timeout_seconds": int(call_timeout_seconds),
        },
    )
    try:
        with interruptible_model_wait():  # a worker stop request aborts the wait and the request (worker_stop.py)
            if not holds_inference_reservation and waits_for_report_reservation(model, writer_model):
                wait_while_inference_is_reserved(connection)  # The report gets the next slot
            if deadline_monotonic is not None:
                seconds_left = deadline_monotonic - time.monotonic()
                if seconds_left <= 0:
                    raise ModelCallDeadlineExceeded(
                        f"role '{role_definition.role_name}': the caller's deadline passed before the call could start"
                    )
                lock_wait_seconds = min(lock_wait_seconds, seconds_left)
                call_timeout_seconds = min(call_timeout_seconds, seconds_left)
            with hold_one_inference_slot(
                inference_slot_paths(model, model_call_settings.inference_lock_path), lock_wait_seconds
            ):
                if deadline_monotonic is not None:  # the wait for the slot used part of the time left
                    call_timeout_seconds = min(call_timeout_seconds, deadline_monotonic - time.monotonic())
                    if call_timeout_seconds <= 0:
                        raise ModelCallDeadlineExceeded(
                            f"role '{role_definition.role_name}': the caller's "
                            "deadline passed while waiting for the inference slot"
                        )
                if hosted_call is not None:  # the last moment before the request: decides and reserves at once
                    reservation_id = reserve_hosted_call_within_spend_limits(
                        connection,
                        model_call_settings.spend,
                        model_call_settings.report_timezone,
                        utc_now(),
                        hosted_call,
                        model_call_settings.process_is_alive,
                    )
                model_response = model.backend.complete(
                    _build_structured_request(
                        role_definition, role_input, user_message, role_limits, call_timeout_seconds, model
                    )
                )
        validated_output, host_corrections = _checked_answer(
            role_definition, role_input, role_limits, model_response, salvage_policy
        )
    except SpendLimitReached as refusal:  # nothing was sent: no model_calls row, as for the check above
        finish_activity(connection, activity_id, refusal.model_call_outcome, note=str(refusal))
        raise
    except PaperwatchError as call_error:
        _log_model_call(
            connection,
            role_definition.role_name,
            logged_prompt_version,
            job_id,
            call_started_at,
            time.monotonic() - call_started_monotonic,
            model,
            model_response,
            outcome=call_error.model_call_outcome,
            error_message=str(call_error),
            answer_text=call_error.rejected_answer_text if isinstance(call_error, ModelOutputInvalid) else None,
            reservation_id=reservation_id,
            # An answer carries its cost; without one, only an error the provider certainly did not bill is free.
            outcome_unknown=model_response is None and not call_error.request_certainly_unbilled,
        )
        if call_error.is_service_outage:
            record_model_outage(connection, model, call_error)
        finish_activity(connection, activity_id, call_error.model_call_outcome, note=str(call_error))
        raise
    except BaseException as interruption:  # e.g. the worker was stopped during the call; no model_calls row
        if reservation_id is not None:
            _keep_reservation_after_interruption(connection, reservation_id, interruption)
        finish_activity(connection, activity_id, "stopped")
        raise

    _log_model_call(
        connection,
        role_definition.role_name,
        logged_prompt_version,
        job_id,
        call_started_at,
        time.monotonic() - call_started_monotonic,
        model,
        model_response,
        outcome="ok",
        error_message=host_corrections,
        answer_text=model_response.final_answer_text if host_corrections is not None else None,
        reservation_id=reservation_id,
    )  # on success the column holds the host corrections, if any
    finish_activity(
        connection,
        activity_id,
        "ok",
        note=host_corrections,
        detail_update={"output_tokens": model_response.usage.output_tokens},
    )
    record_service_success(connection, model.service_name)
    return RoleRunResult(
        validated_output=validated_output,
        model_response=model_response,
        role_name=role_definition.role_name,
        prompt_version=role_definition.prompt_version,
        host_corrections=host_corrections,
    )


def _checked_answer(
    role_definition: RoleDefinition,
    role_input: RoleInput,
    role_limits: RoleLimits,
    model_response: StructuredResponse,
    salvage_policy: str,
) -> tuple[dict[str, Any], str | None]:
    """The validated answer and the host corrections, if any; raises what a refused, cut-off or invalid answer is."""
    _raise_if_refused_or_cut_off(role_definition.role_name, role_limits, model_response)
    try:
        return parse_and_validate_role_output(role_definition, model_response.final_answer_text, role_input), None
    except ModelOutputInvalid as rejection:
        rejection.model_response = model_response
        if rejection.salvage is None or not _salvage_is_acceptable(rejection.salvage, salvage_policy):
            raise
        return rejection.salvage.salvaged_output, rejection.salvage.describe()


def _use_stored_batch_answer(
    role_definition: RoleDefinition,
    role_input: RoleInput,
    role_limits: RoleLimits,
    batch_answer: StoredBatchAnswer,
    salvage_policy: str,
    batch_call_log: Callable[..., None],
) -> RoleRunResult:
    """The stored batch result, checked and recorded exactly like a direct call's answer."""
    model_response = batch_answer.response
    log_this_use = functools.partial(
        batch_call_log, batch_answer.request_id, batch_answer.result_at, model_response, batch_answer.cost_usd
    )
    try:
        validated_output, host_corrections = _checked_answer(
            role_definition, role_input, role_limits, model_response, salvage_policy
        )
    except PaperwatchError as answer_error:
        log_this_use(
            outcome=answer_error.model_call_outcome,
            error_message=str(answer_error),
            answer_text=answer_error.rejected_answer_text if isinstance(answer_error, ModelOutputInvalid) else None,
        )
        raise
    log_this_use(
        outcome="ok",
        error_message=host_corrections,
        answer_text=model_response.final_answer_text if host_corrections is not None else None,
    )
    return RoleRunResult(
        validated_output=validated_output,
        model_response=model_response,
        role_name=role_definition.role_name,
        prompt_version=role_definition.prompt_version,
        host_corrections=host_corrections,
    )


def _build_structured_request(
    role_definition: RoleDefinition,
    role_input: RoleInput,
    user_message: str,
    role_limits: RoleLimits,
    call_timeout_seconds: float,
    model: RegisteredModel,
) -> StructuredRequest:
    return StructuredRequest(
        role_name=role_definition.role_name,
        system_prompt=role_definition.system_prompt,
        user_message=user_message,
        output_schema_name=f"{role_definition.role_name}_output",
        output_schema=role_definition.output_schema,
        max_output_tokens=role_limits.max_output_tokens,
        timeout_seconds=call_timeout_seconds,
        reasoning_effort=resolve_reasoning_effort(model, role_limits),
        role_input=role_input,
    )


def resolve_reasoning_effort(model: RegisteredModel, role_limits: RoleLimits) -> str:
    """The model's `effort` when its settings set one, otherwise the role's `reasoning_effort`."""
    return model.settings.effort or role_limits.reasoning_effort or REASONING_EFFORT_SERVER_DEFAULT


def _raise_if_refused_or_cut_off(role_name: str, role_limits: RoleLimits, model_response: StructuredResponse) -> None:
    """A refusal is its own outcome and is never repaired; a cut-off answer is truncated and an unusable one invalid
    (each repaired once)."""
    if model_response.stop == StopReason.REFUSAL:
        fallback_note = (
            f"; the provider's fallback model {model_response.model_identity} declined it too"
            if model_response.fallback is not None
            else ""
        )
        raise ModelRefusedRequest(
            f"declined by the model ({model_response.refusal_category or 'no category given'}) in role "
            f"'{role_name}'{fallback_note}",
            operator_hint="a refusal is not retried: the same input would be declined again; the paper's reading "
            "fails with this reason",
        )
    if model_response.stop == StopReason.UNUSABLE:
        problem = f"the answer was discarded: the request ended with '{model_response.unusable_because}'"
        unusable = ModelOutputInvalid(f"role '{role_name}': {problem}", rejected_answer_text="", problems=(problem,))
        unusable.model_response = model_response
        raise unusable
    if model_response.stop == StopReason.LENGTH:
        truncation = ModelOutputTruncated(
            f"role '{role_name}' hit its output limit of {role_limits.max_output_tokens} tokens "
            "(reasoning included) before finishing its answer",
            operator_hint=f"raise roles.{role_name}.max_output_tokens or lower its reasoning_effort",
        )
        truncation.model_response = model_response
        raise truncation


def parse_and_validate_role_output(
    role_definition: RoleDefinition, final_answer_text: str, role_input: RoleInput
) -> dict[str, Any]:
    role_name = role_definition.role_name
    answer_text = _strip_markdown_code_fence(final_answer_text)
    if not answer_text:
        raise ModelOutputInvalid(f"role '{role_name}' returned an empty final answer", rejected_answer_text="")
    try:
        parsed_answer = json.loads(answer_text)
    except json.JSONDecodeError as decode_error:
        raise ModelOutputInvalid(
            f"role '{role_name}' answer is not valid JSON: {decode_error}",
            rejected_answer_text=answer_text,
            problems=(f"not valid JSON: {decode_error}",),
        ) from decode_error

    schema_validator = Draft202012Validator(role_definition.output_schema)
    schema_violations = sorted(schema_validator.iter_errors(parsed_answer), key=lambda violation: list(violation.path))
    if schema_violations:
        readable_violations = "; ".join(
            f"{'/'.join(map(str, violation.path)) or '<root>'}: {violation.message}"
            for violation in schema_violations[:MAX_REPORTED_SCHEMA_ERRORS]
        )
        raise ModelOutputInvalid(
            f"role '{role_name}' answer violates its schema: {readable_violations}",
            rejected_answer_text=answer_text,
            problems=(readable_violations,),
        )
    if not isinstance(parsed_answer, dict):  # every role schema requires an object; this keeps it a guarantee
        raise ModelOutputInvalid(
            f"role '{role_name}' answer is not a JSON object",
            rejected_answer_text=answer_text,
            problems=("not a JSON object",),
        )

    semantic_problems = role_definition.find_semantic_problems(parsed_answer, role_input)
    if semantic_problems:
        reported_problems = semantic_problems[:MAX_REPORTED_SEMANTIC_PROBLEMS]
        rejection = ModelOutputInvalid(
            f"role '{role_name}' answer failed host checks: {'; '.join(reported_problems)}",
            rejected_answer_text=answer_text,
            problems=tuple(reported_problems),
        )
        rejection.salvage = _salvage_that_passes_every_check(role_definition, parsed_answer, role_input)
        raise rejection
    return parsed_answer


def _salvage_that_passes_every_check(
    role_definition: RoleDefinition, parsed_answer: dict[str, Any], role_input: RoleInput
) -> AnswerSalvage | None:
    """The role's corrected answer, only if it passes the schema and EVERY host check again; otherwise None."""
    if role_definition.salvage_answer is None:
        return None
    salvage = role_definition.salvage_answer(parsed_answer, role_input)
    if salvage is None:
        return None
    if any(Draft202012Validator(role_definition.output_schema).iter_errors(salvage.salvaged_output)):
        return None
    find_problems_of_corrected_answer = role_definition.find_salvage_problems or role_definition.find_semantic_problems
    if find_problems_of_corrected_answer(salvage.salvaged_output, role_input):
        return None
    return salvage


def _render_repair_request(rejected_answer: ModelOutputInvalid) -> str:
    """Appended to the original user message for a repair attempt."""
    previous_answer = (rejected_answer.rejected_answer_text or "")[:MAXIMUM_REJECTED_ANSWER_CHARACTERS_IN_REPAIR]
    problem_lines = "\n".join(f"- {problem}" for problem in rejected_answer.problems)
    return (
        f"\nREPAIR REQUEST: your previous answer to this input was rejected by automatic checks.\n"
        f"PROBLEMS:\n{problem_lines}\n"
        f"PREVIOUS ANSWER (rejected):\n{previous_answer or '(empty or cut off)'}\n"
        "Return a corrected, complete JSON object that fixes every problem. A quotation or number that is in a "
        "different passage must cite THAT passage. Where the input cannot support a claim, remove it or mark it "
        "as insufficient evidence instead of guessing.\n"
    )


def _strip_markdown_code_fence(answer_text: str) -> str:
    stripped_text = answer_text.strip()
    if stripped_text.startswith("```") and stripped_text.endswith("```"):
        stripped_text = stripped_text.removeprefix("```json").removeprefix("```").removesuffix("```")
    return stripped_text.strip()


def _log_model_call(
    connection: sqlite3.Connection,
    role_name: str,
    prompt_version: str,
    job_id: str | None,
    started_at: str,
    duration_seconds: float,
    model: RegisteredModel,
    model_response: StructuredResponse | None,
    *,
    outcome: str,
    error_message: str | None,
    answer_text: str | None = None,
    reservation_id: str | None = None,
    outcome_unknown: bool = False,
) -> None:
    """Log the call. A hosted call's reservation is released with it, or kept (as an unknown outcome) when the
    provider may have billed a request whose cost never came back."""
    call_record = _model_call_record(
        role_name,
        prompt_version,
        job_id,
        started_at,
        duration_seconds,
        model,
        model_response,
        outcome=outcome,
        error_message=error_message,
        answer_text=answer_text,
    )
    if reservation_id is not None and outcome_unknown:
        record_model_call_keeping_reservation(connection, call_record, reservation_id, error_message or outcome)
    else:
        record_model_call_releasing_reservation(connection, call_record, reservation_id)


def hosted_call_to_reserve(
    model_call_settings: ModelCallSettings,
    model: RegisteredModel,
    role_definition: RoleDefinition,
    role_limits: RoleLimits,
    user_message: str,
    job_id: str | None,
) -> HostedCallToReserve | None:
    """What a hosted call reserves before it is sent; None for a local model, which has no price and writes nothing."""
    capabilities = model.backend.capabilities()
    if not capabilities.hosted:
        return None
    worst_case_request = StructuredRequest(
        role_name=role_definition.role_name,
        system_prompt=role_definition.system_prompt,
        user_message=user_message,
        output_schema_name=f"{role_definition.role_name}_output",
        output_schema=role_definition.output_schema,
        max_output_tokens=role_limits.max_output_tokens,
        timeout_seconds=float(role_limits.timeout_seconds),
        reasoning_effort=resolve_reasoning_effort(model, role_limits),
    )
    return HostedCallToReserve(
        model_name=model.name,
        role_name=role_definition.role_name,
        job_id=job_id,
        worst_case_usd=round(
            worst_case_call_cost_usd(worst_case_request, capabilities.price, refusal_fallback_price(model.settings)),
            6,
        ),
        process_token=current_process_token(),
    )


def _keep_reservation_after_interruption(
    connection: sqlite3.Connection, reservation_id: str, interruption: BaseException
) -> None:
    """The request may be out and billed: its reservation stays, marked as an unknown outcome. If even that write
    fails, the row stays `running`, which counts the same."""
    try:
        with write_transaction_unless_open(connection):
            mark_reservation_outcome_unknown(
                connection, reservation_id, f"stopped during the call ({type(interruption).__name__})"
            )
    except (sqlite3.Error, PaperwatchError):
        pass


def _log_batch_result_use(
    connection: sqlite3.Connection,
    role_name: str,
    prompt_version: str,
    job_id: str | None,
    model: RegisteredModel,
    request_id: str,
    result_at: str,
    model_response: StructuredResponse | None,
    cost_usd: float | None,
    *,
    outcome: str,
    error_message: str | None,
    answer_text: str | None = None,
) -> None:
    """A use of a stored batch result, logged as started when the result was stored, with the stored cost (the
    batch price; nothing for a failed request)."""
    call_record = _model_call_record(
        role_name,
        prompt_version,
        job_id,
        result_at,
        0.0,
        model,
        model_response,
        outcome=outcome,
        error_message=error_message,
        answer_text=answer_text,
    )
    record_batch_result_use(connection, request_id, dataclasses.replace(call_record, cost_usd=cost_usd))


def _model_call_record(
    role_name: str,
    prompt_version: str,
    job_id: str | None,
    started_at: str,
    duration_seconds: float,
    model: RegisteredModel,
    model_response: StructuredResponse | None,
    *,
    outcome: str,
    error_message: str | None,
    answer_text: str | None,
) -> ModelCallRecord:
    capabilities = model.backend.capabilities()
    usage = model_response.usage if model_response else None
    metrics = model_response.backend_metrics if model_response else {}
    fallback = model_response.fallback if model_response else None

    def metric_count(metric_name: str) -> int | None:
        return int(metrics[metric_name]) if metric_name in metrics else None

    return ModelCallRecord(
        role_name=role_name,
        prompt_version=prompt_version,
        job_id=job_id,
        model_name=model.name,
        backend=model.backend.describe().backend_name,
        hosted=capabilities.hosted,
        model_identity=model_response.model_identity if model_response else None,
        backend_build=model_response.backend_build if model_response else None,
        started_at=started_at,
        duration_seconds=round(duration_seconds, 3),
        outcome=outcome,
        input_tokens=usage.input_tokens if usage else None,
        output_tokens=usage.output_tokens if usage else None,
        cache_read_tokens=usage.cache_read_tokens if usage else None,
        cache_write_tokens=usage.cache_write_tokens if usage else None,
        cost_usd=_call_cost_usd(model_response, capabilities.price),
        refusal_category=model_response.refusal_category if model_response else None,
        error_message=error_message,
        prompt_seconds=metrics.get(METRIC_PROMPT_SECONDS),
        generation_seconds=metrics.get(METRIC_GENERATION_SECONDS),
        draft_tokens=metric_count(METRIC_DRAFT_TOKENS),
        draft_tokens_accepted=metric_count(METRIC_DRAFT_TOKENS_ACCEPTED),
        answer_text=answer_text[:MAXIMUM_SAVED_ANSWER_CHARACTERS] if answer_text else None,
        requested_model=fallback.requested_model if fallback else None,
        fallback_used=fallback is not None,
        fallback_category=fallback.trigger_category if fallback else None,
        price_assumed=bool(model_response and model_response.cost and model_response.cost.price_assumed),
    )


def _call_cost_usd(model_response: StructuredResponse | None, price: ModelPrice | None) -> float | None:
    """The backend's own per-attempt price when it gives one, else the model's price applied to the usage."""
    if model_response is None:
        return None
    if model_response.cost is not None:
        return round(model_response.cost.usd, 6)
    return round(price.cost_usd(model_response.usage), 6) if price is not None else None
