"""[roles.<name>]: hard limits per model role, merged over the built-in defaults, and the model that runs it."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any

from paperwatch.config.loading import build_settings_section
from paperwatch.config.problems import POSITIVE, SettingsProblems, reject_out_of_range_settings, suggestion_text
from paperwatch.core.errors import ConfigurationError

REASONING_EFFORT_SERVER_DEFAULT = "server-default"
BATCH_AUTO = "auto"
BATCH_NEVER = "never"
BATCH_CHOICES = (BATCH_AUTO, BATCH_NEVER)


@dataclass(frozen=True)
class RoleLimits:
    """Hard per-role limits, and the named model that runs the role. Reasoning tokens count toward
    max_output_tokens."""

    max_output_tokens: int
    timeout_seconds: float
    reasoning_effort: str = REASONING_EFFORT_SERVER_DEFAULT
    model: str = "default"  # "default" is [model]; any other value names a [models.<name>] table
    # "auto": a call of a role that can wait goes through the batch interface when its model has `batch = true`;
    # "never": always sent directly.
    batch: str = BATCH_AUTO


DEFAULT_ROLE_LIMITS: dict[str, RoleLimits] = {
    "healthcheck": RoleLimits(max_output_tokens=2048, timeout_seconds=120, reasoning_effort="low", batch=BATCH_NEVER),
    # Reading roles. Without a reasoning_effort they use the server's default; [roles.<name>] can set one.
    "section_reader": RoleLimits(max_output_tokens=16384, timeout_seconds=1800),  # one bounded reading section
    # The evidence-backed review. Long answers exceed 16384 tokens; 24576 tokens take about 19 minutes at a measured
    # ~22 tokens/s, inside the 30-minute limit.
    "reviewer": RoleLimits(max_output_tokens=24576, timeout_seconds=1800),
    "topic_assessor": RoleLimits(max_output_tokens=12288, timeout_seconds=1200),  # rubric ratings per topic
    # Reference and comparison roles, also at the server's default reasoning unless configured.
    "research": RoleLimits(max_output_tokens=8192, timeout_seconds=1200),  # chooses references and gap searches
    # Compares two saved reviews. An answer can use over 6k tokens and its repair more than 12288; 20480 tokens take
    # about 15 minutes at ~22 tokens/s.
    "comparison": RoleLimits(max_output_tokens=20480, timeout_seconds=1500),
    # The report writer runs once per day under report.writer_deadline_minutes, at medium reasoning so the report
    # usually appears 15-30 minutes after the cutoff. An answer for 15 papers, reasoning included, can use about 13k
    # tokens and its repair more, so 16k is too little; report.writer_deadline_minutes still bounds the synthesis.
    # Never batched: the report must not wait for a batch on the day's deadline.
    "writer": RoleLimits(max_output_tokens=24576, timeout_seconds=1500, reasoning_effort="medium", batch=BATCH_NEVER),
    # Proposes a few public search phrases for one topic from reading titles; a short answer.
    "phrase_suggester": RoleLimits(max_output_tokens=4096, timeout_seconds=600, reasoning_effort="low"),
    # Rates a batch of abstracts 0-4 against one topic's question, one short sentence each (about 100 output tokens
    # per abstract). Never batched: every reading waits for it.
    "abstract_triage": RoleLimits(
        max_output_tokens=4096, timeout_seconds=600, reasoning_effort="low", batch=BATCH_NEVER
    ),
}


def build_role_limits(raw_roles_section: Any) -> dict[str, RoleLimits]:
    """The built-in limits of every role with the `[roles.<name>]` tables merged over them. The roles are fixed by
    the code, so a table for any other name is refused; every wrong table is reported, not only the first."""
    if not isinstance(raw_roles_section, dict):
        raise ConfigurationError("[roles] in config.toml must be a table of [roles.<role_name>] sections")
    merged_role_limits = dict(DEFAULT_ROLE_LIMITS)
    problems = SettingsProblems()
    for role_name, raw_role_section in raw_roles_section.items():
        default_limits = DEFAULT_ROLE_LIMITS.get(role_name)
        if default_limits is None:
            problems.add(
                f"unknown role `{role_name}`: there is no [roles.{role_name}] table in this version"
                f"{suggestion_text(role_name, DEFAULT_ROLE_LIMITS)}; the roles are {', '.join(DEFAULT_ROLE_LIMITS)}"
            )
            continue
        if not isinstance(raw_role_section, dict):
            problems.add(f"[roles.{role_name}] in config.toml must be a table")
            continue
        merged_values = {**dataclasses.asdict(default_limits), **raw_role_section}
        merged_role_limits[role_name] = problems.attempt(
            partial(build_settings_section, RoleLimits, merged_values, f"roles.{role_name}"),
            on_failure=default_limits,
        )
    problems.raise_if_any()
    return merged_role_limits


def look_up_role_limits(role_limits: Mapping[str, RoleLimits], role_name: str) -> RoleLimits:
    """The limits of `role_name`; a role without limits is a configuration error, never a silent default."""
    if role_name not in role_limits:
        raise ConfigurationError(
            f"no limits configured for model role '{role_name}'",
            operator_hint=f"add a [roles.{role_name}] section to config.toml",
        )
    return role_limits[role_name]


def validate_role_limits(role_limits: dict[str, RoleLimits]) -> None:
    for role_name, limits in role_limits.items():
        reject_out_of_range_settings(
            f"roles.{role_name}", limits, {"max_output_tokens": POSITIVE, "timeout_seconds": POSITIVE}
        )
        if limits.batch not in BATCH_CHOICES:
            raise ConfigurationError(f"[roles.{role_name}] batch must be one of {BATCH_CHOICES}, got '{limits.batch}'")
