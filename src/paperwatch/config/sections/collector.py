"""[collector]: the only component that may contact paper providers."""

from __future__ import annotations

from dataclasses import dataclass

from paperwatch.config.problems import NOT_NEGATIVE, reject_out_of_range_settings
from paperwatch.core.errors import ConfigurationError


@dataclass(frozen=True)
class CollectorSettings:
    """Settings of the only component that may contact paper providers.

    Host, path, budget, and response-size rules are NOT here: they live in the read-only provider rules that ship
    with the package (paperwatch/providers/provider_rules.toml), so editing config.toml cannot widen network access.
    """

    credentials_file: str = "credentials/collector.toml"  # collector-only; mode 0600, never readable by the worker
    user_agent: str = "paperwatch/0.1 (local research monitor)"  # generic: no name, e-mail, or host details
    # A request built from a paper the user named (seed, example paper) or rated (a lookup, a citing or related works
    # anchor, a recommendation example) tells the provider which papers the user collects, even when a public route
    # also found the paper. Off unless the operator opts in (providers/provider_gateway.py enforces it).
    allow_lookup_by_seed_identifier: bool = False
    # OpenAlex charges each request against a daily allowance in US dollars (see provider_rules.toml). 0 spends the
    # whole allowance the rules give (with or without an API key); a smaller positive value spends at most that much,
    # e.g. when other programs share the same network address. It can never raise the rules' allowance.
    openalex_daily_cost_limit_usd: float = 0.0

    def __post_init__(self) -> None:
        reject_out_of_range_settings("collector", self, {"openalex_daily_cost_limit_usd": NOT_NEGATIVE})
        for setting_name in ("credentials_file", "user_agent"):
            if not getattr(self, setting_name).strip():
                raise ConfigurationError(f"collector.{setting_name} must not be empty")
