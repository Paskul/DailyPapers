"""[access]: the Linux accounts of the hardened deployment."""

from __future__ import annotations

from dataclasses import dataclass

from paperwatch.core.errors import ConfigurationError


@dataclass(frozen=True)
class AccessSettings:
    """Linux accounts the deploy scripts create; `paperwatch access-check` verifies the rules from each one."""

    collector_account: str = "paperwatch-collector"
    worker_account: str = "paperwatch-worker"  # runs `work` and `report`
    shared_state_group: str = "paperwatch-state"  # group owning state/ (SQLite + WAL files)
    model_server_account: str = ""  # empty: llama-server runs as a desktop user (access-check warns)


def validate_access_settings(access_settings: AccessSettings) -> None:
    """`model_server_account` may be empty (the server then runs as a desktop user); the others name an account."""
    for setting_name in ("collector_account", "worker_account", "shared_state_group"):
        if not getattr(access_settings, setting_name).strip():
            raise ConfigurationError(f"access.{setting_name} must name a Linux account or group, not be empty")
