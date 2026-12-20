"""Where a model's address may point, beyond what config validation checks on its own.

Config validation (config/sections/model.py) accepts a hosted model only at the Anthropic API, at a loopback address,
or at another https host the operator named with `send_api_key_and_prompts_to_base_url_host = true`. What it cannot
see is the paper providers' hosts, which live in the provider rules (providers/provider_rules.toml): a model whose
address names one of them is refused here, whatever its settings say, because the API key and the private prompts
would then go to a paper provider.
"""

from __future__ import annotations

import urllib.parse

from paperwatch.config import AppConfig
from paperwatch.core.errors import ConfigurationError
from paperwatch.providers.provider_rules import load_provider_access_rules


def paper_provider_hosts() -> frozenset[str]:
    """Every host the provider rules name (operation hosts and redirect hosts), lower case."""
    return frozenset(host.lower() for host in load_provider_access_rules().all_permitted_hosts())


def refuse_model_addresses_at_paper_provider_hosts(app_config: AppConfig) -> None:
    """Raise ConfigurationError naming the first model whose base_url host is a paper provider's host."""
    provider_hosts = paper_provider_hosts()
    for model_name, model_settings in app_config.models_by_name.items():
        model_host = (urllib.parse.urlparse(model_settings.resolved_base_url).hostname or "").lower()
        if model_host in provider_hosts:
            raise ConfigurationError(
                f"model '{model_name}': base_url host '{model_host}' is a paper provider's host (provider rules); "
                "no model may use it",
                operator_hint="the API key and every prompt would go to that provider; point base_url at the "
                "model's own API or a loopback address",
            )
