"""A hosted (anthropic) model reaches only https://api.anthropic.com or a loopback address unless the operator names
another host with send_api_key_and_prompts_to_base_url_host = true; a paper provider's host is refused always, and
the `work` egress policy admits exactly the accepted host."""

from __future__ import annotations

import pytest
from conftest import build_in_process_app

from paperwatch.config import load_app_config
from paperwatch.core.errors import ConfigurationError
from paperwatch.interfaces.cli.main import select_egress_policy_for_command
from paperwatch.security import egress_guard
from paperwatch.security.egress_guard import ANTHROPIC_API_NETWORKS, build_model_policy

PRIVACY_OFF = "[privacy]\nallow_hosted_models = false"
SPEND_LINES = {"daily_limit_usd = 0.0": "daily_limit_usd = 1.0"}
OPENALEX_HOST = "api.openalex.org"
GATEWAY_HOST = "llm-gateway.example.org"


def hosted_table(base_url: str | None, *, opt_in: bool = False) -> str:
    lines = ["[models.hosted]", 'backend = "anthropic"', 'model = "claude-sonnet-5-5"']
    if base_url is not None:
        lines.append(f'base_url = "{base_url}"')
    if opt_in:
        lines.append("send_api_key_and_prompts_to_base_url_host = true")
    return "\n".join(lines) + "\n\n[privacy]\nallow_hosted_models = true"


def build_app_with_hosted_model(tmp_path, base_url: str | None, *, opt_in: bool = False):
    return build_in_process_app(
        tmp_path / "home", config_replacements={PRIVACY_OFF: hosted_table(base_url, opt_in=opt_in), **SPEND_LINES}
    )


@pytest.mark.parametrize(
    "base_url",
    [None, "https://api.anthropic.com", "https://api.anthropic.com:443", "http://127.0.0.1:8123", "https://[::1]:9"],
)
def test_the_anthropic_api_and_a_loopback_address_are_accepted_without_the_setting(tmp_path, base_url):
    build_app_with_hosted_model(tmp_path, base_url).close()


@pytest.mark.parametrize(
    "base_url, message",
    [
        (f"https://{GATEWAY_HOST}", "is not the Anthropic API"),
        ("https://api.anthropic.com.example.org", "is not the Anthropic API"),
        ("https://api.anthropic.com:8443", "is not the Anthropic API"),
        ("http://api.anthropic.com", "must use https"),
        ("https://user:secret@api.anthropic.com", "user name or password"),
        ("https://api.anthropic.com/?x=1", "query or fragment"),
    ],
)
def test_any_other_host_is_refused_without_the_setting_and_the_refusal_says_what_would_be_sent(
    tmp_path, base_url, message
):
    with pytest.raises(ConfigurationError, match=message) as refusal:
        build_app_with_hosted_model(tmp_path, base_url)
    if "not the Anthropic API" in message:
        assert "API key and every prompt" in (refusal.value.operator_hint or "")
        assert "send_api_key_and_prompts_to_base_url_host = true" in (refusal.value.operator_hint or "")


def test_another_https_host_is_accepted_with_the_setting_and_work_may_reach_exactly_that_host(tmp_path, monkeypatch):
    monkeypatch.setattr(egress_guard, "_resolve_now", lambda host, port: {"203.0.113.7"})
    app = build_app_with_hosted_model(tmp_path, f"https://{GATEWAY_HOST}", opt_in=True)
    try:
        policy = select_egress_policy_for_command("work", app.config)
        assert policy is not None
        assert policy.resolvable_host_names == frozenset({GATEWAY_HOST})
        assert policy.allowed_non_loopback_endpoints == frozenset({("203.0.113.7", 443)})
        assert policy.allowed_https_networks == frozenset()
        assert policy.refusal_reason_for_host_lookup(OPENALEX_HOST)
    finally:
        app.close()


@pytest.mark.parametrize("base_url", ["https://api.anthropic.com", "http://127.0.0.1:8123"])
def test_the_setting_is_refused_where_it_means_nothing(tmp_path, base_url):
    with pytest.raises(ConfigurationError, match="send_api_key_and_prompts_to_base_url_host applies only"):
        build_app_with_hosted_model(tmp_path, base_url, opt_in=True)


def test_the_setting_is_refused_for_a_local_model(tmp_path):
    with pytest.raises(ConfigurationError, match="apply only to a hosted backend"):
        build_in_process_app(
            tmp_path / "home",
            config_replacements={
                "allow_non_loopback_host = false": "allow_non_loopback_host = false\n"
                "send_api_key_and_prompts_to_base_url_host = true"
            },
        )


def test_a_paper_providers_host_is_refused_even_with_the_setting(tmp_path, monkeypatch):
    """A base_url of https://api.openalex.org must not load: `work` would otherwise resolve and reach
    api.openalex.org with the API key and the prompts."""
    monkeypatch.setattr(egress_guard, "_resolve_now", lambda host, port: {"104.20.0.1"})
    with pytest.raises(ConfigurationError, match="is not the Anthropic API"):
        build_app_with_hosted_model(tmp_path / "plain", f"https://{OPENALEX_HOST}")
    with pytest.raises(ConfigurationError, match="paper provider's host"):
        build_app_with_hosted_model(tmp_path / "opted-in", f"https://{OPENALEX_HOST}", opt_in=True)


def test_the_work_policy_refuses_a_paper_providers_host_even_when_config_loading_is_bypassed(tmp_path, monkeypatch):
    monkeypatch.setattr(egress_guard, "_resolve_now", lambda host, port: {"104.20.0.1"})
    home = tmp_path / "home"
    build_app_with_hosted_model(tmp_path, f"https://{GATEWAY_HOST}", opt_in=True).close()
    config_path = home / "config.toml"
    config_path.write_text(config_path.read_text().replace(GATEWAY_HOST, OPENALEX_HOST))
    app_config = load_app_config(home)  # the config section alone cannot see the provider rules
    with pytest.raises(ConfigurationError, match="paper provider's host"):
        select_egress_policy_for_command("work", app_config)
    with pytest.raises(ConfigurationError, match="paper provider's host"):
        build_model_policy([f"https://{OPENALEX_HOST}"], "work", refused_hosts=[OPENALEX_HOST.upper()])


def test_the_default_hosted_model_admits_only_the_anthropic_ranges(tmp_path):
    app = build_app_with_hosted_model(tmp_path, None)
    try:
        policy = select_egress_policy_for_command("work", app.config)
        assert policy is not None
        assert policy.resolvable_host_names == frozenset({"api.anthropic.com"})
        assert policy.allowed_https_networks == frozenset(ANTHROPIC_API_NETWORKS)
        assert policy.allowed_non_loopback_endpoints == frozenset()
    finally:
        app.close()
