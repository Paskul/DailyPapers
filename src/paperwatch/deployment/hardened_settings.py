"""What the hardened deployment can honour of the settings, and which model addresses its firewall opens.

The hardened deployment's scripts create the service accounts, the directories and their permissions, the firewall
rules and the credentials file for fixed names and places: the defaults of `[access]` (the accounts and the shared
group), `[paths]` (state/ and output/ inside the home), `[collector] credentials_file`, `[collection]
local_sources_dir`, and `models/<embedding model>` for the screening model. The worker and the report run in a
systemd sandbox that lets them reach this machine only (`IPAddressAllow=localhost`), and the egress rules let the
worker account reach exactly the configured local model servers (both widened only by the hosted opt-in below).

`hardened_mode_problems` names every setting that contradicts this, so `./setup.sh` refuses it with a message
instead of installing services that cannot start or a model the worker cannot reach. `worker_model_endpoints` lists
the loopback addresses and ports of the configured local models, the only connections the egress rules allow the
worker account without the hosted opt-in.

A hosted model is an explicit opt-in (`hosted_model_opt_in`): `[privacy] allow_hosted_models = true` and a role routed
to a hosted model (whose base_url must be the provider's own API, and whose key a file in `model-credentials/`;
`hardened_mode_problems` refuses anything else). Only then the egress rules (`--allow-hosted-model-api`)
and the address allow-list of the units that call the model (`worker_hosted_api_networks`) add the provider's
published networks, HTTPS only, for the worker account only, and setup installs the model's API key file readable by
the worker account alone (`HOSTED_KEY_DIR_NAME`). Without a routed hosted role nothing is opened.
"""

from __future__ import annotations

import ipaddress
import os
import re
import tomllib
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

from paperwatch.config import AppConfig
from paperwatch.config.sections.access import AccessSettings
from paperwatch.config.sections.collection import CollectionSettings
from paperwatch.config.sections.collector import CollectorSettings
from paperwatch.config.sections.model import ANTHROPIC_API_HOST, DEFAULT_MODEL_NAME, ModelSettings
from paperwatch.config.sections.paths import PathSettings, resolve_against_home
from paperwatch.security.egress_guard import ANTHROPIC_API_NETWORKS

IPV4_LOOPBACK_ADDRESS = "127.0.0.1"
IPV6_LOOPBACK_ADDRESS = "::1"
LOCALHOST_NAME = "localhost"
HOSTED_BACKEND_EXTRA = "anthropic"  # the optional dependency group of pyproject.toml the hosted backend needs
HOSTED_KEY_DIR_NAME = "model-credentials"  # <home>/model-credentials/: the worker account's own directory (0700)
HOSTED_KEY_FILE_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


@dataclass(frozen=True, order=True)
class ModelEndpoint:
    """One loopback address and TCP port a local model server listens on."""

    address: str  # an IPv4 loopback address (127.0.0.0/8) or "::1"
    port: int

    @property
    def as_argument(self) -> str:
        """`127.0.0.1:8080` or `[::1]:8080`, the form deploy/render_egress_rules.sh takes in --model-endpoint."""
        if ":" in self.address:
            return f"[{self.address}]:{self.port}"
        return f"{self.address}:{self.port}"


def model_names_routed_to_roles(app_config: AppConfig) -> frozenset[str]:
    """The names of the models some role runs on (`default` is [model])."""
    return frozenset(role_limits.model for role_limits in app_config.role_limits.values())


def worker_model_endpoints(app_config: AppConfig) -> tuple[ModelEndpoint, ...]:
    """Every loopback address and port of a configured local model, sorted and without repeats. A model named by
    `localhost` gets both 127.0.0.1 and ::1, because the name can resolve to either. Hosted models and model servers
    on another machine have no endpoint here: the hardened mode does not let the worker reach them."""
    endpoints: set[ModelEndpoint] = set()
    for model_settings in app_config.models_by_name.values():
        if model_settings.is_hosted:
            continue
        endpoints.update(_loopback_endpoints_of(model_settings))
    return tuple(sorted(endpoints))


def model_label(model_name: str) -> str:
    return "[model]" if model_name == DEFAULT_MODEL_NAME else f"[models.{model_name}]"


def routed_hosted_model_names(app_config: AppConfig) -> tuple[str, ...]:
    """The hosted models some role runs on, sorted."""
    routed = model_names_routed_to_roles(app_config)
    return tuple(
        sorted(name for name, settings in app_config.models_by_name.items() if settings.is_hosted and name in routed)
    )


def roles_on_hosted_models(app_config: AppConfig) -> tuple[str, ...]:
    """The roles whose prompts go to a hosted model, sorted."""
    hosted_names = set(routed_hosted_model_names(app_config))
    return tuple(sorted(role for role, limits in app_config.role_limits.items() if limits.model in hosted_names))


def hosted_model_opt_in(app_config: AppConfig) -> bool:
    """True when the settings opt in to a hosted model: hosted models are allowed and a role is routed to one."""
    return app_config.privacy.allow_hosted_models and bool(routed_hosted_model_names(app_config))


def worker_hosted_api_networks(app_config: AppConfig) -> tuple[str, ...]:
    """The networks the units that call the model may reach besides this machine: the hosted API's published
    ranges (the one list in security/egress_guard.py) with the opt-in, none without it."""
    return ANTHROPIC_API_NETWORKS if hosted_model_opt_in(app_config) else ()


def hosted_key_file_names(app_config: AppConfig) -> tuple[str, ...]:
    """The file names (in <home>/model-credentials/) of the API keys of the routed hosted models, sorted, without
    repeats. Only meaningful once `hardened_mode_problems` found nothing to refuse."""
    names = {
        Path(app_config.models_by_name[name].api_key_file).name
        for name in routed_hosted_model_names(app_config)
        if app_config.models_by_name[name].api_key_file
    }
    return tuple(sorted(names))


def lock_file_includes_extra(lock_path: Path, extra: str) -> bool:
    """True when uv.lock pins the optional dependency group `extra` of the project: the project's entry lists it
    under optional-dependencies and every package it names has its own entry. Read only, nothing is resolved.
    deploy/lock_file_has_extra.py applies the same rule for deploy/install_application.sh."""
    try:
        lock = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return False
    packages = [package for package in lock.get("package", []) if isinstance(package, dict)]
    project = next((package for package in packages if package.get("name") == "paperwatch"), {})
    extra_dependencies = project.get("optional-dependencies", {}).get(extra, [])
    names = {dependency.get("name") for dependency in extra_dependencies if isinstance(dependency, dict)}
    return bool(names) and names <= {package.get("name") for package in packages}


def hardened_mode_problems(
    app_config: AppConfig, *, installs_embedding_model: bool, lock_file: Path | None = None
) -> list[str]:
    """One sentence per setting the hardened deployment cannot honour; empty when it can honour them all.
    `installs_embedding_model`: ./setup.sh installs the screening model (into `models/<embedding model>`).
    `lock_file`: uv.lock of the repository that will be installed; with a hosted opt-in it must pin the hosted
    backend's extra (not checked when None)."""
    home_dir = app_config.home_dir
    problems: list[str] = []
    default_access = AccessSettings()
    for key in ("collector_account", "worker_account", "shared_state_group"):
        if getattr(app_config.access, key) != getattr(default_access, key):
            problems.append(
                f"[access] {key} = '{getattr(app_config.access, key)}': the hardened deployment creates and uses "
                f"'{getattr(default_access, key)}' only"
            )
    expected_places = {
        "[paths] state_dir": (app_config.paths.state_dir, PathSettings().state_dir),
        "[paths] output_dir": (app_config.paths.output_dir, PathSettings().output_dir),
        "[collector] credentials_file": (app_config.collector.credentials_file, CollectorSettings().credentials_file),
        "[collection] local_sources_dir": (
            app_config.collection.local_sources_dir,
            CollectionSettings().local_sources_dir,
        ),
    }
    if installs_embedding_model:
        expected_places["[screening] embedding_model_dir"] = (
            app_config.screening.embedding_model_dir,
            f"models/{app_config.screening.embedding_model}",
        )
    for label, (configured_path, supported_path) in expected_places.items():
        if not _same_place(home_dir, configured_path, supported_path):
            problems.append(
                f"{label} = '{configured_path}': the hardened deployment sets up '{supported_path}' inside the home "
                "only (its accounts, permissions and service sandboxes are made for that place)"
            )
    routed_hosted = routed_hosted_model_names(app_config)
    for model_name, model_settings in sorted(app_config.models_by_name.items()):
        label = model_label(model_name)
        if model_settings.is_hosted:
            if model_name in routed_hosted:
                problems.extend(_hosted_model_problems(label, model_settings))
            continue
        if not _loopback_endpoints_of(model_settings):
            host = urllib.parse.urlparse(model_settings.resolved_base_url).hostname
            problems.append(
                f"{label} base_url host '{host}' is not on this machine: the hardened deployment lets the worker "
                "reach loopback addresses only"
            )
    if routed_hosted and lock_file is not None and not lock_file_includes_extra(lock_file, HOSTED_BACKEND_EXTRA):
        problems.append(
            f"a role runs on a hosted model, which needs the optional '{HOSTED_BACKEND_EXTRA}' dependencies, and "
            f"{lock_file} does not pin them (the hardened install takes only what uv.lock pins): run `uv lock` "
            "(it needs the network), then ./setup.sh again"
        )
    return problems


def _hosted_model_problems(label: str, model_settings: ModelSettings) -> list[str]:
    """What keeps a routed hosted model from the hardened mode: the firewall opens only the provider's own published
    addresses, and the key must be a file setup can install for the worker account alone."""
    problems: list[str] = []
    parsed_url = urllib.parse.urlparse(model_settings.resolved_base_url)
    if not (
        parsed_url.scheme == "https"
        and (parsed_url.hostname or "").lower() == ANTHROPIC_API_HOST
        and parsed_url.port in (None, 443)
    ):
        problems.append(
            f"{label} base_url '{model_settings.resolved_base_url}' is not the provider's own API "
            f"(https://{ANTHROPIC_API_HOST}): the hardened firewall can open only the provider's published addresses"
        )
    key_path = Path(model_settings.api_key_file)
    if not (
        model_settings.api_key_file
        and not key_path.is_absolute()
        and len(key_path.parts) == 2
        and key_path.parts[0] == HOSTED_KEY_DIR_NAME
        and HOSTED_KEY_FILE_NAME_PATTERN.fullmatch(key_path.name)
    ):
        problems.append(
            f"{label} api_key_file = '{model_settings.api_key_file}': in mode \"hardened\" the key is a file setup "
            f'installs for the worker account alone, so set api_key_file = "{HOSTED_KEY_DIR_NAME}/<file name>" '
            "(the services get no environment variable with a key)"
        )
    return problems


def describe_hosted_model_opt_in(app_config: AppConfig) -> str:
    """The one statement setup prints when the hardened mode opens the hosted API (what leaves the machine)."""
    networks = ", ".join(ANTHROPIC_API_NETWORKS)
    roles = ", ".join(roles_on_hosted_models(app_config))
    models = ", ".join(model_label(name) for name in routed_hosted_model_names(app_config))
    return (
        f"hosted model opt-in ({models}): the worker account {app_config.access.worker_account} may connect over "
        f"HTTPS (port 443) to the hosted API's published addresses ({networks}) and look up names through the local "
        f"resolver 127.0.0.53; the prompts of the roles {roles} (paper text, and a topic's private question for the "
        "roles that read it) leave this machine. The collector cannot reach the API; every other address stays "
        "closed to the worker."
    )


def describe_hardened_mode_refusal(problems: list[str]) -> str:
    return 'mode "hardened" cannot honour these settings: ' + "; ".join(problems)


HARDENED_MODE_REFUSAL_HINT = (
    'remove these settings (the defaults are what the hardened deployment supports), or use mode = "local"'
)


def _loopback_endpoints_of(model_settings: ModelSettings) -> tuple[ModelEndpoint, ...]:
    parsed_url = urllib.parse.urlparse(model_settings.resolved_base_url)
    host = (parsed_url.hostname or "").lower()
    port = parsed_url.port or (443 if parsed_url.scheme == "https" else 80)
    if host == LOCALHOST_NAME:
        return (ModelEndpoint(IPV4_LOOPBACK_ADDRESS, port), ModelEndpoint(IPV6_LOOPBACK_ADDRESS, port))
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return ()
    if not address.is_loopback:
        return ()
    return (ModelEndpoint(str(address), port),)


def _same_place(home_dir: Path, configured_path: str, supported_path: str) -> bool:
    return os.path.normpath(resolve_against_home(home_dir, configured_path)) == os.path.normpath(
        resolve_against_home(home_dir, supported_path)
    )
