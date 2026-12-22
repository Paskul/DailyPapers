"""The hardened deployment's contract with the settings (which settings it refuses, which model addresses its egress
rules open), the daily schedule's unit ordering, and what ./setup.sh does in local mode, run end to end with
stand-in commands: a private home, the extractor kept by --settings-only, a --check that changes nothing, and closing
advice that names real commands."""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from paperwatch.app.context import AppContext
from paperwatch.config import load_app_config
from paperwatch.config.unit_names import (
    DAILY_COLLECT_SERVICE,
    DAILY_REPORT_SERVICE,
    DAILY_WORKER_SERVICE,
)
from paperwatch.core.errors import ConfigurationError
from paperwatch.deployment.daily_schedule import SCOPE_SYSTEM, render_daily_units
from paperwatch.deployment.hardened_settings import (
    ModelEndpoint,
    lock_file_includes_extra,
    worker_hosted_api_networks,
    worker_model_endpoints,
)
from paperwatch.deployment.settings_file import (
    ExtractorChoice,
    build_example_settings_text,
    read_extractor_choice,
    record_extractor_choice,
    stage_settings,
)
from paperwatch.interfaces.cli.commands import access_check_command
from paperwatch.interfaces.cli.commands.check_results import WARN
from paperwatch.security.egress_guard import ANTHROPIC_API_NETWORKS

REPOSITORY_DIR = Path(__file__).parent.parent
IMAGE_ID = "b7876baf276b9e60127acd6856db59e88faabc17eeff4b54bd3e91313c545edd"
OTHER_IMAGE_ID = "c" * 64


def settings_text(*, mode: str = "local", home: str = "/srv/paperwatch-test", extra: str = "", **setup) -> str:
    """The example settings with [setup] values replaced and `extra` TOML appended (after the topics)."""
    replacements = {"mode": mode, "home": home, "credentials_file": "", **setup}
    lines = build_example_settings_text().splitlines()
    for key, value in replacements.items():
        rendered = f'"{value}"' if isinstance(value, str) else str(value).lower()
        index = next(i for i, line in enumerate(lines) if line.startswith(f"{key} = "))
        lines[index] = f"{key} = {rendered}"
    return "\n".join(lines) + "\n" + textwrap.dedent(extra)


def replace_in_table(text: str, table: str, key: str, value: str) -> str:
    """Set `key = value` (TOML literal) in `[table]` of a settings text that already has the key there."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.split("#")[0].strip() == f"[{table}]")
    for index in range(start + 1, len(lines)):
        if lines[index].startswith(f"{key} = ") or lines[index].startswith(f"{key}="):
            lines[index] = f"{key} = {value}"
            return "\n".join(lines) + "\n"
        if lines[index].startswith("["):
            break
    raise AssertionError(f"[{table}] {key} not found")


def write_settings(directory: Path, text: str) -> Path:
    settings_path = directory / "settings" / "paperwatch.toml"
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(text)
    return settings_path


def staged_environment(stage_dir: Path) -> dict[str, str]:
    script = f"set -a; source '{stage_dir / 'setup.env'}'; env -0"
    output = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True, env={}).stdout
    return dict(entry.split("=", 1) for entry in output.split("\0") if "=" in entry)


SECOND_AND_THIRD_LOCAL_MODELS = """
    [models.second]
    backend = "llama_cpp"
    base_url = "http://localhost:8081/v1"
    model_alias = "second"

    [models.third]
    backend = "llama_cpp"
    base_url = "http://[::1]:8082/v1"
    model_alias = "third"
"""


# --------------------------------------------------------------------------------------------------------------------
# What the hardened mode honours, and what its egress rules open
# --------------------------------------------------------------------------------------------------------------------


def test_every_local_model_address_is_an_egress_endpoint_in_each_loopback_form(tmp_path):
    settings_path = write_settings(tmp_path, settings_text(mode="hardened", extra=SECOND_AND_THIRD_LOCAL_MODELS))
    stage_settings(settings_path, tmp_path / "stage")
    endpoints = worker_model_endpoints(load_app_config(tmp_path / "stage"))
    assert endpoints == (
        ModelEndpoint("127.0.0.1", 8080),
        ModelEndpoint("127.0.0.1", 8081),
        ModelEndpoint("::1", 8081),
        ModelEndpoint("::1", 8082),
    )
    assert staged_environment(tmp_path / "stage")["WORKER_MODEL_ENDPOINTS"] == (
        "127.0.0.1:8080 127.0.0.1:8081 [::1]:8081 [::1]:8082"
    )


HOSTED_MODEL = """
    [models.hosted]
    backend = "anthropic"
    model = "claude-opus-5-5"
"""
ROUTED_HOSTED_MODEL = textwrap.dedent(HOSTED_MODEL) + 'api_key_file = "model-credentials/anthropic_api_key"\n'
KEY_FILE_NAME = "anthropic_api_key"
STAND_IN_KEY = "sk-test-stand-in-0000"
LOCK_WITH_THE_HOSTED_EXTRA = """\
version = 1

[[package]]
name = "anthropic"
version = "0.99.0"

[[package]]
name = "paperwatch"
version = "0.1.0"

[package.optional-dependencies]
anthropic = [
    { name = "anthropic" },
]
"""
LOCK_WITHOUT_THE_HOSTED_EXTRA = """\
version = 1

[[package]]
name = "paperwatch"
version = "0.1.0"
"""


def hosted_opt_in(text: str, *, model: str = ROUTED_HOSTED_MODEL, role: str | None = "reviewer") -> str:
    """Allow hosted models, add `model` (TOML for [models.hosted]) and route `role` to it (None: no role)."""
    text = replace_in_table(text, "privacy", "allow_hosted_models", "true")
    if role is not None:
        text = replace_in_table(text, f"roles.{role}", "model", '"hosted"')
    return text + "\n" + textwrap.dedent(model)


def put_key_in_place(settings_dir: Path, *, mode: int = 0o600) -> Path:
    key_path = settings_dir / "model-credentials" / KEY_FILE_NAME
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(STAND_IN_KEY + "\n")
    key_path.chmod(mode)
    return key_path


def write_lock(directory: Path, text: str) -> Path:
    lock_path = directory / "uv.lock"
    lock_path.write_text(text)
    return lock_path


@pytest.mark.parametrize(
    ("edit", "refused_setting"),
    [
        (lambda text: replace_in_table(text, "access", "worker_account", '"someone-else"'), "worker_account"),
        (lambda text: replace_in_table(text, "access", "shared_state_group", '"staff"'), "shared_state_group"),
        (lambda text: replace_in_table(text, "paths", "output_dir", '"/srv/vault/papers"'), "output_dir"),
        (lambda text: replace_in_table(text, "paths", "state_dir", '"data"'), "state_dir"),
        (
            lambda text: replace_in_table(text, "collector", "credentials_file", '"keys/collector.toml"'),
            "credentials_file",
        ),
        (lambda text: replace_in_table(text, "collection", "local_sources_dir", '"pdfs"'), "local_sources_dir"),
        (
            lambda text: replace_in_table(text, "screening", "embedding_model_dir", '"elsewhere/model"'),
            "embedding_model_dir",
        ),
        (
            lambda text: hosted_opt_in(text, model=HOSTED_MODEL),
            "api_key_file = '': in mode \"hardened\" the key is a file setup installs",
        ),
        (
            lambda text: hosted_opt_in(
                text,
                model=ROUTED_HOSTED_MODEL
                + 'base_url = "https://llm.example.org"\nsend_api_key_and_prompts_to_base_url_host = true\n',
            ),
            "is not the provider's own API",
        ),
        (
            lambda text: replace_in_table(
                replace_in_table(text, "model", "base_url", '"http://192.168.1.20:8080/v1"'),
                "model",
                "allow_non_loopback_host",
                "true",
            ),
            "not on this machine",
        ),
    ],
)
def test_hardened_setup_refuses_settings_its_scripts_and_sandbox_cannot_honour(tmp_path, edit, refused_setting):
    hardened_text = edit(settings_text(mode="hardened"))
    with pytest.raises(ConfigurationError, match=refused_setting) as refusal:
        stage_settings(write_settings(tmp_path / "hardened", hardened_text), tmp_path / "hardened" / "stage")
    assert 'mode = "local"' in (refusal.value.operator_hint or "")
    local_text = edit(settings_text(mode="local", home=str(tmp_path / "home")))
    stage_settings(write_settings(tmp_path / "local", local_text), tmp_path / "local" / "stage")  # accepted


def test_hardened_setup_accepts_other_spellings_of_the_supported_places_and_an_unused_hosted_model(tmp_path):
    text = replace_in_table(settings_text(mode="hardened"), "paths", "state_dir", '"./state/"')
    text = replace_in_table(text, "privacy", "allow_hosted_models", "true") + textwrap.dedent(HOSTED_MODEL)
    stage_settings(write_settings(tmp_path, text), tmp_path / "stage")
    assert staged_environment(tmp_path / "stage")["WORKER_MODEL_ENDPOINTS"] == "127.0.0.1:8080"


# --------------------------------------------------------------------------------------------------------------------
# The hosted model opt-in: only [privacy] allow_hosted_models = true with a role routed to a hosted model opens anything
# --------------------------------------------------------------------------------------------------------------------


def stage_hardened(tmp_path: Path, text: str, *, lock: str | None = LOCK_WITH_THE_HOSTED_EXTRA) -> list[str]:
    settings_path = write_settings(tmp_path, text)
    lock_file = write_lock(tmp_path, lock) if lock is not None else None
    return stage_settings(settings_path, tmp_path / "stage", lock_file=lock_file)


def worker_units_of(app_config) -> dict[str, str]:
    """{unit name: text} of every unit that runs the model: the daily worker and report."""
    daily = render_daily_units(
        app_config, scope=SCOPE_SYSTEM, paperwatch_executable=Path("/opt/pw/paperwatch"), collector_uid=990
    )
    return {
        DAILY_WORKER_SERVICE: daily[DAILY_WORKER_SERVICE],
        DAILY_REPORT_SERVICE: daily[DAILY_REPORT_SERVICE],
        DAILY_COLLECT_SERVICE: daily[DAILY_COLLECT_SERVICE],
    }


def address_allow_lines(unit_text: str) -> list[str]:
    return [line for line in unit_lines(unit_text) if line.startswith("IPAddress")]


@pytest.mark.parametrize(
    "edit",
    [
        lambda text: text,
        lambda text: replace_in_table(text, "privacy", "allow_hosted_models", "true"),
        lambda text: hosted_opt_in(text, role=None),  # a hosted model no role runs on
    ],
    ids=["defaults", "privacy-only", "hosted-model-without-a-role"],
)
def test_without_a_role_on_a_hosted_model_nothing_is_opened_and_the_units_stay_local(tmp_path, edit):
    lines = stage_hardened(tmp_path, edit(settings_text(mode="hardened")), lock=LOCK_WITHOUT_THE_HOSTED_EXTRA)
    environment = staged_environment(tmp_path / "stage")
    assert environment["HOSTED_MODEL_API"] == "0"
    assert environment["INSTALL_EXTRAS"] == environment["HOSTED_KEY_FILES"] == environment["HOSTED_KEY_DIR"] == ""
    assert not any("hosted model opt-in" in line for line in lines)
    app_config = load_app_config(tmp_path / "stage")
    assert worker_hosted_api_networks(app_config) == ()
    for unit_name, unit_text in worker_units_of(app_config).items():
        if unit_name == DAILY_COLLECT_SERVICE:
            continue
        assert address_allow_lines(unit_text) == ["IPAddressDeny=any", "IPAddressAllow=localhost"], unit_name


def test_a_role_on_a_hosted_model_opens_its_api_to_the_worker_units_and_installs_its_key_and_sdk(tmp_path):
    put_key_in_place(tmp_path / "settings")
    lines = stage_hardened(tmp_path, hosted_opt_in(settings_text(mode="hardened")))
    environment = staged_environment(tmp_path / "stage")
    assert environment["HOSTED_MODEL_API"] == "1"
    assert environment["INSTALL_EXTRAS"] == "anthropic"
    assert environment["HOSTED_KEY_FILES"] == KEY_FILE_NAME
    assert environment["HOSTED_KEY_SOURCE_DIR"] == str((tmp_path / "settings" / "model-credentials").resolve())
    assert environment["HOSTED_KEY_DIR"] == "/srv/paperwatch-test/model-credentials"
    notices = [line for line in lines if "hosted model opt-in" in line]
    assert len(notices) == 1
    for statement in ("paperwatch-worker", "port 443", *ANTHROPIC_API_NETWORKS, "127.0.0.53", "reviewer"):
        assert statement in notices[0], statement
    assert STAND_IN_KEY not in "\n".join(lines) + (tmp_path / "stage" / "setup.env").read_text()
    app_config = load_app_config(tmp_path / "stage")
    expected_allow = "IPAddressAllow=" + " ".join(["localhost", *ANTHROPIC_API_NETWORKS])
    for unit_name, unit_text in worker_units_of(app_config).items():
        if unit_name == DAILY_COLLECT_SERVICE:
            assert "IPAddressAllow" not in unit_text and "paperwatch-collector" in unit_text
            continue
        assert address_allow_lines(unit_text) == ["IPAddressDeny=any", expected_allow], unit_name
    rendered = run_render_script("--allow-hosted-model-api")
    assert rendered.returncode == 0, rendered.stderr
    assert worker_accept_rules(rendered.stdout) == [
        'meta skuid "paperwatch-worker" ip daddr 127.0.0.1 tcp dport 8080 accept',
        'meta skuid "paperwatch-worker" ip daddr 127.0.0.53 udp dport 53 accept',
        'meta skuid "paperwatch-worker" ip daddr 127.0.0.53 tcp dport 53 accept',
        'meta skuid "paperwatch-worker" ip daddr @hosted_model_api_ipv4 tcp dport 443 accept',
        'meta skuid "paperwatch-worker" ip6 daddr @hosted_model_api_ipv6 tcp dport 443 accept',
    ]


def test_the_rendered_rules_open_the_hosted_api_only_when_asked_and_never_to_the_collector():
    default_rules = run_render_script().stdout
    assert "hosted_model_api" not in "\n".join(worker_accept_rules(default_rules))
    collector_rules = [
        line.strip()
        for line in default_rules.splitlines()
        if line.strip().startswith('meta skuid "paperwatch-collector"')
    ]
    assert 'meta skuid "paperwatch-collector" ip daddr @hosted_model_api_ipv4 counter drop' in collector_rules
    assert 'meta skuid "paperwatch-collector" ip6 daddr @hosted_model_api_ipv6 counter drop' in collector_rules
    first_accept = next(i for i, line in enumerate(collector_rules) if "tcp dport 443 accept" in line)
    assert all(
        collector_rules.index(rule) < first_accept for rule in collector_rules if "hosted_model_api" in rule
    )  # dropped before the collector's public HTTPS rule can accept them
    hosted_collector_rules = [
        line
        for line in run_render_script("--allow-hosted-model-api").stdout.splitlines()
        if line.strip().startswith('meta skuid "paperwatch-collector"')
    ]
    assert [line.strip() for line in hosted_collector_rules] == collector_rules


def test_the_hosted_api_networks_are_one_list_shared_by_the_egress_guard_the_firewall_and_the_units(tmp_path):
    template = (REPOSITORY_DIR / "deploy" / "nftables" / "paperwatch-egress.nft").read_text()
    template_networks = []
    for set_name in ("hosted_model_api_ipv4", "hosted_model_api_ipv6"):
        set_body = re.search(rf"set {set_name} \{{(.*?)\}}\s*\}}", template, re.DOTALL)
        assert set_body, set_name
        elements = re.search(r"elements = \{(.*)", set_body.group(1), re.DOTALL)
        assert elements, set_name
        template_networks += [element.strip() for element in elements.group(1).split(",") if element.strip()]
    assert sorted(template_networks) == sorted(ANTHROPIC_API_NETWORKS)
    rule_lines = [line for line in template.splitlines() if not line.lstrip().startswith("# ")]
    literal_addresses = re.findall(r"\b\d+\.\d+\.\d+\.\d+/\d+|\b[0-9a-f]{1,4}:[0-9a-f:]*/\d+", "\n".join(rule_lines))
    hosted_literals = [address for address in literal_addresses if address in template_networks]
    assert sorted(hosted_literals) == sorted(ANTHROPIC_API_NETWORKS)  # written once, in the sets
    put_key_in_place(tmp_path / "settings")
    stage_hardened(tmp_path, hosted_opt_in(settings_text(mode="hardened")))
    assert worker_hosted_api_networks(load_app_config(tmp_path / "stage")) is ANTHROPIC_API_NETWORKS


@pytest.mark.skipif(os.name != "posix", reason="file modes")
@pytest.mark.parametrize(
    ("prepare", "reason"),
    [
        (lambda settings_dir: None, "it is missing"),
        (lambda settings_dir: put_key_in_place(settings_dir, mode=0o640), "other accounts can access it"),
        (lambda settings_dir: put_key_in_place(settings_dir).write_text(""), "it is empty"),
    ],
    ids=["missing", "group-readable", "empty"],
)
def test_a_hosted_opt_in_without_its_key_in_place_is_refused_with_where_it_must_be(tmp_path, prepare, reason):
    prepare(tmp_path / "settings")
    with pytest.raises(ConfigurationError) as refusal:
        stage_hardened(tmp_path, hosted_opt_in(settings_text(mode="hardened")))
    message = str(refusal.value)
    source_path = (tmp_path / "settings" / "model-credentials" / KEY_FILE_NAME).resolve()
    assert f"the hosted model's API key must be in {source_path}, alone on one line, owned by " in message
    assert "with mode 0600 (./setup.sh installs it as /srv/paperwatch-test/model-credentials/" in message
    assert "owned by paperwatch-worker with mode 0600)" in message
    assert reason in message
    assert not (tmp_path / "stage" / "setup.env").exists()


def test_a_hosted_opt_in_is_refused_when_the_lock_does_not_pin_the_hosted_sdk(tmp_path):
    put_key_in_place(tmp_path / "settings")
    with pytest.raises(ConfigurationError, match=r"does not pin them .*run `uv lock`.* then ./setup.sh again"):
        stage_hardened(tmp_path, hosted_opt_in(settings_text(mode="hardened")), lock=LOCK_WITHOUT_THE_HOSTED_EXTRA)
    assert not (tmp_path / "stage" / "setup.env").exists()


@pytest.mark.parametrize(
    ("lock_text", "pinned"),
    [
        (LOCK_WITH_THE_HOSTED_EXTRA, True),
        (LOCK_WITHOUT_THE_HOSTED_EXTRA, False),
        (LOCK_WITH_THE_HOSTED_EXTRA.replace('[[package]]\nname = "anthropic"\nversion = "0.99.0"\n', ""), False),
        ("not toml [", False),
    ],
    ids=["pinned", "no-extra", "extra-without-its-package", "unreadable"],
)
def test_the_install_script_and_the_settings_check_read_the_lock_the_same_way(tmp_path, lock_text, pinned):
    lock_path = write_lock(tmp_path, lock_text)
    assert lock_file_includes_extra(lock_path, "anthropic") is pinned
    result = subprocess.run(
        [sys.executable, "-I", str(REPOSITORY_DIR / "deploy" / "lock_file_has_extra.py"), str(lock_path), "anthropic"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == (0 if pinned else 1), result.stderr


def test_the_repository_lock_is_read_without_error():
    """The maintainer regenerates uv.lock with the extra before publishing; until then it may not pin it."""
    assert lock_file_includes_extra(REPOSITORY_DIR / "uv.lock", "anthropic") in (True, False)


def run_render_script(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(REPOSITORY_DIR / "deploy" / "render_egress_rules.sh"), *arguments],
        capture_output=True,
        text=True,
        check=False,
    )


def worker_accept_rules(rendered_rules: str) -> list[str]:
    return [
        line.strip()
        for line in rendered_rules.splitlines()
        if line.strip().startswith('meta skuid "paperwatch-worker"') and line.strip().endswith("accept")
    ]


def test_rendered_egress_rules_let_the_worker_reach_exactly_the_configured_local_models(tmp_path):
    settings_path = write_settings(tmp_path, settings_text(mode="hardened", extra=SECOND_AND_THIRD_LOCAL_MODELS))
    stage_settings(settings_path, tmp_path / "stage")
    endpoint_arguments = staged_environment(tmp_path / "stage")["WORKER_MODEL_ENDPOINTS"].split()
    result = run_render_script(
        *(argument for endpoint in endpoint_arguments for argument in ("--model-endpoint", endpoint))
    )
    assert result.returncode == 0, result.stderr
    assert worker_accept_rules(result.stdout) == [
        'meta skuid "paperwatch-worker" ip daddr 127.0.0.1 tcp dport 8080 accept',
        'meta skuid "paperwatch-worker" ip daddr 127.0.0.1 tcp dport 8081 accept',
        'meta skuid "paperwatch-worker" ip6 daddr ::1 tcp dport 8081 accept',
        'meta skuid "paperwatch-worker" ip6 daddr ::1 tcp dport 8082 accept',
    ]
    worker_lines = [line for line in result.stdout.splitlines() if 'skuid "paperwatch-worker"' in line]
    assert worker_lines[-1].strip().startswith('meta skuid "paperwatch-worker" counter drop')  # then all else dropped
    rule_lines = [line for line in result.stdout.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    assert not [line for line in rule_lines if re.search(r"@[A-Z_]+@", line)]  # no placeholder left
    assert "#MODEL_ENDPOINT_RULES#" not in [line.strip() for line in result.stdout.splitlines()]  # replaced


def test_rendered_egress_rules_default_to_the_default_model_and_refuse_anything_but_loopback():
    assert worker_accept_rules(run_render_script().stdout) == [
        'meta skuid "paperwatch-worker" ip daddr 127.0.0.1 tcp dport 8080 accept'
    ]
    for endpoint in ("10.0.0.5:8080", "[2001:db8::1]:8080", "localhost:8080", "127.0.0.1:0", "127.0.0.1:65536"):
        result = run_render_script("--model-endpoint", endpoint)
        assert result.returncode == 2 and result.stdout == "", endpoint


# --------------------------------------------------------------------------------------------------------------------
# The daily schedule
# --------------------------------------------------------------------------------------------------------------------


def unit_lines(unit_text: str) -> list[str]:
    return [line for line in unit_text.splitlines() if line.strip() and not line.lstrip().startswith("#")]


def test_a_collect_never_starts_the_worker_so_it_cannot_stop_a_running_report(tmp_path):
    stage_settings(write_settings(tmp_path, settings_text(mode="hardened")), tmp_path / "stage")
    units = render_daily_units(
        load_app_config(tmp_path / "stage"),
        scope=SCOPE_SYSTEM,
        paperwatch_executable=Path("/opt/pw/paperwatch"),
        collector_uid=990,
    )
    collect_lines = unit_lines(units[DAILY_COLLECT_SERVICE])
    assert not any(
        line.split("=", 1)[0] in {"Wants", "Requires", "BindsTo", "Upholds", "PartOf"} for line in collect_lines
    )
    assert DAILY_WORKER_SERVICE not in "\n".join(collect_lines)
    assert f"Conflicts={DAILY_WORKER_SERVICE}" in unit_lines(units[DAILY_REPORT_SERVICE])  # the report still takes over


# --------------------------------------------------------------------------------------------------------------------
# The extractor choice that --settings-only keeps
# --------------------------------------------------------------------------------------------------------------------


def test_settings_only_staging_installs_the_extractor_the_last_full_run_chose(tmp_path):
    settings_path = write_settings(tmp_path, settings_text(home=str(tmp_path / "home")))
    choice_path = tmp_path / "settings" / ".extractor-choice"
    record_extractor_choice(choice_path, ExtractorChoice(image=IMAGE_ID, container_runtime="docker"))
    stage_settings(settings_path, tmp_path / "stage", recorded_extractor_choice=choice_path)
    staged = load_app_config(tmp_path / "stage")
    assert (staged.extractor.image, staged.extractor.container_runtime) == (IMAGE_ID, "docker")


def test_an_image_pinned_in_the_settings_after_the_full_run_wins_over_the_recorded_one(tmp_path):
    text = replace_in_table(settings_text(home=str(tmp_path / "home")), "extractor", "image", f'"{OTHER_IMAGE_ID}"')
    choice_path = tmp_path / "settings" / ".extractor-choice"
    settings_path = write_settings(tmp_path, text)
    record_extractor_choice(choice_path, ExtractorChoice(configured_image="", image=IMAGE_ID))
    lines = stage_settings(settings_path, tmp_path / "stage", recorded_extractor_choice=choice_path)
    assert load_app_config(tmp_path / "stage").extractor.image == OTHER_IMAGE_ID
    assert any("changed since the last full ./setup.sh" in line for line in lines)


def test_a_recorded_extractor_choice_is_validated_when_read(tmp_path):
    choice_path = tmp_path / ".extractor-choice"
    record_extractor_choice(choice_path, ExtractorChoice(configured_image="", image=IMAGE_ID, container_runtime=""))
    assert read_extractor_choice(choice_path) == ExtractorChoice(image=IMAGE_ID)
    choice_path.write_text("image=../../etc\n")
    with pytest.raises(ConfigurationError, match="64 hex"):
        read_extractor_choice(choice_path)
    choice_path.write_text("container_runtime=/tmp/runtime\n")
    with pytest.raises(ConfigurationError, match="container runtime"):
        read_extractor_choice(choice_path)
    with pytest.raises(ConfigurationError):
        record_extractor_choice(choice_path, ExtractorChoice(image="not-an-id"))


# --------------------------------------------------------------------------------------------------------------------
# ./setup.sh in local mode, end to end with stand-in commands (no uv, no network, no container runtime)
# --------------------------------------------------------------------------------------------------------------------

STAND_IN_UV = """#!/bin/bash
echo "uv $*" >> "$(dirname "$0")/calls.log"
if [[ "$1" == sync ]]; then exit 0; fi
if [[ "$1 $2" == "python find" ]]; then exit 1; fi
if [[ "$1" == run ]]; then
    shift; project=""
    while [[ "$1" == --* ]]; do case "$1" in --project) project="$2"; shift 2;; *) shift;; esac; done
    [[ "$1" == python ]] && shift
    PYTHONPATH="$project/src" PYTHONDONTWRITEBYTECODE=1 exec "{python}" "$@"
fi
exit 1
"""
STAND_IN_PODMAN = """#!/bin/bash
echo "podman $*" >> "$(dirname "$0")/calls.log"
[[ "$1 $2" == "image inspect" && "$3" == "{image}" ]] && exit 0
exit 1
"""
STAND_IN_PAPERWATCH = """#!/bin/bash
PYTHONPATH="{source}" PYTHONDONTWRITEBYTECODE=1 exec "{python}" -m paperwatch "$@"
"""


@pytest.fixture
def setup_sandbox(tmp_path):
    """A repository copy whose setup.sh runs with stand-in uv and podman; HOME and the paperwatch home are under
    tmp_path. Returns a function that runs setup.sh with arguments."""
    repository = tmp_path / "repository"
    (repository / "settings").mkdir(parents=True)
    shutil.copy2(REPOSITORY_DIR / "setup.sh", repository / "setup.sh")
    (repository / "src").symlink_to(REPOSITORY_DIR / "src")
    (repository / "deploy").symlink_to(REPOSITORY_DIR / "deploy")
    venv_bin = repository / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    stand_ins = tmp_path / "stand-ins"
    stand_ins.mkdir()
    for path, text in (
        (stand_ins / "uv", STAND_IN_UV.format(python=sys.executable)),
        (stand_ins / "podman", STAND_IN_PODMAN.format(image=IMAGE_ID)),
        (venv_bin / "paperwatch", STAND_IN_PAPERWATCH.format(source=REPOSITORY_DIR / "src", python=sys.executable)),
        (venv_bin / "python", f'#!/bin/bash\nPYTHONPATH="{REPOSITORY_DIR / "src"}" exec "{sys.executable}" "$@"\n'),
    ):
        path.write_text(text)
        path.chmod(0o755)
    (tmp_path / "user-home").mkdir()
    (tmp_path / "temporary").mkdir()
    environment = {
        "PATH": f"{stand_ins}:/usr/bin:/bin",
        "HOME": str(tmp_path / "user-home"),
        "TMPDIR": str(tmp_path / "temporary"),
        "LANG": "C.UTF-8",
    }

    def run_setup(*arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(repository / "setup.sh"), *arguments],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
            env=environment,
            cwd=tmp_path,
        )

    run_setup.repository = repository  # type: ignore[attr-defined]
    run_setup.calls_log = stand_ins / "calls.log"  # type: ignore[attr-defined]
    return run_setup


def write_local_settings(repository: Path, home_dir: Path) -> None:
    text = settings_text(mode="local", home=str(home_dir), install_embedding_model=False, build_extractor_image=True)
    (repository / "settings" / "paperwatch.toml").write_text(text)
    (repository / "settings" / ".extractor-image-id").write_text(IMAGE_ID + "\n")  # an image an earlier run built


def mode_of(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_setup_check_without_a_settings_file_changes_nothing_and_runs_no_uv(setup_sandbox):
    result = setup_sandbox("--check")
    assert result.returncode == 1
    assert "does not exist" in result.stderr and "nothing was changed" in result.stderr
    assert not (setup_sandbox.repository / "settings" / "paperwatch.toml").exists()
    assert not setup_sandbox.calls_log.exists() or "uv sync" not in setup_sandbox.calls_log.read_text()


def test_setup_check_with_settings_never_lets_uv_sync_or_run(setup_sandbox, tmp_path):
    write_local_settings(setup_sandbox.repository, tmp_path / "home")
    result = setup_sandbox("--check")
    assert result.returncode == 0, result.stderr
    calls = setup_sandbox.calls_log.read_text() if setup_sandbox.calls_log.exists() else ""
    assert "uv sync" not in calls and "uv run" not in calls
    assert not (tmp_path / "home").exists()


@pytest.mark.skipif(os.name != "posix", reason="file modes")
def test_local_setup_makes_the_home_private_and_settings_only_keeps_the_extractor(setup_sandbox, tmp_path):
    home_dir = tmp_path / "home"
    write_local_settings(setup_sandbox.repository, home_dir)
    full_run = setup_sandbox()
    assert full_run.returncode == 0, full_run.stdout + full_run.stderr
    assert mode_of(home_dir) == 0o700
    assert mode_of(home_dir / "config.toml") == 0o600 and mode_of(home_dir / "state" / "paperwatch.sqlite3") == 0o600
    assert load_app_config(home_dir).extractor.image == IMAGE_ID

    settings_only = setup_sandbox("--settings-only")
    assert settings_only.returncode == 0, settings_only.stdout + settings_only.stderr
    assert load_app_config(home_dir).extractor.image == IMAGE_ID  # still the image the full run chose
    assert "unchanged  " + str(home_dir / "config.toml") in settings_only.stdout

    # The closing advice names commands that exist for what was installed.
    assert "run --dashboard" in full_run.stdout
    assert not re.search(r"\bmonitor\b(?!_)", full_run.stdout.split("paperwatch is set up in")[1])
    assert "launchd" not in full_run.stdout + full_run.stderr


@pytest.mark.skipif(os.name != "posix", reason="file modes")
def test_local_setup_tightens_a_home_an_older_version_left_readable(setup_sandbox, tmp_path):
    home_dir = tmp_path / "home"
    write_local_settings(setup_sandbox.repository, home_dir)
    assert setup_sandbox().returncode == 0
    home_dir.chmod(0o755)
    (home_dir / "topics.toml").chmod(0o644)
    (home_dir / "state" / "paperwatch.sqlite3").chmod(0o644)
    (home_dir / "output").chmod(0o755)  # reports: where and how they are published is the user's choice
    rerun = setup_sandbox()
    assert rerun.returncode == 0, rerun.stdout + rerun.stderr
    assert "made readable by you only" in rerun.stdout and str(home_dir / "topics.toml") in rerun.stdout
    assert mode_of(home_dir) == 0o700
    assert mode_of(home_dir / "topics.toml") == 0o600 and mode_of(home_dir / "state" / "paperwatch.sqlite3") == 0o600
    assert mode_of(home_dir / "output") == 0o755


def test_settings_only_refuses_to_guess_the_extractor_when_no_full_run_recorded_it(setup_sandbox, tmp_path):
    write_local_settings(setup_sandbox.repository, tmp_path / "home")
    result = setup_sandbox("--settings-only")
    assert result.returncode == 1
    assert "Run ./setup.sh (without --settings-only) once" in result.stderr


def test_every_deploy_shell_script_parses():
    scripts = [REPOSITORY_DIR / "setup.sh", *sorted((REPOSITORY_DIR / "deploy").rglob("*.sh"))]
    for script in scripts:
        assert subprocess.run(["bash", "-n", str(script)], check=False).returncode == 0, script


# --------------------------------------------------------------------------------------------------------------------
# ./setup.sh in hardened mode with a stand-in sudo that records every call and runs none: what it would do as root
# --------------------------------------------------------------------------------------------------------------------

STAND_IN_RECORDER = """#!/bin/bash
printf '%s\\n' "{name} $*" >> "$(dirname "$0")/calls.log"
[[ "{name} $1" == "sudo cmp" ]] && exit 1   # nothing is installed yet
exit 0
"""


@pytest.fixture
def hardened_sandbox(setup_sandbox, tmp_path):
    """setup_sandbox plus stand-ins for sudo, systemctl, systemd-analyze, nft and curl that only record their
    arguments. Returns a function that writes hardened settings (and uv.lock) and runs ./setup.sh."""
    stand_ins = tmp_path / "stand-ins"
    for name in ("sudo", "systemctl", "systemd-analyze", "nft", "curl"):
        (stand_ins / name).write_text(STAND_IN_RECORDER.format(name=name))
        (stand_ins / name).chmod(0o755)
    repository = setup_sandbox.repository

    def run_hardened(text: str, *, lock: str, arguments: tuple[str, ...] = ()) -> subprocess.CompletedProcess[str]:
        (repository / "settings" / "paperwatch.toml").write_text(text)
        (repository / "settings" / ".extractor-image-id").write_text(IMAGE_ID + "\n")
        write_lock(repository, lock)
        return setup_sandbox(*arguments)

    run_hardened.repository = repository  # type: ignore[attr-defined]
    run_hardened.calls_log = setup_sandbox.calls_log  # type: ignore[attr-defined]
    return run_hardened


def hardened_settings_text(home_dir: Path) -> str:
    return settings_text(
        mode="hardened",
        home=str(home_dir),
        install_embedding_model=False,
        build_extractor_image=True,
        daily_schedule=False,
        monitor_service=False,
    )


def recorded_calls(calls_log: Path, prefix: str) -> list[str]:
    return (
        [line for line in calls_log.read_text().splitlines() if line.startswith(prefix)] if calls_log.exists() else []
    )


def test_hardened_setup_with_a_hosted_opt_in_opens_the_api_installs_the_sdk_and_the_key_for_the_worker(
    hardened_sandbox, tmp_path
):
    home_dir = tmp_path / "pw-home"
    settings_dir = hardened_sandbox.repository / "settings"
    put_key_in_place(settings_dir)
    result = hardened_sandbox(hosted_opt_in(hardened_settings_text(home_dir)), lock=LOCK_WITH_THE_HOSTED_EXTRA)
    assert result.returncode == 0, result.stdout + result.stderr
    output = result.stdout + result.stderr
    assert output.count("hosted model opt-in") == 1
    sudo_calls = recorded_calls(hardened_sandbox.calls_log, "sudo ")
    install_application = [call for call in sudo_calls if call.endswith("deploy/install_application.sh")]
    assert len(install_application) == 1 and " PAPERWATCH_EXTRAS=anthropic " in install_application[0]
    key_dir = home_dir.resolve() / "model-credentials"
    assert f"sudo install -d -o paperwatch-worker -g paperwatch-worker -m 0700 {key_dir}" in sudo_calls
    assert (
        f"sudo install -o paperwatch-worker -g paperwatch-worker -m 0600 {settings_dir.resolve()}/model-credentials/"
        f"{KEY_FILE_NAME} {key_dir}/{KEY_FILE_NAME}"
    ) in sudo_calls
    egress = [call for call in sudo_calls if "deploy/apply_egress_rules.sh" in call]
    assert len(egress) == 1 and "--allow-hosted-model-api" in egress[0].split()
    assert STAND_IN_KEY not in output + hardened_sandbox.calls_log.read_text()
    assert (settings_dir / ".hosted-model-api").read_text().strip() == "1"
    assert not home_dir.exists()  # everything in the home went through the stand-in sudo
    assert not recorded_calls(hardened_sandbox.calls_log, "curl ")


def test_hardened_setup_without_a_role_on_a_hosted_model_opens_nothing(hardened_sandbox, tmp_path):
    home_dir = tmp_path / "pw-home"
    text = hosted_opt_in(hardened_settings_text(home_dir), role=None)
    result = hardened_sandbox(text, lock=LOCK_WITHOUT_THE_HOSTED_EXTRA)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "hosted model opt-in" not in result.stdout + result.stderr
    sudo_calls = recorded_calls(hardened_sandbox.calls_log, "sudo ")
    install_application = [call for call in sudo_calls if call.endswith("deploy/install_application.sh")]
    assert len(install_application) == 1 and " PAPERWATCH_EXTRAS= " in install_application[0]
    assert not [call for call in sudo_calls if "model-credentials" in call and "install" in call.split()[:2]]
    egress = [call for call in sudo_calls if "deploy/apply_egress_rules.sh" in call]
    assert len(egress) == 1 and "--allow-hosted-model-api" not in egress[0].split()
    assert (hardened_sandbox.repository / "settings" / ".hosted-model-api").read_text().strip() == "0"


def test_hardened_setup_stops_before_any_change_when_the_lock_lacks_the_hosted_sdk(hardened_sandbox, tmp_path):
    put_key_in_place(hardened_sandbox.repository / "settings")
    result = hardened_sandbox(
        hosted_opt_in(hardened_settings_text(tmp_path / "pw-home")), lock=LOCK_WITHOUT_THE_HOSTED_EXTRA
    )
    assert result.returncode != 0
    assert "run `uv lock`" in result.stderr and "then ./setup.sh again" in result.stderr
    assert recorded_calls(hardened_sandbox.calls_log, "sudo ") == []
    assert not (tmp_path / "pw-home").exists()
    assert not (hardened_sandbox.repository / "settings" / ".hosted-model-api").exists()


def test_settings_only_refuses_a_changed_hosted_opt_in(hardened_sandbox, tmp_path):
    settings_dir = hardened_sandbox.repository / "settings"
    put_key_in_place(settings_dir)
    (settings_dir / ".extractor-choice").write_text("")
    record_extractor_choice(settings_dir / ".extractor-choice", ExtractorChoice())
    (settings_dir / ".hosted-model-api").write_text("0\n")  # the last full run opened nothing
    result = hardened_sandbox(
        hosted_opt_in(hardened_settings_text(tmp_path / "pw-home")),
        lock=LOCK_WITH_THE_HOSTED_EXTRA,
        arguments=("--settings-only",),
    )
    assert result.returncode == 1
    assert "changed since the last full ./setup.sh" in result.stderr
    assert recorded_calls(hardened_sandbox.calls_log, "sudo ") == []


# --------------------------------------------------------------------------------------------------------------------
# What a first install on a fresh server trips over
# --------------------------------------------------------------------------------------------------------------------


def test_a_second_hardened_run_before_the_next_login_leaves_unchanged_settings_and_the_worker_alone(
    hardened_sandbox, tmp_path
):
    """Without the new group the operator cannot read the home, so the comparison goes through sudo."""
    sudo_stand_in = tmp_path / "stand-ins" / "sudo"
    sudo_stand_in.write_text(sudo_stand_in.read_text().replace("exit 1   # nothing", "exit 0   # nothing"))
    text = replace_in_table(hardened_settings_text(tmp_path / "pw-home"), "setup", "daily_schedule", "true")
    result = hardened_sandbox(text, lock=LOCK_WITHOUT_THE_HOSTED_EXTRA)
    assert result.returncode == 0, result.stdout + result.stderr
    calls = recorded_calls(hardened_sandbox.calls_log, "sudo ")
    assert not [call for call in calls if call.startswith("sudo install ") and call.endswith(".toml")]
    assert "sudo systemctl start paperwatch-worker.service" in calls
    assert "sudo systemctl restart paperwatch-worker.service" not in calls


@pytest.mark.skipif(Path("/usr/sbin/nft").exists(), reason="this machine has nftables installed")
def test_hardened_setup_stops_before_any_change_when_nftables_is_missing(hardened_sandbox, tmp_path):
    (tmp_path / "stand-ins" / "nft").unlink()
    result = hardened_sandbox(hardened_settings_text(tmp_path / "pw-home"), lock=LOCK_WITHOUT_THE_HOSTED_EXTRA)
    assert result.returncode == 1
    assert "needs nft" in result.stderr
    assert recorded_calls(hardened_sandbox.calls_log, "sudo ") == []


def test_the_installed_application_stays_readable_whatever_umask_sudo_inherits():
    """Only a root run on Linux can show the effect (the deployment workflow runs setup under umask 077)."""
    script = (REPOSITORY_DIR / "deploy" / "install_application.sh").read_text(encoding="utf-8")
    assert "\numask 022\n" in script and 'chmod -R a+rX,go-w "$INSTALL_DIR"' in script


def test_an_extractor_image_that_did_not_reach_the_collector_fails_the_build(tmp_path):
    stand_ins = tmp_path / "bin"
    stand_ins.mkdir()
    programs = {
        "podman": f'case "$*" in *inspect*) echo {"a" * 64} ;; save*) : > "$5" ;; esac',
        "sudo": 'case "$*" in *"image exists"*) exit 1 ;; esac',
        "id": "echo 999",
    }
    for name, body in programs.items():
        (stand_ins / name).write_text(f"#!/bin/bash\n{body}\n")
        (stand_ins / name).chmod(0o755)
    result = subprocess.run(
        ["bash", str(REPOSITORY_DIR / "deploy" / "build_extractor_image.sh")],
        env={"PATH": f"{stand_ins}{os.pathsep}{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "not in paperwatch-collector's image store" in result.stderr


def test_the_collectors_podman_never_reads_the_callers_configuration(tmp_path):
    """sudo passes on XDG_CONFIG_HOME from /etc/environment, and the collector cannot read the caller's directory."""
    stand_ins = tmp_path / "bin"
    stand_ins.mkdir()
    programs = {
        "podman": f'case "$*" in *inspect*) echo {"a" * 64} ;; save*) : > "$5" ;; '
        '"load "*|"image exists "*) [[ -z "${XDG_CONFIG_HOME:-}${XDG_DATA_HOME:-}" ]] || exit 125 ;; esac',
        "sudo": 'shift 3; export XDG_CONFIG_HOME=/home/you/.config XDG_DATA_HOME=/home/you/.local/share; exec "$@"',
        "id": "echo 999",
    }
    for name, body in programs.items():
        (stand_ins / name).write_text(f"#!/bin/bash\n{body}\n")
        (stand_ins / name).chmod(0o755)
    result = subprocess.run(
        ["bash", str(REPOSITORY_DIR / "deploy" / "build_extractor_image.sh")],
        env={"PATH": f"{stand_ins}{os.pathsep}{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "loaded into paperwatch-collector's image store" in result.stdout
    for script in ("setup.sh", "deploy/build_extractor_image.sh", "deploy/check_access_as_service_accounts.sh"):
        text = (REPOSITORY_DIR / script).read_text(encoding="utf-8")
        assert text.count('"XDG_RUNTIME_DIR=/run/user/') == text.count("env -u XDG_CONFIG_HOME -u XDG_DATA_HOME ")


def test_access_check_accepts_a_deployment_without_the_pdf_extractor(initialized_home):
    """`[setup] build_extractor_image = false` must not make setup's access check fail."""
    app = AppContext.load(initialized_home.home_dir)
    [result] = access_check_command._check_extractor_sandbox(app)
    assert result.verdict == WARN
    assert "not set" in result.detail
