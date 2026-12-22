"""The ONE settings file the operator edits: settings/paperwatch.toml.

It holds three things, in plain TOML:
  [setup]        how and where to install: the home directory, the mode (hardened or local), which optional steps
                 to run, the daily schedule, and the dashboard. Read only by ./setup.sh.
  config tables  every [paths], [model], [roles.*], ... table of config.toml (see the package template).
  [[topics]]     the research topics of topics.toml.
API keys stay in their own private file (settings/collector_credentials.toml, mode 0600), never in this one.

./setup.sh calls `python -m paperwatch.deployment.settings_file stage <settings file> <stage dir>`, which
  1. splits the file by its top-level tables into <stage dir>/config.toml and <stage dir>/topics.toml, keeping every
     comment, and proves the split exact (the two parts parse back to precisely the original tables);
  2. validates the result with the application's own loader (unknown keys, bad values, cross-field rules), checks
     that every CSL JSON seed file exists, and that Zotero topics have a key in the credentials file;
  3. in mode "hardened", refuses every setting the hardened deployment cannot honour (hardened_settings.py);
  4. writes <stage dir>/setup.env: the [setup] values and a few config values as shell-quoted assignments.
Nothing is installed by this module; it only reads the settings and writes into the stage directory.

The PDF extractor: a full ./setup.sh decides which image and container runtime the installed config.toml names (the
image it built or found, the runtime that is installed) and records that choice in settings/.extractor-choice
(`record-extractor-choice`). `./setup.sh --settings-only` stages with `--recorded-extractor-choice`, so it installs
the same choice instead of the settings file's empty image: a settings-only run never changes what a full run decided.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import pwd
import re
import shlex
import stat
import sys
import tomllib
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

from paperwatch.config import CONFIG_FILE_NAME, TOPICS_FILE_NAME, load_app_config
from paperwatch.config.dashboard_defaults import DEFAULT_LISTEN_ADDRESS, DEFAULT_PORT, validate_listen_address
from paperwatch.core.errors import ConfigurationError, PaperwatchError
from paperwatch.core.plurals import choose_by_count, count_noun
from paperwatch.deployment.hardened_settings import (
    HARDENED_MODE_REFUSAL_HINT,
    HOSTED_BACKEND_EXTRA,
    HOSTED_KEY_DIR_NAME,
    describe_hardened_mode_refusal,
    describe_hosted_model_opt_in,
    hardened_mode_problems,
    hosted_key_file_names,
    hosted_model_opt_in,
    worker_model_endpoints,
)
from paperwatch.providers.collector_credentials import load_collector_credentials
from paperwatch.security.log_redaction import describe_failure_for_operator
from paperwatch.topics.topic_file import read_topics_file

SETTINGS_FILE_NAME = "paperwatch.toml"
SETUP_ENV_FILE_NAME = "setup.env"
SEEDS_DIR_NAME = "seeds"  # settings/seeds/<file>.json is installed as <home>/seeds/<file>.json
# Hardened mode with a hosted model: settings/model-credentials/<file> (the operator's, mode 0600) is installed as
# <home>/model-credentials/<file>, owned by the worker account, mode 0600, in a directory only that account can open.
HOSTED_KEY_SOURCE_DIR_NAME = HOSTED_KEY_DIR_NAME
SETUP_SECTION, TOPICS_SECTION = "setup", "topics"
MODES = ("hardened", "local")
CONTAINER_RUNTIMES = ("podman", "docker")  # what setup.sh may write into [extractor] container_runtime
EXTRACTOR_IMAGE_ID_PATTERN = re.compile(r"[0-9a-f]{64}")

# A top-level table header: [name], [name.sub], or [[name]] (an array of tables), optionally with a comment.
TABLE_HEADER_PATTERN = re.compile(r"^\s*(\[\[?)\s*([A-Za-z0-9_\-]+)(?:\.[A-Za-z0-9_.\-]+)?\s*(\]\]?)\s*(#.*)?$")


@dataclass(frozen=True)
class SetupSettings:
    """The [setup] table. Defaults are the documented defaults of the example file."""

    home: str = "~/paperwatch"
    mode: str = "local"
    credentials_file: str = "collector_credentials.toml"
    install_embedding_model: bool = True
    build_extractor_image: bool = True
    daily_schedule: bool = False
    monitor_service: bool = False
    dashboard_port: int = DEFAULT_PORT
    monitor_listen_address: str = DEFAULT_LISTEN_ADDRESS


@dataclass(frozen=True)
class SplitSettings:
    setup: SetupSettings
    config_text: str
    topics_text: str


@dataclass(frozen=True)
class ExtractorChoice:
    """What the last full ./setup.sh wrote into the installed config.toml's [extractor] table. Empty values: it
    changed nothing there. `configured_image` is the settings file's own [extractor] image at that run."""

    configured_image: str = ""
    image: str = ""
    container_runtime: str = ""


# --------------------------------------------------------------------------------------------------------------------
# Splitting
# --------------------------------------------------------------------------------------------------------------------


def split_settings_text(settings_text: str, source_label: str = SETTINGS_FILE_NAME) -> SplitSettings:
    try:
        whole = tomllib.loads(settings_text)
    except tomllib.TOMLDecodeError as decode_error:
        raise ConfigurationError(f"{source_label} is not valid TOML: {decode_error}") from None
    misplaced_keys = [key for key, value in whole.items() if not isinstance(value, (dict, list))]
    if misplaced_keys:
        raise ConfigurationError(
            f"{source_label}: {count_noun(len(misplaced_keys), 'key')} {misplaced_keys} {choose_by_count(len(misplaced_keys), 'is', 'are')} outside any [table]; every setting "
            "belongs to a table such as [setup], [model], or [[topics]]"
        )

    buckets: dict[str, list[str]] = {"preamble": [], SETUP_SECTION: [], "config": [], TOPICS_SECTION: []}
    current_bucket = "preamble"
    for line in settings_text.splitlines():
        header_match = TABLE_HEADER_PATTERN.match(line)
        if header_match and (header_match.group(1) == "[[") == (header_match.group(3) == "]]"):
            table_name = header_match.group(2)
            next_bucket = table_name if table_name in (SETUP_SECTION, TOPICS_SECTION) else "config"
            if next_bucket != current_bucket:
                # Comments (and blank lines) right above a header describe that header: move them along with it.
                trailing_lines = _pop_trailing_comment_block(buckets[current_bucket])
                buckets[next_bucket].extend(trailing_lines)
                current_bucket = next_bucket
        buckets[current_bucket].append(line)

    setup_text = "\n".join(buckets[SETUP_SECTION]) + "\n"
    config_text = "\n".join(_strip_blank_edges(buckets["config"])) + "\n"
    topics_text = "\n".join(_strip_blank_edges(buckets[TOPICS_SECTION])) + "\n"
    expected_config = {key: value for key, value in whole.items() if key not in (SETUP_SECTION, TOPICS_SECTION)}
    expected_topics = {TOPICS_SECTION: whole[TOPICS_SECTION]} if TOPICS_SECTION in whole else {}
    try:
        exact = (
            tomllib.loads(config_text) == expected_config
            and tomllib.loads(topics_text) == expected_topics
            and tomllib.loads(setup_text).get(SETUP_SECTION, {}) == whole.get(SETUP_SECTION, {})
        )
    except tomllib.TOMLDecodeError:
        exact = False
    if not exact:
        raise ConfigurationError(
            f"{source_label} could not be split into config.toml and topics.toml exactly",
            operator_hint="keep each table's keys directly under its [header] (no dotted keys that reach into "
            "another table, no table headers inside multi-line strings)",
        )
    return SplitSettings(
        setup=parse_setup_table(whole.get(SETUP_SECTION, {}), source_label),
        config_text=config_text,
        topics_text=topics_text,
    )


def _pop_trailing_comment_block(lines: list[str]) -> list[str]:
    moved: list[str] = []
    while lines and (not lines[-1].strip() or lines[-1].lstrip().startswith("#")):
        moved.insert(0, lines.pop())
    while moved and not moved[0].strip():  # leave the separating blank line where it was
        lines.append(moved.pop(0))
    return moved


def _strip_blank_edges(lines: list[str]) -> list[str]:
    start, end = 0, len(lines)
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    return lines[start:end]


OLD_PORT_KEY = "monitor_port"  # the dashboard's port was once called after "the monitor"


def _with_old_port_name_renamed(raw_setup: dict[str, Any], source_label: str) -> dict[str, Any]:
    """`[setup] monitor_port` is the old name of `dashboard_port`: still read, with a note naming the new key."""
    if OLD_PORT_KEY not in raw_setup:
        return raw_setup
    if "dashboard_port" in raw_setup:
        raise ConfigurationError(
            f"[setup] in {source_label} sets both {OLD_PORT_KEY} and dashboard_port",
            operator_hint=f"remove {OLD_PORT_KEY}: it is the old name of dashboard_port",
        )
    print(
        f"note: [setup] {OLD_PORT_KEY} in {source_label} is now called dashboard_port; the old name still works",
        file=sys.stderr,
    )
    return {("dashboard_port" if key == OLD_PORT_KEY else key): value for key, value in raw_setup.items()}


def parse_setup_table(raw_setup: Any, source_label: str = SETTINGS_FILE_NAME) -> SetupSettings:
    if not isinstance(raw_setup, dict):
        raise ConfigurationError(f"[setup] in {source_label} must be a table")
    raw_setup = _with_old_port_name_renamed(raw_setup, source_label)
    known_fields = {field.name: field for field in dataclasses.fields(SetupSettings)}
    unknown_keys = sorted(set(raw_setup) - set(known_fields))
    if unknown_keys:
        raise ConfigurationError(
            f"{count_noun(len(unknown_keys), 'unknown key')} {unknown_keys} in [setup] of {source_label}",
            operator_hint=f"known keys: {', '.join(known_fields)}",
        )
    for key, value in raw_setup.items():
        expected_type = {"bool": bool, "int": int, "str": str}[str(known_fields[key].type)]
        if type(value) is not expected_type:
            raise ConfigurationError(
                f"[setup] {key} in {source_label} must be a {expected_type.__name__}, not {value!r}"
            )
    setup = SetupSettings(**raw_setup)
    if setup.mode not in MODES:
        raise ConfigurationError(f"[setup] mode must be one of {list(MODES)}, not '{setup.mode}'")
    if not Path(setup.home).expanduser().is_absolute():
        raise ConfigurationError(f"[setup] home must be an absolute path (or start with ~/), not '{setup.home}'")
    if setup.mode == "hardened" and Path(setup.home).expanduser().resolve().is_relative_to(Path.home().resolve()):
        raise ConfigurationError(
            f"[setup] home {setup.home} is inside your home directory, which the service accounts cannot enter",
            operator_hint='use a path such as /srv/paperwatch, or mode = "local"',
        )
    if not 1 <= setup.dashboard_port <= 65535:
        raise ConfigurationError(f"[setup] dashboard_port must be 1..65535, not {setup.dashboard_port}")
    validate_listen_address(setup.monitor_listen_address)
    return setup


# --------------------------------------------------------------------------------------------------------------------
# Staging (what ./setup.sh calls)
# --------------------------------------------------------------------------------------------------------------------


def stage_settings(
    settings_path: Path,
    stage_dir: Path,
    *,
    extractor_image: str | None = None,
    container_runtime: str | None = None,
    recorded_extractor_choice: Path | None = None,
    lock_file: Path | None = None,
) -> list[str]:
    """Split, set the extractor image and runtime if given, validate, and write config.toml, topics.toml, and
    setup.env into `stage_dir`. `recorded_extractor_choice` (a file `record_extractor_choice` wrote) supplies the image
    and runtime a full run chose, where they are not given explicitly. Returns lines for the operator. Raises
    ConfigurationError on any problem. `lock_file` (the repository's uv.lock): mode "hardened" with a hosted model
    needs it to pin the hosted backend's SDK."""
    settings_dir = settings_path.resolve().parent
    split = split_settings_text(settings_path.read_text(encoding="utf-8"), str(settings_path))
    config_text = split.config_text
    operator_lines: list[str] = []
    if recorded_extractor_choice is not None:
        recorded_image, recorded_runtime, choice_lines = _apply_recorded_extractor_choice(
            config_text, read_extractor_choice(recorded_extractor_choice)
        )
        extractor_image = extractor_image or recorded_image
        container_runtime = container_runtime or recorded_runtime
        operator_lines.extend(choice_lines)
    if extractor_image:
        config_text = set_extractor_image(config_text, extractor_image)
    if container_runtime:
        config_text = set_extractor_container_runtime(config_text, container_runtime)
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / CONFIG_FILE_NAME).write_text(config_text, encoding="utf-8")
    (stage_dir / TOPICS_FILE_NAME).write_text(split.topics_text, encoding="utf-8")

    app_config = load_app_config(stage_dir)  # the application's own validation
    topic_entries = read_topics_file(stage_dir / TOPICS_FILE_NAME)
    credentials_path = _resolve_relative(settings_dir, split.setup.credentials_file)
    credentials = None
    if credentials_path is not None and credentials_path.exists():
        credentials = load_collector_credentials(credentials_path)
    problems = []
    for topic in topic_entries:
        for seed_file in topic.csl_json_files:
            seed_path = Path(seed_file)
            if not seed_path.is_absolute() and not (settings_dir / seed_path).is_file():
                problems.append(
                    f"topic '{topic.topic_key}': CSL JSON file {seed_file} is not in "
                    f"{settings_dir} (expected {settings_dir / seed_path})"
                )
    if any(topic.zotero_collections for topic in topic_entries):
        if credentials is None:
            problems.append(
                f"topics use zotero_collections, but there is no credentials file "
                f"({credentials_path or 'credentials_file is empty'})"
            )
        elif not (credentials.has("zotero", "api_key") and credentials.has("zotero", "library_id")):
            problems.append(
                f"topics use zotero_collections, but {credentials_path} lacks [zotero] api_key or library_id"
            )
    if problems:
        raise ConfigurationError("; ".join(problems))
    installs_embedding_model = split.setup.install_embedding_model and app_config.screening.embedding_backend == "onnx"
    hardened = split.setup.mode == "hardened"
    if hardened:
        hardened_problems = hardened_mode_problems(
            app_config, installs_embedding_model=installs_embedding_model, lock_file=lock_file
        )
        if hardened_problems:
            raise ConfigurationError(
                describe_hardened_mode_refusal(hardened_problems), operator_hint=HARDENED_MODE_REFUSAL_HINT
            )

    seeds_dir = settings_dir / SEEDS_DIR_NAME
    home_dir = Path(split.setup.home).expanduser().resolve()  # absolute, symlinks resolved
    installed_config = dataclasses.replace(app_config, home_dir=home_dir)  # paths as they are in the real home
    hosted_api = hardened and hosted_model_opt_in(app_config)  # only the hardened mode has a firewall to open
    key_source_dir = settings_dir / HOSTED_KEY_SOURCE_DIR_NAME
    key_file_names = hosted_key_file_names(app_config) if hosted_api else ()
    if hosted_api:
        key_problems = hosted_key_source_problems(
            key_source_dir,
            key_file_names,
            installed_key_dir=home_dir / HOSTED_KEY_DIR_NAME,
            worker_account=app_config.access.worker_account,
        )
        if key_problems:
            raise ConfigurationError("; ".join(key_problems))
        operator_lines.append(describe_hosted_model_opt_in(app_config))
    shell_values = {
        "PAPERWATCH_HOME": str(home_dir),
        "SETUP_MODE": split.setup.mode,
        "CREDENTIALS_FILE": str(credentials_path) if credentials is not None else "",
        "SEEDS_DIR": str(seeds_dir) if seeds_dir.is_dir() and any(seeds_dir.iterdir()) else "",
        "INSTALL_EMBEDDING_MODEL": _flag(installs_embedding_model),
        "EMBEDDING_MODEL_NAME": app_config.screening.embedding_model,
        "BUILD_EXTRACTOR_IMAGE": _flag(split.setup.build_extractor_image),
        "CONFIGURED_EXTRACTOR_IMAGE": app_config.extractor.image,
        "CONFIGURED_CONTAINER_RUNTIME": app_config.extractor.container_runtime,
        "DAILY_SCHEDULE": _flag(split.setup.daily_schedule),
        "MONITOR_SERVICE": _flag(split.setup.monitor_service),
        "MONITOR_PORT": str(split.setup.dashboard_port),
        "MONITOR_LISTEN_ADDRESS": split.setup.monitor_listen_address,
        # The loopback addresses and ports of the local models: the hardened worker may connect to these only.
        "WORKER_MODEL_ENDPOINTS": " ".join(endpoint.as_argument for endpoint in worker_model_endpoints(app_config)),
        # The hosted model opt-in (hardened mode only): open the hosted API to the worker, install its SDK and keys.
        "HOSTED_MODEL_API": _flag(hosted_api),
        "HOSTED_KEY_SOURCE_DIR": str(key_source_dir) if hosted_api else "",
        "HOSTED_KEY_DIR": str(home_dir / HOSTED_KEY_DIR_NAME) if hosted_api else "",
        "HOSTED_KEY_FILES": " ".join(key_file_names),
        "INSTALL_EXTRAS": HOSTED_BACKEND_EXTRA if hosted_api else "",  # deploy/install_application.sh
        "COLLECTOR_ACCOUNT": app_config.access.collector_account,
        "WORKER_ACCOUNT": app_config.access.worker_account,
        "SHARED_GROUP": app_config.access.shared_state_group,
        "MODEL_SERVER_ACCOUNT": app_config.access.model_server_account,
        # Private places of the home (local mode keeps them owner-only) and where the collector's keys go.
        "STATE_DIR": str(installed_config.state_dir),
        "SOURCE_CACHE_DIR": str(installed_config.source_cache_dir),
        "LOCAL_SOURCES_DIR": str(installed_config.local_sources_dir),
        "DATABASE_PATH": str(installed_config.database_path),
        "CREDENTIALS_DESTINATION": str(installed_config.collector_credentials_path),
        "DAILY_REPORTS_DIR": str(installed_config.daily_reports_dir),
        "TOPIC_IDS": " ".join(topic.topic_key for topic in topic_entries),
    }
    (stage_dir / SETUP_ENV_FILE_NAME).write_text(
        "".join(f"{name}={shlex.quote(value)}\n" for name, value in shell_values.items()), encoding="utf-8"
    )
    return [
        (
            f"settings valid: {count_noun(len(topic_entries), 'topic')} ({shell_values['TOPIC_IDS'] or 'none'}), mode "
            f"{split.setup.mode}, home {split.setup.home}"
        ),
        *operator_lines,
    ]


def hosted_key_source_problems(
    key_source_dir: Path, key_file_names: tuple[str, ...], *, installed_key_dir: Path, worker_account: str
) -> list[str]:
    """One sentence per API key file the operator has not put in place for ./setup.sh: each must be a regular file in
    `key_source_dir`, owned by the account running setup, with no access for other accounts. Setup installs it from
    there (never from the settings file) into `installed_key_dir`, for `worker_account` alone."""
    operator_account = pwd.getpwuid(os.geteuid()).pw_name
    problems: list[str] = []
    for file_name in key_file_names:
        source_path = key_source_dir / file_name
        where = (
            f"the hosted model's API key must be in {source_path}, alone on one line, owned by {operator_account} "
            f"with mode 0600 (./setup.sh installs it as {installed_key_dir / file_name}, owned by {worker_account} "
            "with mode 0600)"
        )
        try:
            file_status = source_path.lstat()
        except FileNotFoundError:
            problems.append(f"{where}; it is missing")
            continue
        except OSError as stat_error:
            problems.append(f"{where}; it cannot be checked: {stat_error.strerror}")
            continue
        if not stat.S_ISREG(file_status.st_mode):
            problems.append(f"{where}; it is not a regular file")
        elif file_status.st_uid != os.geteuid():
            problems.append(f"{where}; it belongs to another account (uid {file_status.st_uid})")
        elif file_status.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
            problems.append(
                f"{where}; other accounts can access it (mode {stat.S_IMODE(file_status.st_mode):04o}): run chmod "
                f"600 {source_path}"
            )
        elif file_status.st_size == 0:
            problems.append(f"{where}; it is empty")
    return problems


def record_extractor_choice(choice_path: Path, choice: ExtractorChoice) -> None:
    """Write what a full ./setup.sh put into the installed [extractor] table (validated, one `key=value` per line)."""
    _validate_extractor_choice(choice, str(choice_path))
    choice_path.write_text(
        "# What the last full ./setup.sh wrote into the installed config.toml's [extractor] table; read by\n"
        "# ./setup.sh --settings-only. Empty values: nothing changed there.\n"
        + "".join(f"{field.name}={getattr(choice, field.name)}\n" for field in dataclasses.fields(ExtractorChoice)),
        encoding="utf-8",
    )


def read_extractor_choice(choice_path: Path) -> ExtractorChoice:
    """The recorded choice; an empty choice when no full run recorded one yet (a home set up by an older version)."""
    if not choice_path.is_file():
        return ExtractorChoice()
    known_fields = {field.name for field in dataclasses.fields(ExtractorChoice)}
    values: dict[str, str] = {}
    for line in choice_path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, separator, value = line.partition("=")
        if not separator or key.strip() not in known_fields:
            raise ConfigurationError(
                f"{choice_path}: unexpected line {line[:80]!r}",
                operator_hint="delete the file and run ./setup.sh (without --settings-only) to record it again",
            )
        values[key.strip()] = value.strip()
    choice = ExtractorChoice(**values)
    _validate_extractor_choice(choice, str(choice_path))
    return choice


def _validate_extractor_choice(choice: ExtractorChoice, source_label: str) -> None:
    for image_value in (choice.configured_image, choice.image):
        if image_value and not EXTRACTOR_IMAGE_ID_PATTERN.fullmatch(image_value):
            raise ConfigurationError(f"{source_label}: an extractor image id is 64 hex characters, not '{image_value}'")
    if choice.container_runtime and choice.container_runtime not in CONTAINER_RUNTIMES:
        raise ConfigurationError(
            f"{source_label}: container runtime must be one of {list(CONTAINER_RUNTIMES)}, "
            f"not '{choice.container_runtime}'"
        )


def _apply_recorded_extractor_choice(config_text: str, choice: ExtractorChoice) -> tuple[str, str, list[str]]:
    """(image, runtime, operator lines) to stage from a recorded choice. The recorded image applies while the
    settings file's own [extractor] image is what it was at that full run; an image pinned since then wins, because
    the operator chose it after the run (the next full run checks that it exists)."""
    extractor_table = tomllib.loads(config_text).get("extractor", {})
    configured_image = str(extractor_table.get("image", "")) if isinstance(extractor_table, dict) else ""
    if not choice.image or configured_image == choice.image:
        return "", choice.container_runtime, []
    if configured_image != choice.configured_image:
        changed_line = (
            f"[extractor] image changed since the last full ./setup.sh: installing "
            f"{configured_image[:12] or 'none'}; run ./setup.sh to check that the image exists"
        )
        return "", choice.container_runtime, [changed_line]
    return choice.image, choice.container_runtime, []


def set_extractor_image(config_text: str, image_id: str) -> str:
    """Put `image = "<id>"` into [extractor] (replacing an existing value, or adding the key or the table)."""
    if not EXTRACTOR_IMAGE_ID_PATTERN.fullmatch(image_id):
        raise ConfigurationError(f"extractor image id must be 64 hex characters, not '{image_id}'")
    return _set_extractor_value(config_text, "image", image_id)


def set_extractor_container_runtime(config_text: str, container_runtime: str) -> str:
    """Put `container_runtime = "podman"` or `"docker"` into [extractor] (the one setup.sh found)."""
    if container_runtime not in CONTAINER_RUNTIMES:
        raise ConfigurationError(
            f"container runtime must be one of {list(CONTAINER_RUNTIMES)}, not '{container_runtime}'"
        )
    return _set_extractor_value(config_text, "container_runtime", container_runtime)


def _set_extractor_value(config_text: str, key: str, value: str) -> str:
    """Set one plain-string key of [extractor] (replacing an existing value, or adding the key or the table)."""
    lines = config_text.splitlines()
    in_extractor = False
    for index, line in enumerate(lines):
        header_match = TABLE_HEADER_PATTERN.match(line)
        if header_match:
            if in_extractor:  # [extractor] had no such key: add it at the end of the table
                lines.insert(index, f'{key} = "{value}"')
                return "\n".join(lines) + "\n"
            in_extractor = line.strip().split("#")[0].strip() == "[extractor]"
            continue
        if in_extractor and re.match(rf"^\s*{key}\s*=", line):
            comment = line[line.index("#") :] if "#" in line.split("=", 1)[1] else ""
            lines[index] = f'{key} = "{value}"' + (f"   {comment}" if comment else "")
            return "\n".join(lines) + "\n"
    if in_extractor:
        return "\n".join(lines + [f'{key} = "{value}"']) + "\n"
    return "\n".join(lines + ["", "[extractor]", f'{key} = "{value}"']) + "\n"


def _resolve_relative(base_dir: Path, configured_path: str) -> Path | None:
    if not configured_path:
        return None
    path = Path(configured_path).expanduser()
    return path if path.is_absolute() else base_dir / path


def _flag(value: bool) -> str:
    return "1" if value else "0"


# --------------------------------------------------------------------------------------------------------------------
# The example file, and migrating the former split settings
# --------------------------------------------------------------------------------------------------------------------

SETTINGS_FILE_HEADER = """\
# paperwatch settings: the ONE file you edit. Installation ([setup]), configuration (every other table), and research
# topics ([[topics]]) live here. Apply it with:   ./setup.sh
# (re-run after every change; it is safe to repeat). ./setup.sh --check validates without changing anything.
#
# This file holds your private research questions, so settings/paperwatch.toml is gitignored. API keys do NOT go here:
# they stay in settings/collector_credentials.toml (mode 0600), installed where only the collector can read them,
# and, for a hosted model in mode "hardened", in settings/model-credentials/<file> (see [models.<name>] below).
"""

SETUP_TABLE_TEXT = """\
[setup]
home = "~/paperwatch"             # the paperwatch home: database (state/), notes and reports (output/), models/
mode = "local"                    # "local": everything runs as you from this repository, no sudo (Linux on x86-64
                                  #   or arm64 with glibc 2.28+, or macOS 14+ on Apple silicon);
                                  # "hardened" (Linux only, optional hardening): app installed read-only in
                                  #   /opt/paperwatch, separate collector and worker accounts, firewall rules,
                                  #   sandboxed systemd services (asks for sudo; home outside yours, e.g.
                                  #   "/srv/paperwatch")
                                  #   The worker reaches this machine only, unless a role runs on a hosted
                                  #   model with [privacy] allow_hosted_models = true: then it may also reach
                                  #   the hosted API's published addresses over HTTPS (see [models.<name>])
credentials_file = "collector_credentials.toml"   # relative to this file; "" = no API keys (seeds from CSL JSON only)
install_embedding_model = true    # download the pinned screening model (about 436 MB, hash-checked) if missing
build_extractor_image = true      # build the sandboxed PDF extractor with Podman (or Docker in mode "local") if
                                  #   [extractor] image is empty or missing; its id is filled in automatically.
                                  #   Without it, no PDF or XML file is read: arXiv papers that have an HTML version
                                  #   still get their full text, the others are read from their abstracts.
daily_schedule = false            # true (Linux): systemd timers run collect at [schedule] collect_times, keep the
                                  #   worker running, and publish the report at [report] publish_time, every day.
                                  #   false: setup schedules nothing (it removes the timers if they exist); in
                                  #   mode "local" keep `paperwatch run` running instead, which follows the same
                                  #   schedule; in mode "hardened" nothing runs on its own.
monitor_service = false           # true: keep `paperwatch dashboard` running as your user service (starts at boot)
dashboard_port = 8765             # the dashboard: http://127.0.0.1:8765
monitor_listen_address = "127.0.0.1"  # the dashboard's listen address: loopback (from another machine use an SSH
                                  #   tunnel, ssh -L 8765:127.0.0.1:8765 <host>) or this machine's Tailscale address
                                  # mode "hardened": a firewall rule lets only your account and root (for
                                  #   `tailscale serve`) connect to dashboard_port on this machine
"""

TOPICS_HEADER_COMMENT = """\
# ===================================================================================================================
# Research topics. Add one [[topics]] block per research interest. ./setup.sh applies them to the database, which
# holds the topics in use: new ids are added and changed topics get a new revision; a topic removed here is kept
# until you archive it (`paperwatch topic archive ID`, or `paperwatch topic apply FILE --prune`). Pause, resume,
# replace, prioritize, and approve phrases with `paperwatch topic ...`.
# A topic can be defined by keywords, by seed papers, or by both:
#   id                 a short name (letters, digits, - and _)
#   question           PRIVATE. A full sentence the models read; never sent to any paper provider, and sent to a hosted
#                      model only if a role is routed to one.
#                      Optional for a seeds-only topic.
#   public_queries     PUBLIC search phrases: the collector sends them to arXiv and OpenAlex
#   arxiv_categories   public subject categories to watch
#   zotero_collections Zotero collection keys (8 characters, from zotero.org/<user>/collections/<KEY>); needs the
#                      [zotero] key in the credentials file
#   csl_json_files     CSL JSON exports (Zotero: Export Collection... -> CSL JSON) put in settings/seeds/ and listed
#                      as "seeds/<file>.json"
#   example_papers     optional, PRIVATE: papers that show what the topic is about, as "arxiv:<id>" or "doi:<doi>".
#                      Each is a seed of the topic once the catalog knows its text; it is looked up by its
#                      identifier only with allow_lookup_by_seed_identifier = true, else when a public search finds it
#   priority           optional relative share of reading slots and search budget (default 1)
#   expires_on         optional "YYYY-MM-DD": the topic pauses itself after this date
# ===================================================================================================================
"""

EXAMPLE_TOPICS_TEXT = """\
[[topics]]
id = "team-safety"
question = "Can a runtime monitor reject a joint robot plan before it blocks a human exit?"
public_queries = ["multi-robot runtime assurance", "multi-agent plan monitoring",
                  "runtime verification mobile robots"]
arxiv_categories = ["cs.RO", "cs.MA", "cs.LO"]
zotero_collections = []          # e.g. ["ABCD2345"]
csl_json_files = []              # e.g. ["seeds/team-safety.json"]

# Seeds only: no question; the topic is defined by the papers in its collection.
# [[topics]]
# id = "library-verification"
# arxiv_categories = ["cs.LO", "cs.PL"]
# zotero_collections = ["EFGH6789"]
"""

CONFIG_DIVIDER = """\
# ===================================================================================================================
# Configuration (installed as <home>/config.toml). Every value is the built-in default; delete a line to keep it.
# ===================================================================================================================
"""


def _template_config_body() -> str:
    """The package's config template without its two-line file preamble."""
    template_text = resources.files("paperwatch.config.templates").joinpath(CONFIG_FILE_NAME).read_text("utf-8")
    first_table = template_text.index("\n[") + 1
    return template_text[first_table:]


def build_example_settings_text() -> str:
    return "\n".join(
        [
            SETTINGS_FILE_HEADER,
            SETUP_TABLE_TEXT,
            CONFIG_DIVIDER + _template_config_body().rstrip(),
            "",
            TOPICS_HEADER_COMMENT + EXAMPLE_TOPICS_TEXT,
        ]
    )


def build_migrated_settings_text(config_text: str, topics_text: str, *, home: str, mode: str) -> str:
    """One settings file from a former settings/config.toml + settings/topics.toml pair (contents unchanged)."""
    setup_text = SETUP_TABLE_TEXT.replace('home = "~/paperwatch"', f'home = "{home}"', 1)
    setup_text = setup_text.replace('mode = "local"', f'mode = "{mode}"', 1)
    config_body = config_text[config_text.index("\n[") + 1 :] if not config_text.startswith("[") else config_text
    topic_lines = [line for line in topics_text.splitlines()]
    first_topic = next(
        (index for index, line in enumerate(topic_lines) if line.strip().startswith("[[topics]]")), len(topic_lines)
    )
    return "\n".join(
        [
            SETTINGS_FILE_HEADER,
            setup_text,
            CONFIG_DIVIDER + config_body.rstrip(),
            "",
            TOPICS_HEADER_COMMENT + "\n".join(topic_lines[first_topic:]).rstrip() + "\n",
        ]
    )


# --------------------------------------------------------------------------------------------------------------------
# Command line (used by ./setup.sh)
# --------------------------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Split and validate settings/paperwatch.toml for ./setup.sh.")
    commands = parser.add_subparsers(dest="command", required=True)
    stage_parser = commands.add_parser("stage", help="split + validate into a stage directory, write setup.env")
    stage_parser.add_argument("settings_path", type=Path)
    stage_parser.add_argument("stage_dir", type=Path)
    stage_parser.add_argument("--extractor-image", default=None, help="64-hex image id to put in [extractor] image")
    stage_parser.add_argument(
        "--container-runtime", default=None, choices=CONTAINER_RUNTIMES, help="put into [extractor] container_runtime"
    )
    stage_parser.add_argument(
        "--recorded-extractor-choice",
        type=Path,
        default=None,
        help="the extractor choice a full ./setup.sh recorded (used where --extractor-image/--container-runtime "
        "are not given)",
    )
    stage_parser.add_argument(
        "--lock-file", type=Path, default=None, help="the repository's uv.lock (checked for the hosted backend's SDK)"
    )
    record_parser = commands.add_parser(
        "record-extractor-choice", help="record what a full ./setup.sh wrote into the installed [extractor] table"
    )
    record_parser.add_argument("choice_path", type=Path)
    record_parser.add_argument("--configured-image", default="")
    record_parser.add_argument("--image", default="")
    record_parser.add_argument("--container-runtime", default="")
    example_parser = commands.add_parser("write-example", help="write the example settings file")
    example_parser.add_argument("output_path", type=Path)
    migrate_parser = commands.add_parser("migrate", help="combine a former config.toml + topics.toml into one file")
    migrate_parser.add_argument("config_path", type=Path)
    migrate_parser.add_argument("topics_path", type=Path)
    migrate_parser.add_argument("output_path", type=Path)
    migrate_parser.add_argument("--home", default="/srv/paperwatch")
    migrate_parser.add_argument("--mode", default="hardened", choices=MODES)
    arguments = parser.parse_args(argv)
    try:
        if arguments.command == "stage":
            for line in stage_settings(
                arguments.settings_path,
                arguments.stage_dir,
                extractor_image=arguments.extractor_image,
                container_runtime=arguments.container_runtime,
                recorded_extractor_choice=arguments.recorded_extractor_choice,
                lock_file=arguments.lock_file,
            ):
                print(line)
        elif arguments.command == "record-extractor-choice":
            record_extractor_choice(
                arguments.choice_path,
                ExtractorChoice(
                    configured_image=arguments.configured_image,
                    image=arguments.image,
                    container_runtime=arguments.container_runtime,
                ),
            )
        elif arguments.command == "write-example":
            arguments.output_path.write_text(build_example_settings_text(), encoding="utf-8")
        else:
            if arguments.output_path.exists():
                raise ConfigurationError(f"{arguments.output_path} already exists; not overwritten")
            migrated_text = build_migrated_settings_text(
                arguments.config_path.read_text(encoding="utf-8"),
                arguments.topics_path.read_text(encoding="utf-8"),
                home=arguments.home,
                mode=arguments.mode,
            )
            split_settings_text(migrated_text, str(arguments.output_path))  # prove it splits back exactly
            arguments.output_path.touch(mode=0o600)
            arguments.output_path.write_text(migrated_text, encoding="utf-8")
            print(f"wrote {arguments.output_path} (from {arguments.config_path} and {arguments.topics_path})")
    except PaperwatchError as failure:
        print(describe_failure_for_operator(failure), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
