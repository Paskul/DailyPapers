"""Reading TOML files and turning a TOML table into a frozen settings dataclass.

Unknown keys and values of the wrong type are rejected, so a typo cannot silently fall back to a default.
"""

from __future__ import annotations

import dataclasses
import math
import re
import tomllib
import typing
from pathlib import Path
from typing import TYPE_CHECKING, Any

from paperwatch.config.problems import SettingsProblems, suggestion_text
from paperwatch.config.removed_settings import REMOVED_SETTINGS, RETIRED_SETTINGS, refusal_of_retired_setting
from paperwatch.core.errors import ConfigurationError

if TYPE_CHECKING:
    from _typeshed import DataclassInstance


CLOCK_TIME_PATTERN = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


def read_toml_file(file_path: Path, *, missing_file_hint: str | None = None) -> dict[str, Any]:
    """Parse a TOML file. `missing_file_hint` replaces the default advice (to run `init` for the file's directory)
    when the file does not exist: right for a settings file, wrong for any other file."""
    try:
        with file_path.open("rb") as toml_file:
            return tomllib.load(toml_file)
    except PermissionError:
        # Under the service-account layout only members of the shared state group may read the home.
        raise ConfigurationError(
            f"{file_path} is not readable by this account",
            operator_hint="run as a paperwatch service account, or as a member of the shared "
            "state group (after adding yourself, log out and in, or use "
            "`sg paperwatch-state -c '...'`)",
        ) from None
    except FileNotFoundError:
        raise ConfigurationError(
            f"{file_path} does not exist",
            operator_hint=missing_file_hint or f"run `paperwatch --home {file_path.parent} init` first",
        ) from None
    except IsADirectoryError:
        raise ConfigurationError(f"{file_path} is a directory, not a TOML file") from None
    except tomllib.TOMLDecodeError as decode_error:
        raise ConfigurationError(f"{file_path} is not valid TOML: {decode_error}") from decode_error


def build_settings_section[SettingsT: DataclassInstance](
    settings_class: type[SettingsT], raw_section: Any, section_label: str
) -> SettingsT:
    """Build a frozen settings dataclass from a TOML table, rejecting unknown keys and wrong value types. A retired key
    (removed_settings.py) is passed over.

    Every unknown key and every wrong value of the table is reported at once, not only the first."""
    if not isinstance(raw_section, dict):
        raise ConfigurationError(f"[{section_label}] must be a table")
    field_type_hints = typing.get_type_hints(settings_class)
    known_field_names = [settings_field.name for settings_field in dataclasses.fields(settings_class)]
    problems = SettingsProblems()
    coerced_values: dict[str, Any] = {}
    for key, value in raw_section.items():
        if f"{section_label}.{key}" in RETIRED_SETTINGS:
            refusal = refusal_of_retired_setting(f"{section_label}.{key}", value)
            if refusal is not None:
                problems.add(refusal)
            continue
        if key not in known_field_names:
            problems.add(describe_unknown_key(section_label, key, known_field_names))
            continue
        try:
            coerced_values[key] = coerce_toml_value(value, field_type_hints[key], f"{section_label}.{key}")
        except ConfigurationError as wrong_value:
            problems.add(str(wrong_value))
    problems.raise_if_any()
    try:
        return settings_class(**coerced_values)
    except TypeError as construction_error:
        raise ConfigurationError(f"[{section_label}] is missing a required key: {construction_error}") from None


def describe_unknown_key(section_label: str, key: str, known_field_names: list[str]) -> str:
    """Why `key` is refused in a table: a key this version no longer has says what replaced it, a typo says what it
    probably meant, and every message lists what the table allows."""
    removed_setting = REMOVED_SETTINGS.get(f"{section_label}.{key}")
    if removed_setting is not None:
        return f"`{section_label}.{key}` is no longer a setting: {removed_setting}"
    return (
        f"unknown key `{key}` in [{section_label}]{suggestion_text(key, known_field_names)}; "
        f"allowed keys: {', '.join(sorted(known_field_names))}"
    )


def coerce_toml_value(raw_value: Any, expected_type: Any, key_label: str) -> Any:
    if expected_type is bool:
        if isinstance(raw_value, bool):
            return raw_value
    elif expected_type is int:
        if isinstance(raw_value, int) and not isinstance(raw_value, bool):
            return raw_value
    elif expected_type is float:
        if isinstance(raw_value, (int, float)) and not isinstance(raw_value, bool):
            if isinstance(raw_value, float) and not math.isfinite(raw_value):
                raise ConfigurationError(f"`{key_label}` = {raw_value} is not allowed: every number must be finite")
            return float(raw_value)
    elif expected_type is str:
        if isinstance(raw_value, str):
            return raw_value
    elif typing.get_origin(expected_type) is tuple:  # only tuple[str, ...] is used
        if isinstance(raw_value, list) and all(isinstance(item, str) for item in raw_value):
            return tuple(raw_value)
    else:
        raise AssertionError(f"unsupported settings type {expected_type} for {key_label}")
    readable_type = "list of strings" if typing.get_origin(expected_type) is tuple else expected_type.__name__
    raise ConfigurationError(f"`{key_label}` must be a {readable_type}, got {raw_value!r}")


def require_clock_time(clock_time: str) -> None:
    if not CLOCK_TIME_PATTERN.match(clock_time):
        raise ConfigurationError(f"time '{clock_time}' must be in 24-hour HH:MM form")


def reject_negative_integers(section_name: str, settings: DataclassInstance) -> None:
    """Every integer setting of a section counts something, so none may be negative."""
    for setting_name, setting_value in dataclasses.asdict(settings).items():
        if isinstance(setting_value, int) and not isinstance(setting_value, bool) and setting_value < 0:
            raise ConfigurationError(f"{section_name}.{setting_name} must not be negative")
