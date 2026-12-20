"""Collecting every problem of a settings file, so one run of the loader names all of them.

A settings file with three typos should not need three rounds of "fix, run, read the next message". Loading steps
that can fail run through `SettingsProblems.attempt`; the loader raises once at the end with everything it found.
"""

from __future__ import annotations

import difflib
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from paperwatch.core.errors import ConfigurationError


@dataclass(frozen=True)
class SettingsProblem:
    message: str
    operator_hint: str | None = None


class InvalidSettings(ConfigurationError):
    """One or more problems of a settings file. With one problem the message is that problem's own; with several it
    lists them, one per line."""

    def __init__(self, problems: Sequence[SettingsProblem]) -> None:
        if not problems:
            raise ValueError("InvalidSettings needs at least one problem")
        self.problems = tuple(problems)
        if len(self.problems) == 1:
            super().__init__(self.problems[0].message, operator_hint=self.problems[0].operator_hint)
            return
        self.detail_lines = tuple(
            f"{problem.message} ({problem.operator_hint})" if problem.operator_hint else problem.message
            for problem in self.problems
        )
        lines = [f"{len(self.problems)} problems in the settings:", *(f"  - {line}" for line in self.detail_lines)]
        super().__init__("\n".join(lines), operator_hint="fix every line above, then run the command again")


class SettingsProblems:
    """An accumulator: `attempt` runs a loading step and records its failure instead of letting it escape."""

    def __init__(self) -> None:
        self._problems: list[SettingsProblem] = []

    def __bool__(self) -> bool:
        return bool(self._problems)

    def add(self, message: str, operator_hint: str | None = None) -> None:
        self._problems.append(SettingsProblem(message, operator_hint))

    def attempt[ResultT](self, step: Callable[[], ResultT], *, on_failure: ResultT) -> ResultT:
        """The step's result, or `on_failure` after recording what went wrong."""
        try:
            return step()
        except InvalidSettings as invalid_settings:
            self._problems.extend(invalid_settings.problems)
        except ConfigurationError as configuration_error:
            self._problems.append(SettingsProblem(str(configuration_error), configuration_error.operator_hint))
        return on_failure

    def check(self, step: Callable[[], None]) -> bool:
        """Run a validation step; True when it found nothing."""
        before = len(self._problems)
        self.attempt(step, on_failure=None)
        return len(self._problems) == before

    def raise_if_any(self) -> None:
        if self._problems:
            raise InvalidSettings(self._problems)


def closest_names(name: str, valid_names: Iterable[str]) -> list[str]:
    """The valid names that look like `name` (a typo), best first; empty when none does."""
    return difflib.get_close_matches(name, list(valid_names), n=2, cutoff=0.6)


def suggestion_text(name: str, valid_names: Iterable[str]) -> str:
    matches = closest_names(name, valid_names)
    return f"; did you mean {' or '.join(f'`{match}`' for match in matches)}?" if matches else ""


@dataclass(frozen=True)
class AllowedRange:
    """The numbers a setting may hold. `minimum` and `maximum` are inclusive unless `exclusive_minimum` is set."""

    minimum: float | None = None
    maximum: float | None = None
    exclusive_minimum: bool = False

    def allows(self, value: float) -> bool:
        if not math.isfinite(value):
            return False
        if self.minimum is not None and (value <= self.minimum if self.exclusive_minimum else value < self.minimum):
            return False
        return self.maximum is None or value <= self.maximum

    def describe(self) -> str:
        if self.minimum is not None and self.maximum is not None:
            return f"between {self.minimum:g} and {self.maximum:g}"
        if self.minimum is not None:
            return f"above {self.minimum:g}" if self.exclusive_minimum else f"{self.minimum:g} or above"
        return f"at most {self.maximum:g}"


POSITIVE = AllowedRange(minimum=0, exclusive_minimum=True)
NOT_NEGATIVE = AllowedRange(minimum=0)
FRACTION = AllowedRange(minimum=0, maximum=1)


def describe_out_of_range(setting_label: str, value: float, allowed: AllowedRange) -> str:
    return f"{setting_label} = {value:g} is not allowed: it must be {allowed.describe()} (and a finite number)"


def reject_out_of_range_settings(
    section_label: str, settings: object, allowed_ranges: Mapping[str, AllowedRange]
) -> None:
    """Raise one error naming every setting of `settings` that is outside its allowed range."""
    problems = SettingsProblems()
    for setting_name, allowed in allowed_ranges.items():
        value: Any = getattr(settings, setting_name)
        if not allowed.allows(value):
            problems.add(describe_out_of_range(f"{section_label}.{setting_name}", value, allowed))
    problems.raise_if_any()


def reject_non_finite_numbers(section_label: str, settings: object) -> None:
    """NaN and infinity make comparisons meaningless (`nan >= limit` is false, so a limit of nan never stops
    anything): they are refused in every number of every section."""
    problems = SettingsProblems()
    for setting_name, value in vars(settings).items():
        if isinstance(value, float) and not math.isfinite(value):
            problems.add(f"{section_label}.{setting_name} = {value} is not allowed: every number must be finite")
    problems.raise_if_any()
