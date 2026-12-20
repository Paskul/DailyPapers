"""Provider and provider-operation pauses as `status` and `doctor` show them (one shared wording, from
paperwatch.providers.provider_pauses)."""

from __future__ import annotations

import sqlite3

from paperwatch.core.clock import utc_now
from paperwatch.interfaces.cli.commands.check_results import PASS, WARN, CheckResult
from paperwatch.providers.provider_pauses import load_provider_pauses


def describe_provider_pauses(connection: sqlite3.Connection) -> list[str]:
    """One sentence per provider or operation paused now, e.g. 'OpenAlex semantic search is paused until ... after 2
    refusals (HTTP 429); other OpenAlex requests continue'."""
    return [pause.describe() for pause in load_provider_pauses(connection, utc_now())]


def print_provider_pauses(connection: sqlite3.Connection) -> None:
    """For `status providers` and `status collection`: each pause in force, with what still runs."""
    for description in describe_provider_pauses(connection):
        print(f"PAUSED: {description}")


def check_provider_pauses(connection: sqlite3.Connection) -> list[CheckResult]:
    """For `doctor`: a warning per pause in force (the collector waits it out by itself), else one pass."""
    pauses = load_provider_pauses(connection, utc_now())
    if not pauses:
        return [CheckResult("providers", "pauses", PASS, "no paper provider or provider operation is paused")]
    return [
        CheckResult(
            "providers",
            f"{pause.route_name} pause",
            WARN,
            pause.describe(),
            hint="nothing to do: collection resumes by itself when the pause ends; the next collect run picks up "
            "what was skipped",
        )
        for pause in pauses
    ]
