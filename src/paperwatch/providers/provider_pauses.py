"""Pauses of paper providers and of single provider operations, and how they read to a person.

A pause lives in a `service_state` row (paperwatch.storage.service_health), so every process sees it:

    provider:<provider>              every route of the provider waits (an outage, a refused credential, the day's
                                     allowance spent, or refusals of two different operations)
    provider:<provider>/<operation>  only that operation waits (the provider refused it with HTTP 429 twice in a
                                     row); the provider's other operations go on

The gateway writes these rows; `status`, `doctor`, the daily report and the collect stages read them through the
functions here, so they all describe a pause in the same words.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime

from paperwatch.core.clock import format_utc_timestamp
from paperwatch.core.errors import ProviderUnavailable, SourceRequestBudgetExhausted
from paperwatch.core.plurals import count_noun
from paperwatch.storage.service_health import ServiceHealthState, read_service_health_state
from paperwatch.storage.status_queries import load_service_names_with_prefix

PROVIDER_SERVICE_NAME_PREFIX = "provider:"
OPERATION_SEPARATOR = "/"

PROVIDER_DISPLAY_NAMES = {
    "arxiv": "arXiv",
    "openalex": "OpenAlex",
    "semanticscholar": "Semantic Scholar",
    "zotero": "Zotero",
}
OPERATION_DISPLAY_NAMES = {
    "search": "search",
    "feed": "category feed",
    "get_work": "single-work lookup",
    "get_works": "reference lookup",
    "get_html": "HTML version download",
    "get_text": "full-text download",
    "list_seed_items": "seed collection",
    "citing_works": "citing works",
    "semantic_search": "semantic search",
    "related_works": "related works",
    "recommendations": "recommendations",
    "reference_lists": "reference lists",
}


def provider_service_name(provider_name: str) -> str:
    """The `service_state` name of a whole provider."""
    return f"{PROVIDER_SERVICE_NAME_PREFIX}{provider_name}"


def provider_operation_service_name(provider_name: str, operation: str) -> str:
    """The `service_state` name of one operation of a provider."""
    return f"{PROVIDER_SERVICE_NAME_PREFIX}{provider_name}{OPERATION_SEPARATOR}{operation}"


def parse_provider_service_name(service: str) -> tuple[str, str | None]:
    """(provider, operation) of a provider service name; operation is None for the whole provider."""
    provider_name, _, operation = service.removeprefix(PROVIDER_SERVICE_NAME_PREFIX).partition(OPERATION_SEPARATOR)
    return provider_name, operation or None


def provider_display_name(provider_name: str) -> str:
    return PROVIDER_DISPLAY_NAMES.get(provider_name, provider_name)


def operation_display_name(operation: str) -> str:
    return OPERATION_DISPLAY_NAMES.get(operation, operation.replace("_", " "))


def route_display_name(provider_name: str, operation: str | None) -> str:
    """'OpenAlex semantic search', or 'OpenAlex' for the whole provider."""
    if operation is None:
        return provider_display_name(provider_name)
    return f"{provider_display_name(provider_name)} {operation_display_name(operation)}"


@dataclass(frozen=True)
class ProviderPause:
    """A pause in force: of a whole provider (operation None) or of one of its operations."""

    provider_name: str
    operation: str | None
    paused_until: datetime
    consecutive_failures: int
    last_error: str | None

    @property
    def route_name(self) -> str:
        return route_display_name(self.provider_name, self.operation)

    def describe(self) -> str:
        """One sentence for a person, e.g. 'OpenAlex semantic search is paused until 2026-11-19T02:00:00Z after
        2 refusals (HTTP 429); other OpenAlex requests continue'."""
        until = format_utc_timestamp(self.paused_until)
        if self.operation is not None:
            return (
                f"{self.route_name} is paused until {until} after "
                f"{count_noun(self.consecutive_failures, 'refusal')} (HTTP 429); other "
                f"{provider_display_name(self.provider_name)} requests continue"
            )
        if self.consecutive_failures == 0:  # paused for a reason that is not a failure, e.g. the allowance is spent
            return f"{self.route_name} is paused until {until}: {self.last_error or 'no reason recorded'}"
        return f"{self.route_name} is paused until {until} after {count_noun(self.consecutive_failures, 'failure')}" + (
            f"; last error: {self.last_error}" if self.last_error else ""
        )


def pause_from_health_state(health_state: ServiceHealthState, moment: datetime) -> ProviderPause | None:
    """The pause a provider service row holds at `moment`, if any."""
    paused_until = health_state.pause_end_at(moment)
    if paused_until is None:
        return None
    provider_name, operation = parse_provider_service_name(health_state.service)
    return ProviderPause(
        provider_name, operation, paused_until, health_state.consecutive_failures, health_state.last_error
    )


def load_provider_pauses(connection: sqlite3.Connection, moment: datetime) -> list[ProviderPause]:
    """Every provider and operation pause in force at `moment`, by service name (a provider before its
    operations)."""
    pauses = []
    for service in load_service_names_with_prefix(connection, PROVIDER_SERVICE_NAME_PREFIX):
        pause = pause_from_health_state(read_service_health_state(connection, service), moment)
        if pause is not None:
            pauses.append(pause)
    return pauses


def load_route_pause(
    connection: sqlite3.Connection, provider_name: str, operation: str, moment: datetime
) -> ProviderPause | None:
    """What stops a request of `operation` to `provider_name` at `moment`: the provider's pause, else the
    operation's; None when the route is open. With both in force, the one that ends later."""
    pauses = [
        pause
        for service in (
            provider_service_name(provider_name),
            provider_operation_service_name(provider_name, operation),
        )
        if (pause := pause_from_health_state(read_service_health_state(connection, service), moment)) is not None
    ]
    return max(pauses, key=lambda pause: pause.paused_until, default=None)


def load_paused_operations_of_provider(
    connection: sqlite3.Connection, provider_name: str, moment: datetime
) -> list[ProviderPause]:
    """The operations of one provider that are paused at `moment`."""
    prefix = provider_operation_service_name(provider_name, "")
    return [
        pause
        for service in load_service_names_with_prefix(connection, prefix)
        if (pause := pause_from_health_state(read_service_health_state(connection, service), moment)) is not None
    ]


def nothing_was_sent(problem: ProviderUnavailable | SourceRequestBudgetExhausted) -> bool:
    """True when the gateway refused the request before sending it: a pause of the provider or the operation was in
    force, or the day's request budget or cost allowance was used up. A stage then counts no attempt for the record
    it asked about, which the next run asks for again. False when the request was sent and failed (an error status,
    a refusal the one retry did not cure, a timeout, a connection error): that counts as an attempt, so a record whose
    own request always fails is given up after its attempts instead of stopping the stage on every run.

    A used-up budget is always reported by the reservation of the request that was not sent; when it refuses a retry
    or a redirect hop, the request's first hop was sent, but the next run has a fresh budget, so not counting it can
    hold a record back for at most a day."""
    if isinstance(problem, SourceRequestBudgetExhausted):
        return True
    return problem.refused_locally


def counts_against_the_record(problem: ProviderUnavailable | SourceRequestBudgetExhausted) -> bool:
    """True only when the request was sent and failed and the failure was not a rate limit (HTTP 429). A 5xx, a
    timeout or a refusal other than 429 may be the asked-for record's own fault, so it counts as an attempt or makes
    the record wait; nothing sent, or a 429, says something about the caller and never counts against the record."""
    if nothing_was_sent(problem):
        return False
    return not (isinstance(problem, ProviderUnavailable) and problem.rate_limited)


def describe_stop_by_provider_problem(problem: ProviderUnavailable) -> str:
    """The reason a collect stage gives for stopping at a provider problem: the problem, and, when a pause is in
    force, when the route resumes and that the next run picks up what this run skipped."""
    text = f"[{problem.failed_component}] {problem}"
    if problem.paused_until is not None:
        text += f"; the next run after {format_utc_timestamp(problem.paused_until)} picks up what was skipped"
    return text
