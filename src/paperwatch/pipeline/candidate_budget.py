"""The candidate safety limit of one collect run (collection.candidate_safety_limit_per_run).

A candidate is a paper the catalog did not know before, found by a provider route: a current release (arXiv feeds,
missed-release recovery, recent OpenAlex windows), the historical search, or an expansion route (citing works,
semantic search, related works, recommendations). Every record a provider returns becomes a candidate: relevance is
decided by the screening stage, never by a filter in front of it. The only bound is this safety limit, which exists to
stop a runaway provider (a feed that suddenly lists the whole archive) from flooding the catalog in one run. It is
deliberately generous. When it cuts, it cuts in the order the provider returned the records, and the run says so.

The daily limits on provider requests and cost (providers/provider_rules.toml) are separate and stay in force; they
bound how much is fetched, this bounds how much of it is admitted.

Seeds, fixtures and references are not counted: seeds and fixtures are the operator's own input, and references are
bounded by the reference settings.
"""

from __future__ import annotations

import sqlite3
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

from paperwatch.config import CollectionSettings
from paperwatch.core.clock import day_start_timestamp_at
from paperwatch.core.discovery_routes import RouteKind, classify_discovery_route
from paperwatch.core.plurals import count_noun
from paperwatch.storage.candidate_budget_counts import list_origin_routes_of_papers_discovered_since

UNLIMITED_ADMISSIONS = sys.maxsize
COUNTED_ROUTE_KINDS = frozenset({RouteKind.CURRENT_RELEASE, RouteKind.HISTORICAL_SEARCH, RouteKind.EXPANSION})
SAFETY_LIMIT_SETTING_NAME = "collection.candidate_safety_limit_per_run"


@dataclass
class CandidateAdmissionBudget:
    """What one run may still admit, and what was admitted today for the operator's summary."""

    run_safety_limit: int
    admitted_this_run: int = 0
    admitted_today_by_kind: Counter[RouteKind] = field(default_factory=Counter)
    # Routes the safety limit cut this run, with the number of new records it left out (provider order kept).
    records_cut_by_route: dict[str, int] = field(default_factory=dict)

    @classmethod
    def load_for_day(
        cls,
        connection: sqlite3.Connection,
        collection_settings: CollectionSettings,
        moment: datetime,
        report_timezone: ZoneInfo,
    ) -> CandidateAdmissionBudget:
        """A fresh run limit, with today's admissions counted from the catalog (they survive restarts)."""
        day_start_timestamp = day_start_timestamp_at(moment, report_timezone)
        budget = cls(run_safety_limit=collection_settings.candidate_safety_limit_per_run)
        for origin_route in list_origin_routes_of_papers_discovered_since(connection, day_start_timestamp):
            route_kind = classify_discovery_route(origin_route)
            if route_kind in COUNTED_ROUTE_KINDS:
                budget.admitted_today_by_kind[route_kind] += 1
        return budget

    # ---- what was admitted --------------------------------------------------------------------------------------

    @property
    def admitted_today(self) -> int:
        return sum(self.admitted_today_by_kind.values())

    @property
    def admitted_today_by_current_releases(self) -> int:
        return self.admitted_today_by_kind[RouteKind.CURRENT_RELEASE]

    @property
    def admitted_today_by_historical_search(self) -> int:
        return self.admitted_today_by_kind[RouteKind.HISTORICAL_SEARCH]

    @property
    def admitted_today_by_expansion(self) -> int:
        return self.admitted_today_by_kind[RouteKind.EXPANSION]

    def record_route_admissions(self, discovery_route: str, admitted_count: int) -> None:
        route_kind = classify_discovery_route(discovery_route)
        if route_kind in COUNTED_ROUTE_KINDS:
            self.admitted_this_run += admitted_count
            self.admitted_today_by_kind[route_kind] += admitted_count

    def record_cut(self, discovery_route: str, records_left_out: int) -> None:
        """The safety limit stopped `discovery_route` with `records_left_out` new records not admitted."""
        if records_left_out > 0:
            self.records_cut_by_route[discovery_route] = (
                self.records_cut_by_route.get(discovery_route, 0) + records_left_out
            )

    # ---- what may still be admitted -----------------------------------------------------------------------------

    @property
    def remaining_this_run(self) -> int:
        return max(0, self.run_safety_limit - self.admitted_this_run)

    def remaining_for_route(self, discovery_route: str) -> int:
        """How many new papers `discovery_route` may still admit in this run."""
        return self.remaining_for(classify_discovery_route(discovery_route))

    def remaining_for(self, route_kind: RouteKind) -> int:
        if route_kind in COUNTED_ROUTE_KINDS:
            return self.remaining_this_run
        return UNLIMITED_ADMISSIONS  # seeds, fixtures, references: bounded elsewhere

    def describe(self) -> str:
        return (
            f"{count_noun(self.admitted_today, 'new candidate')} admitted today: "
            f"{self.admitted_today_by_current_releases} current, {self.admitted_today_by_historical_search} "
            f"historical, {self.admitted_today_by_expansion} expansion; safety limit {self.run_safety_limit} per run"
        )

    def describe_cuts(self) -> list[str]:
        """One line per route the safety limit cut in this run (empty when it never bound)."""
        return [
            f"  safety limit reached: {route} left {count_noun(left_out, 'new record')} unadmitted, in provider order "
            f"({SAFETY_LIMIT_SETTING_NAME} = {self.run_safety_limit})"
            for route, left_out in sorted(self.records_cut_by_route.items())
        ]
