"""What every stage of one collection run shares: the database, the topics, the collection settings, the job attempt
limit, one gateway, the clock, and the budget. A stage that needs other settings takes them as arguments."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

from paperwatch.config import CollectionSettings
from paperwatch.core import clock
from paperwatch.core.topic_records import ActiveTopic
from paperwatch.pipeline.admission_filter import AdmissionFilter
from paperwatch.pipeline.candidate_budget import CandidateAdmissionBudget
from paperwatch.providers.provider_gateway import ProviderGateway


@dataclass
class CollectionContext:
    connection: sqlite3.Connection
    topics: tuple[ActiveTopic, ...]
    collection_settings: CollectionSettings
    max_attempts_per_job: int  # for every job a collection stage queues
    build_gateway: Callable[[], ProviderGateway]
    started_at: datetime  # one "now" for the whole run: windows, gaps, and interval ends all agree
    report_timezone: ZoneInfo  # decides when the day of the daily limits began
    candidate_budget: CandidateAdmissionBudget
    active_seed_paper_ids: frozenset[str] = frozenset()
    _gateway: ProviderGateway | None = field(default=None, repr=False)

    @property
    def admission_filter(self) -> AdmissionFilter:
        """Leaves out new records of excluded work types and languages ([collection]); see pipeline/admission_filter."""
        return AdmissionFilter.from_settings(self.collection_settings)

    @classmethod
    def start(
        cls,
        connection: sqlite3.Connection,
        topics: tuple[ActiveTopic, ...],
        collection_settings: CollectionSettings,
        *,
        max_attempts_per_job: int,
        build_gateway: Callable[[], ProviderGateway],
        report_timezone: ZoneInfo,
        active_seed_paper_ids: frozenset[str] = frozenset(),
    ) -> CollectionContext:
        started_at = clock.utc_now()
        return cls(
            connection=connection,
            topics=topics,
            collection_settings=collection_settings,
            max_attempts_per_job=max_attempts_per_job,
            build_gateway=build_gateway,
            started_at=started_at,
            report_timezone=report_timezone,
            candidate_budget=CandidateAdmissionBudget.load_for_day(
                connection, collection_settings, started_at, report_timezone
            ),
            active_seed_paper_ids=active_seed_paper_ids,
        )

    @property
    def gateway(self) -> ProviderGateway:
        """Built on first use, so a run that needs no provider never loads the credentials file."""
        if self._gateway is None:
            self._gateway = self.build_gateway()
        return self._gateway

    @property
    def started_at_timestamp(self) -> str:
        return clock.format_utc_timestamp(self.started_at)
