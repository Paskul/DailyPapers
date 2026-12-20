"""What the expansion routes start from, per active topic, and how their budgets are shared between topics.

Sources of a topic:
  * its seeds (library seeds and resolved example papers): the user's own. A seed is used only when
    collector.allow_lookup_by_seed_identifier is true, whether or not a public route also found it; otherwise it is
    counted as idle so `status` can say why (storage/expansion_sources.py);
  * the papers paperwatch read whose topic assessment reached discovery.citing_works_minimum_topic_score: the tool's
    own judgement, eligible unless the user rated the paper (then only with seed lookups allowed).
Only ACTIVE topics are ever passed here (CollectionContext.topics), so a paused or archived topic causes no request.

OpenAlex ids: a source the catalog knows only by DOI or arXiv id is looked up once by the existing single-work lookup
(free at OpenAlex), at most discovery.openalex_id_lookups_per_run per run; a failed lookup is retried a week later.

Fair sharing: `pick_least_served_topic` gives the next unit of a run's budget to the topic with the least work done
so far relative to its priority, as the historical search shares its pages.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

from paperwatch.config.sections.discovery import DiscoverySettings
from paperwatch.core.clock import parse_utc_timestamp
from paperwatch.core.errors import ProviderUnavailable, SourceAccessDenied, SourceRequestBudgetExhausted
from paperwatch.core.plurals import choose_by_count, count_noun
from paperwatch.core.topic_records import ActiveTopic
from paperwatch.pipeline.collection_context import CollectionContext
from paperwatch.pipeline.discovery.reference_fetch import look_up_openalex_work_of_paper
from paperwatch.providers.provider_pauses import counts_against_the_record, describe_stop_by_provider_problem
from paperwatch.storage.database import write_transaction
from paperwatch.storage.discovery_route_runs import RouteRun, RouteRunOutcome, record_route_run
from paperwatch.storage.expansion_sources import (
    list_well_rated_reviewed_papers,
    load_openalex_work_id,
    paper_was_named_or_rated_by_the_user,
)
from paperwatch.storage.source_checkpoints import (
    SearchCoverageStatus,
    SourceCheckpoint,
    load_source_checkpoint,
    save_source_checkpoint,
)
from paperwatch.topics.research_profile import build_research_profiles

SEED_LOOKUP_SETTING = "collector.allow_lookup_by_seed_identifier"
MAXIMUM_READINGS_PER_TOPIC = 50  # well-rated readings considered per topic, best first
OPENALEX_ID_LOOKUP_CHECKPOINT_PREFIX = "openalex-id-lookup:"
OPENALEX_ID_LOOKUP_RETRY = timedelta(days=7)


@dataclass(frozen=True)
class ExpansionSource:
    paper_id: str
    is_seed: bool


@dataclass(frozen=True)
class TopicSources:
    topic: ActiveTopic
    eligible: tuple[ExpansionSource, ...]  # seeds first, then readings; each paper once
    private_seed_count: int  # seeds not used because seed lookups are off

    def describe_private_seeds(self) -> str | None:
        if not self.private_seed_count:
            return None
        return (
            f"{count_noun(self.private_seed_count, 'seed')} of yours {choose_by_count(self.private_seed_count, 'is', 'are')} not used (no request is built from your own papers); set "
            f"{SEED_LOOKUP_SETTING} = true to use them"
        )


def collect_topic_sources(
    context: CollectionContext,
    discovery_settings: DiscoverySettings,
    *,
    allow_seed_lookups: bool,
    include_readings: bool = True,
) -> list[TopicSources]:
    """Each active topic's sources, in topic order."""
    profiles = {profile.topic_id: profile for profile in build_research_profiles(context.connection, context.topics)}
    all_sources = []
    for topic in context.topics:
        profile = profiles.get(topic.topic_id)
        seed_paper_ids = list(dict.fromkeys(seed.paper_id for seed in profile.active_seeds)) if profile else []
        eligible: list[ExpansionSource] = []
        private_seed_count = 0
        for seed_paper_id in seed_paper_ids:
            if allow_seed_lookups:
                eligible.append(ExpansionSource(seed_paper_id, is_seed=True))
            else:
                private_seed_count += 1
        if include_readings:
            eligible += [
                ExpansionSource(paper_id, is_seed=False)
                for paper_id in list_well_rated_reviewed_papers(
                    context.connection,
                    topic.topic_id,
                    minimum_topic_score=discovery_settings.citing_works_minimum_topic_score,
                    limit=MAXIMUM_READINGS_PER_TOPIC,
                )
                if paper_id not in seed_paper_ids
                and (allow_seed_lookups or not paper_was_named_or_rated_by_the_user(context.connection, paper_id))
            ]
        all_sources.append(TopicSources(topic, tuple(eligible), private_seed_count))
    return all_sources


@dataclass
class OpenAlexIdResolver:
    """The OpenAlex work id of a source: from the catalog, else by one lookup within the run's allowance."""

    context: CollectionContext
    lookups_left: int
    stopped_reason: str | None = None  # set when the provider is unavailable or out of budget
    lookups_sent: int = 0
    _resolved: dict[str, str | None] = field(default_factory=dict)

    def openalex_work_id(self, paper_id: str) -> str | None:
        if paper_id in self._resolved:
            return self._resolved[paper_id]
        work_id = load_openalex_work_id(self.context.connection, paper_id)
        if work_id is None and self._may_look_up(paper_id):
            work_id = self._look_up(paper_id)
        self._resolved[paper_id] = work_id
        return work_id

    def _may_look_up(self, paper_id: str) -> bool:
        if self.lookups_left <= 0 or self.stopped_reason is not None:
            return False
        previous = load_source_checkpoint(self.context.connection, OPENALEX_ID_LOOKUP_CHECKPOINT_PREFIX + paper_id)
        return (
            previous is None
            or previous.last_completed_interval_end is None
            or (
                self.context.started_at - parse_utc_timestamp(previous.last_completed_interval_end)
                >= OPENALEX_ID_LOOKUP_RETRY
            )
        )

    def _look_up(self, paper_id: str) -> str | None:
        self.lookups_left -= 1
        self.lookups_sent += 1
        try:
            found = look_up_openalex_work_of_paper(self.context, paper_id)
        except SourceRequestBudgetExhausted as budget_problem:
            self.stopped_reason = f"[{budget_problem.failed_component}] {budget_problem}"
            return None
        except SourceAccessDenied:
            return None  # e.g. a private seed while lookups are off: the gateway refused, nothing was sent
        except ProviderUnavailable as outage:
            self.stopped_reason = describe_stop_by_provider_problem(outage)
            if counts_against_the_record(outage):
                # This paper's own lookup failed: wait OPENALEX_ID_LOOKUP_RETRY before asking again, so a lookup
                # that always fails cannot stop the stages that need it on every run.
                self._save_lookup_checkpoint(paper_id, f"lookup failed: {outage}")
            return None
        work_id = load_openalex_work_id(self.context.connection, paper_id) if found is not None else None
        self._save_lookup_checkpoint(paper_id, "found" if work_id else "OpenAlex has no matching record")
        return work_id

    def _save_lookup_checkpoint(self, paper_id: str, stop_reason: str) -> None:
        """Note when the paper was looked up (the lookup is not repeated for OPENALEX_ID_LOOKUP_RETRY), and why."""
        with write_transaction(self.context.connection):
            save_source_checkpoint(
                self.context.connection,
                SourceCheckpoint(
                    search_key=OPENALEX_ID_LOOKUP_CHECKPOINT_PREFIX + paper_id,
                    source_name="openalex",
                    coverage_status=SearchCoverageStatus.EXHAUSTED,
                    stop_reason=stop_reason,
                    last_completed_interval_end=self.context.started_at_timestamp,
                ),
            )


def pick_least_served_topic(
    topic_ids_with_work: list[str], served_by_topic: dict[str, int], topics: tuple[ActiveTopic, ...]
) -> str | None:
    """The topic whose share so far, relative to its priority, is smallest; ties go to the higher priority, then
    to the topic listed first."""
    priorities = {topic.topic_id: topic.priority for topic in topics}
    order = {topic.topic_id: position for position, topic in enumerate(topics)}
    if not topic_ids_with_work:
        return None
    return min(
        topic_ids_with_work,
        key=lambda topic_id: (
            served_by_topic.get(topic_id, 0) / max(priorities.get(topic_id, 1.0), 1e-9),
            -priorities.get(topic_id, 1.0),
            order.get(topic_id, 0),
        ),
    )


def is_due(checkpoint: SourceCheckpoint | None, context: CollectionContext, interval_hours: int) -> bool:
    """Never completed, or completed at least `interval_hours` before this run started."""
    if checkpoint is None or checkpoint.last_completed_interval_end is None:
        return True
    return context.started_at - parse_utc_timestamp(checkpoint.last_completed_interval_end) >= timedelta(
        hours=interval_hours
    )


def record_switched_off(context: CollectionContext, route_family: str, setting_name: str) -> str:
    """Every active topic's row says the route is off, and the run says so once."""
    for topic in context.topics:
        record_route_run(
            context.connection,
            RouteRun(
                coverage_key=f"{route_family}@{topic.topic_id}",
                route_family=route_family,
                run_started_at=context.started_at_timestamp,
                outcome=RouteRunOutcome.OFF,
                topic_id=topic.topic_id,
                stop_reason=f"off ({setting_name} = false)",
            ),
        )
    return f"{route_family}: off ({setting_name} = false)"
