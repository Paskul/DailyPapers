"""What needs the operator: the one list that `paperwatch status` and the dashboard show. Each of them only formats it, so
neither can miss what the other one names.

The list comes from the database, the settings, the lock files and the daily unit files. Finding it writes nothing and
starts nothing.

The dashboard may show `kind`, `severity`, `subject`, `message` and `count` to visitors who see only the pipeline's state, so
those hold no error text, topic key or paper title. Such text has fields of its own.

A `paperwatch run` that is gone, a missed collection, a missed report and readings that no worker takes are told only in
a home whose schedule somebody keeps (paperwatch.app.scheduler.schedule_keeper). A new home, a demo home and a home that
is run by hand are not late for anything: `status` and the dashboard say when they last ran, and nothing more.
"""

from __future__ import annotations

import functools
import sqlite3
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any

from paperwatch.app.scheduler.due_runs import find_overdue_runs
from paperwatch.app.scheduler.schedule_keeper import SYSTEM_UNIT_DIR, ScheduleKeeping, load_schedule_keeping
from paperwatch.app.scheduler.scheduler_run import read_run_history
from paperwatch.app.scheduler.time_limits import report_time_limit
from paperwatch.app.unfinished_reports import describe_unfinished_report
from paperwatch.config import AppConfig
from paperwatch.config.unit_names import DAILY_COLLECT_SERVICE, DAILY_REPORT_SERVICE, DAILY_WORKER_SERVICE
from paperwatch.core.clock import format_utc_timestamp
from paperwatch.core.plurals import choose_by_count, count_noun
from paperwatch.models.embedding_model_registry import look_up_pinned_embedding_model
from paperwatch.models.registry import MODEL_SERVICE_NAME_PREFIX
from paperwatch.models.spend_limits import read_hosted_spend
from paperwatch.models.text_embedders import EMBEDDING_BACKEND_HASHING
from paperwatch.providers.provider_pauses import load_provider_pauses, provider_display_name
from paperwatch.providers.provider_rules import load_provider_access_rules
from paperwatch.storage.abstract_triage_store import load_triage_state_by_topic
from paperwatch.storage.batch_requests import list_possibly_paid_submissions
from paperwatch.storage.dashboard_overview_queries import (
    OK_REQUEST_OUTCOMES,
    count_jobs_failed_since,
    count_provider_requests_since,
    load_jobs_failed_since,
    load_provider_cost_spent,
    load_provider_requests_reserved,
    load_service_states,
)
from paperwatch.storage.process_liveness import is_process_token_alive
from paperwatch.storage.reports import load_report_dates_being_written, load_unfinished_reports
from paperwatch.storage.schedule_history import count_jobs_due_at, is_worker_running, load_last_worker_job_finished_at
from paperwatch.storage.status_queries import (
    count_running_jobs_with_expired_lease,
    summarize_unused_paid_batch_results,
)
from paperwatch.storage.unwritable_notes import count_rows_with_unwritable_notes
from paperwatch.topics.active_topics import load_active_topics
from paperwatch.topics.research_profile import build_research_profiles

RECENT_PROBLEM_WINDOW = timedelta(hours=24)
FAILED_JOB_SAMPLE = 5
UNUSED_BATCH_RESULT_GRACE = timedelta(hours=24)
POSSIBLY_PAID_LOOKBACK = timedelta(days=30)
SINCE_EVER = ""  # sorts before every stored timestamp

EXTRACTOR_MISSING = "extractor_missing"
RUN_AGAIN = (
    "start `paperwatch run` again (nothing keeps the schedule now), or run a day by hand with `paperwatch run --once`"
)

ProcessCheck = Callable[[str | None], bool]  # tells from a process token whether that process lives


class AlertSeverity(StrEnum):
    ERROR = "error"
    WARNING = "warning"


@dataclass(frozen=True)
class OperatorAlert:
    kind: str
    severity: AlertSeverity
    subject: str  # what it is about, in a word or two
    message: str  # one sentence without its full stop; a time in it is a stored UTC time
    next_step: str | None = None  # what the operator can do, with commands in `backticks`
    count: int | None = None
    paused_until: str | None = None
    last_error: str | None = None  # stored error text, for the operator only
    topic_key: str | None = None  # the topic it is about, for the operator only
    details: Mapping[str, Any] = field(default_factory=dict)  # further fields of this kind in the dashboard's answer


def find_operator_alerts(connection: sqlite3.Connection, app_config: AppConfig, now: datetime) -> list[OperatorAlert]:
    """Everything that needs the operator at `now`, errors before warnings. A next step that several alerts share stands
    in the first of them only."""
    is_alive = functools.partial(is_process_token_alive, app_config.process_run_dir)
    alerts = [
        *_missed_schedule(connection, app_config, now, is_alive),
        *_unfinished_reports(connection, is_alive),
        *_jobs(connection, now),
        *_paused_models(connection, now),
        *_providers(connection, now),
        *_hosted_spend(connection, app_config, now, is_alive),
        *_batches(connection, now),
        *_unwritable_notes(connection),
        *_triage_fallback(connection, app_config),
        *_topics(connection),
        *_missing_parts(app_config),
    ]
    return list(_name_each_step_once(sorted(alerts, key=lambda alert: alert.severity != AlertSeverity.ERROR)))


def _name_each_step_once(alerts: list[OperatorAlert]) -> Iterator[OperatorAlert]:
    """A schedule that nothing keeps any more causes up to four alerts, and starting it again ends them all."""
    named_steps: set[str | None] = set()
    for alert in alerts:
        yield replace(alert, next_step=None) if alert.next_step in named_steps else alert
        named_steps.add(alert.next_step)


def is_embedding_model_missing(app_config: AppConfig) -> bool:
    """True when the configured embedding model is a real one whose files are not all installed."""
    screening_settings = app_config.screening
    if screening_settings.embedding_backend == EMBEDDING_BACKEND_HASHING:
        return False
    return not all(
        (app_config.embedding_model_dir / pinned_file.file_name).is_file()
        for pinned_file in look_up_pinned_embedding_model(screening_settings.embedding_model).pinned_files
    )


# ---- the schedule -----------------------------------------------------------------------------------------------------


def _missed_schedule(
    connection: sqlite3.Connection, app_config: AppConfig, now: datetime, is_alive: ProcessCheck
) -> Iterator[OperatorAlert]:
    keeping = load_schedule_keeping(connection, app_config)
    if not keeping.owner_counts_on_it:
        return
    lost_run = keeping.lost_daily_run
    if lost_run is not None:
        yield OperatorAlert(
            "run_gone",
            AlertSeverity.ERROR,
            "schedule",
            f"paperwatch run, started at {format_utc_timestamp(lost_run.started_at)}, "
            + (
                f"failed at {format_utc_timestamp(lost_run.finished_at)}"
                if lost_run.finished_at is not None
                else "ended without being stopped (killed, crashed, or the machine went off)"
            ),
            next_step=RUN_AGAIN,
            last_error=lost_run.failure,
        )
    history = read_run_history(connection, app_config.process_run_dir)
    overdue = find_overdue_runs(app_config.schedule, app_config.report, now, history)
    if overdue.missed_collect_time is not None:
        last_collect = history.last_collect_started_at
        yield OperatorAlert(
            "collect_overdue",
            AlertSeverity.ERROR,
            "collection",
            f"no papers were collected at {format_utc_timestamp(overdue.missed_collect_time)} as planned; "
            + (
                f"the last collection that worked started at {format_utc_timestamp(last_collect)}"
                if last_collect is not None
                else "no collection has worked yet"
            ),
            next_step=_how_to_go_on(keeping, "collect", DAILY_COLLECT_SERVICE),
        )
    if (
        overdue.missed_report_date is not None
        and overdue.missed_report_date not in history.unfinished_report_dates  # it is told as unfinished
        and not load_report_dates_being_written(connection, is_alive)
    ):
        published = history.published_report_dates
        yield OperatorAlert(
            "report_overdue",
            AlertSeverity.ERROR,
            "report",
            f"the report for {overdue.missed_report_date} was not published; "
            + (f"the last one is for {max(published)}" if published else "none has been published yet"),
            next_step=_how_to_go_on(keeping, "report", DAILY_REPORT_SERVICE),
        )
    # While a report is written, the worker is stopped for at most this long, and that is no fault.
    longest_worker_pause = report_time_limit(app_config.report, 1 + len(history.unfinished_report_dates))
    yield from _work_without_a_worker(connection, now - longest_worker_pause, is_alive, keeping)


def _work_without_a_worker(
    connection: sqlite3.Connection, since: datetime, is_alive: ProcessCheck, keeping: ScheduleKeeping
) -> Iterator[OperatorAlert]:
    """Jobs that a worker could have taken since that moment, while no worker lives and none has ended a job."""
    waiting_jobs = count_jobs_due_at(connection, since)
    if not waiting_jobs or is_worker_running(connection, is_alive):
        return
    last_job = load_last_worker_job_finished_at(connection)
    if last_job is not None and last_job > since:
        return
    yield OperatorAlert(
        "readings_waiting",
        AlertSeverity.ERROR,
        "worker",
        f"{count_noun(waiting_jobs, 'job')} {choose_by_count(waiting_jobs, 'waits', 'wait')} and no worker runs; "
        + (
            f"the last job ended at {format_utc_timestamp(last_job)}"
            if last_job is not None
            else "no job has ended in the last 30 days"
        ),
        next_step=_how_to_go_on(keeping, "work", DAILY_WORKER_SERVICE),
        count=waiting_jobs,
    )


def _how_to_go_on(keeping: ScheduleKeeping, command: str, service_name: str) -> str:
    """Where the reason stands, or, when nothing keeps the schedule any more, how to start it again."""
    if keeping.timer_unit_dir is not None:
        scope_option = "" if keeping.timer_unit_dir == SYSTEM_UNIT_DIR else "--user "
        return f"`journalctl {scope_option}-u {service_name}` says why"
    if keeping.daily_run_is_alive:
        return f"`state/logs/{command}.log` in the home says why"
    return RUN_AGAIN


def _unfinished_reports(connection: sqlite3.Connection, is_alive: ProcessCheck) -> Iterator[OperatorAlert]:
    for report in load_unfinished_reports(connection, is_alive):
        message, next_step = describe_unfinished_report(report)
        yield OperatorAlert(
            "report_unfinished",
            AlertSeverity.ERROR,
            "report",
            message,
            next_step=next_step,
            details={"report_date": report.report_date},
        )


# ---- jobs, models, providers, spend -----------------------------------------------------------------------------------


def _jobs(connection: sqlite3.Connection, now: datetime) -> Iterator[OperatorAlert]:
    failed_jobs = count_jobs_failed_since(connection, SINCE_EVER)
    if failed_jobs:
        failed_lately = count_jobs_failed_since(connection, format_utc_timestamp(now - RECENT_PROBLEM_WINDOW))
        when = (
            " in the last 24 hours"
            if failed_lately == failed_jobs
            else f", {failed_lately or 'none'} of them in the last 24 hours"
        )
        yield OperatorAlert(
            "failed_jobs",
            AlertSeverity.ERROR if failed_lately else AlertSeverity.WARNING,
            "jobs",
            f"{count_noun(failed_jobs, 'job')} failed for good{when}",
            next_step="`paperwatch status jobs` shows why, `paperwatch retry-failed` queues them again",
            count=failed_jobs,
            details={
                "latest": [asdict(job) for job in load_jobs_failed_since(connection, SINCE_EVER, FAILED_JOB_SAMPLE)]
            },
        )
    lost_jobs = count_running_jobs_with_expired_lease(connection, format_utc_timestamp(now))
    if lost_jobs:
        yield OperatorAlert(
            "jobs_lost_their_worker",
            AlertSeverity.WARNING,
            "worker",
            f"{count_noun(lost_jobs, 'running job')} lost its worker; the next worker reclaims it",
            count=lost_jobs,
        )


def _paused_models(connection: sqlite3.Connection, now: datetime) -> Iterator[OperatorAlert]:
    now_text = format_utc_timestamp(now)
    for state in load_service_states(connection):
        if not state.service.startswith(MODEL_SERVICE_NAME_PREFIX) or (state.paused_until or "") <= now_text:
            continue
        model_name = state.service.removeprefix(MODEL_SERVICE_NAME_PREFIX)
        yield OperatorAlert(
            "model_paused",
            AlertSeverity.WARNING,
            f"model {model_name}",
            f"model {model_name} is paused until {state.paused_until} after "
            f"{count_noun(state.consecutive_failures, 'failure')}",
            paused_until=state.paused_until,
            last_error=state.last_error,
        )


def _providers(connection: sqlite3.Connection, now: datetime) -> Iterator[OperatorAlert]:
    for pause in load_provider_pauses(connection, now):
        until = format_utc_timestamp(pause.paused_until)
        is_failure = pause.operation is not None or pause.consecutive_failures > 0
        yield OperatorAlert(
            "provider_paused",
            AlertSeverity.WARNING,
            pause.route_name,
            replace(pause, last_error=None).describe() if is_failure else f"{pause.route_name} is paused until {until}",
            paused_until=until,
            last_error=pause.last_error,
            details={"provider_name": pause.provider_name, "operation": pause.operation},
        )
    for requests in count_provider_requests_since(connection, format_utc_timestamp(now - RECENT_PROBLEM_WINDOW)):
        if requests.outcome in OK_REQUEST_OUTCOMES:
            continue
        noun = f"{provider_display_name(requests.provider_name)} request"
        yield OperatorAlert(
            "provider_errors",
            AlertSeverity.WARNING,
            requests.provider_name,
            f"{count_noun(requests.request_count, noun)} ended '{requests.outcome}' in the last 24 hours",
            count=requests.request_count,
            last_error=requests.last_error_message,
            details={"last_at": requests.last_started_at},
        )
    budget_date = now.astimezone(UTC).date().isoformat()  # provider budgets count UTC days
    reserved = load_provider_requests_reserved(connection, budget_date)
    spent = load_provider_cost_spent(connection, budget_date)
    for provider_name, rule in sorted(load_provider_access_rules().providers.items()):
        display_name = provider_display_name(provider_name)
        if reserved.get(provider_name, 0) >= rule.daily_request_budget:
            yield OperatorAlert(
                "budget_exhausted",
                AlertSeverity.WARNING,
                provider_name,
                f"all {rule.daily_request_budget} requests of today's {display_name} budget are used",
            )
        if rule.daily_cost_allowance is not None and sum(spent.get(provider_name, {}).values()) >= (
            rule.daily_cost_allowance
        ):
            yield OperatorAlert(
                "budget_exhausted",
                AlertSeverity.WARNING,
                provider_name,
                f"today's {display_name} cost allowance is spent",
            )


def _hosted_spend(
    connection: sqlite3.Connection, app_config: AppConfig, now: datetime, is_alive: ProcessCheck
) -> Iterator[OperatorAlert]:
    if not app_config.hosted_models_enabled:
        return
    spend = read_hosted_spend(connection, now, app_config.report_timezone, is_alive)
    may_still_arrive = spend.unanswered_batch_usd
    for period, spent, limit in (
        ("today", spend.today_usd, app_config.spend.daily_limit_usd),
        ("this month", spend.this_month_usd, app_config.spend.monthly_limit_usd),
    ):
        if spent + may_still_arrive < limit:  # the same rule that stops hosted calls (models.spend_limits)
            continue
        pending_text = f" (plus up to ${may_still_arrive:.2f} from batches)" if may_still_arrive else ""
        yield OperatorAlert(
            "spend_limit_reached",
            AlertSeverity.ERROR,
            "hosted models",
            f"hosted spend {period} ${spent:.2f}{pending_text} reached its limit ${limit:.2f}; hosted calls wait for "
            "the next period",
        )


def _batches(connection: sqlite3.Connection, now: datetime) -> Iterator[OperatorAlert]:
    unused = summarize_unused_paid_batch_results(
        connection, waited_since_timestamp=format_utc_timestamp(now - UNUSED_BATCH_RESULT_GRACE)
    )
    if unused.request_count:
        yield OperatorAlert(
            "batch_results_unused",
            AlertSeverity.WARNING,
            "batches",
            f"{count_noun(unused.request_count, 'paid batch result')} (${unused.cost_usd:.2f}) never used by a reading",
            next_step="`paperwatch status jobs` shows the jobs that asked for them; `paperwatch retry-failed` queues "
            "failed ones again, and a job that runs again reuses a stored result; `paperwatch work` runs the rest",
            count=unused.request_count,
        )
    possibly_paid = list_possibly_paid_submissions(connection, now - POSSIBLY_PAID_LOOKBACK)
    if possibly_paid:
        total_usd = sum(submission.possibly_paid_usd for submission in possibly_paid)
        yield OperatorAlert(
            "batches_possibly_paid",
            AlertSeverity.WARNING,
            "batches",
            f"{count_noun(len(possibly_paid), 'batch', 'batches')} of the last 30 days (${total_usd:.2f}) may have been "
            "paid without a result; the requests were sent again",
            next_step="`paperwatch status queue` says which and why",
            count=len(possibly_paid),
        )


# ---- the database, the topics, and the parts to install ---------------------------------------------------------------


def _unwritable_notes(connection: sqlite3.Connection) -> Iterator[OperatorAlert]:
    counts = count_rows_with_unwritable_notes(connection)
    if counts.total:
        yield OperatorAlert(
            "notes_never_written",
            AlertSeverity.ERROR,
            "notes",
            f"Notes never written: {count_noun(counts.reviews, 'review')} and "
            f"{count_noun(counts.comparisons, 'comparison')} have an id that is not an internal id, so the database "
            "was changed outside paperwatch; the log names each row",
            count=counts.total,
        )


def _triage_fallback(connection: sqlite3.Connection, app_config: AppConfig) -> Iterator[OperatorAlert]:
    fallback_count = sum(state.fell_back for state in load_triage_state_by_topic(connection).values())
    if fallback_count:
        yield OperatorAlert(
            "triage_fell_back",
            AlertSeverity.WARNING,
            "abstract triage",
            f"{count_noun(fallback_count, 'topic')} fell back to the fused order at the last collect: their abstract "
            f"ratings waited longer than {app_config.triage.max_wait_hours:g} hours ([screening.triage] "
            "max_wait_hours), so papers were promoted without them",
            count=fallback_count,
        )


def _topics(connection: sqlite3.Connection) -> Iterator[OperatorAlert]:
    topics = load_active_topics(connection)
    if not topics:
        yield OperatorAlert(
            "no_active_topic",
            AlertSeverity.WARNING,
            "topics",
            "no active topic",
            next_step="add one with `paperwatch topic add`",
        )
    for profile in build_research_profiles(connection, topics):
        for explanation in profile.explain_missing_inputs():
            yield OperatorAlert(
                "topic_input_missing", AlertSeverity.WARNING, "topics", explanation, topic_key=profile.topic_key
            )


def _missing_parts(app_config: AppConfig) -> Iterator[OperatorAlert]:
    if is_embedding_model_missing(app_config):
        yield OperatorAlert(
            "embedding_model_missing",
            AlertSeverity.ERROR,
            "embedding model",
            "the screening embedding model is not installed",
            next_step="run `paperwatch embedder install`",
        )
    if not app_config.extractor.image:
        yield OperatorAlert(
            EXTRACTOR_MISSING,
            AlertSeverity.WARNING,
            "extractor",
            "no PDF extractor image is set up, so papers without an HTML version on arXiv are read from their "
            "abstracts",
            next_step="`paperwatch status collection` says how to set it up",
        )
