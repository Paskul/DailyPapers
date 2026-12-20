"""The worker's handler of `abstract_triage` jobs: rate one topic's waiting short-listed abstracts.

The ratings of each model call are committed by paperwatch.pipeline.screening.abstract_triage as soon as the call is
answered, so the job is resumable: a failure (an outage, a stop) keeps the ratings of the calls already made, and the
next attempt offers only what is still unrated. Storing a rating twice (a job whose lease was lost meanwhile) stores
the same kind of fact again; the commit with `job done` itself writes nothing more.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from paperwatch.app.context import AppContext
from paperwatch.pipeline.screening.abstract_triage import AbstractTriageJobInput, run_abstract_triage
from paperwatch.storage.jobs import ClaimedJob

if TYPE_CHECKING:
    from paperwatch.app.worker.job_handlers import JobHandlerResult


def handle_abstract_triage_job(app: AppContext, claimed_job: ClaimedJob) -> JobHandlerResult:
    from paperwatch.app.worker.job_handlers import JobHandlerResult  # here: job_handlers imports this module

    job_input = AbstractTriageJobInput.from_payload(claimed_job.input_payload)
    topic = next(
        (topic for topic in app.load_active_topics(pause_expired=True) if topic.topic_id == job_input.topic_id), None
    )
    if topic is None:
        return JobHandlerResult(
            lambda connection: None, f"abstract triage of {job_input.topic_id}: the topic is not active; no model call"
        )
    if not app.config.triage.enabled:
        return JobHandlerResult(
            lambda connection: None, f"abstract triage of topic {topic.topic_key}: triage is off; no model call"
        )
    outcome = run_abstract_triage(app, topic, app.config.triage, job_id=claimed_job.job_id)
    return JobHandlerResult(lambda connection: None, outcome.describe())
