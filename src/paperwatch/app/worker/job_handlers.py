"""The worker's job handlers, one per job kind, and the registry that maps a job kind to its handler.

Each handler performs the slow external work (model calls) OUTSIDE any write transaction and returns the database
writes to commit; those writes and `job done` then commit together under the lease check
(paperwatch.app.worker.work_cycle). After a successful commit the handler's file output (the permanent reading or
comparison note) is written; if that write fails, `report` restores the note from the saved review or comparison.

Job kinds:
    review_paper       read one paper; its commit also queues its comparison
    select_references  the research role chooses which cited works of a reviewed paper to read
    compare_reviews    the comparison role compares two saved reviews on the same question
    reassess_topic     the topic assessor re-assesses one saved review against a new or changed topic
    suggest_phrases    the phrase suggester proposes public search phrases for one topic (stored as `proposed`)
    abstract_triage    the model rates one topic's short-listed abstracts (app/worker/triage_job.py)
Only a review_paper job changes its paper's status; the other kinds have no paper of their own.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass

from paperwatch.app.context import AppContext, comparison_queue_settings, extracted_text_settings, reading_capacity
from paperwatch.app.worker.triage_job import handle_abstract_triage_job
from paperwatch.core.abstract_triage import ABSTRACT_TRIAGE_JOB_KIND
from paperwatch.core.clock import utc_now, utc_now_timestamp
from paperwatch.core.errors import SourceInputError
from paperwatch.core.plurals import count_noun
from paperwatch.pipeline.comparisons.comparison_job import prepare_comparison, write_comparison
from paperwatch.pipeline.comparisons.comparison_queue import ComparisonJobInput, queue_comparison_for_review
from paperwatch.pipeline.discovery.phrase_suggestions import (
    SUGGEST_PHRASES_JOB_KIND,
    PhraseSuggestionJobInput,
    StoredSuggestions,
    prepare_phrase_suggestion,
    store_phrase_suggestions,
)
from paperwatch.pipeline.discovery.reference_selection import (
    SELECT_REFERENCES_JOB_KIND,
    ReferenceSelectionJobInput,
    prepare_reference_selection,
    write_reference_selection_outcome,
)
from paperwatch.pipeline.fulltext.paper_text import ExtractedTextUnavailable
from paperwatch.pipeline.reading.reading_pipeline import read_paper
from paperwatch.pipeline.reading.review_packet import build_review_packet
from paperwatch.pipeline.reading.review_records import store_completed_reading
from paperwatch.pipeline.reading.topic_reassessment import (
    ReassessmentJobInput,
    reassess_saved_reading,
    store_reassessment,
)
from paperwatch.rendering.comparison_notes import write_comparison_note_if_missing
from paperwatch.rendering.review_notes import load_selected_review, write_paper_note_if_missing
from paperwatch.roles.base import run_role_with_one_repair
from paperwatch.roles.comparison import COMPARISON_ROLE
from paperwatch.roles.phrase_suggester import PHRASE_SUGGESTER_ROLE
from paperwatch.roles.research import RESEARCH_ROLE
from paperwatch.storage.catalog import StoredEdition, load_edition, set_paper_status
from paperwatch.storage.jobs import COMPARE_REVIEWS_JOB_KIND, REVIEW_PAPER_JOB_KIND, ClaimedJob
from paperwatch.storage.reading_queue import (
    ReadingEnqueueOutcome,
    ReadingJobInput,
    enqueue_reading_if_needed,
    is_title_only_reading_input,
    load_dispatch_order_of_job,
    refresh_paper_status_from_work,
    select_reading_input,
)
from paperwatch.storage.source_texts import mark_extracted_text_failed
from paperwatch.storage.title_only_notes import note_promoted_paper_without_text
from paperwatch.storage.topic_reassessments import REASSESS_TOPIC_JOB_KIND
from paperwatch.topics.research_profile import load_active_seed_library_paper_ids

LOGGER = logging.getLogger(__name__)

ResultWriter = Callable[[sqlite3.Connection], None]


@dataclass(frozen=True)
class JobHandlerResult:
    """What a handler hands back: the writes to commit with `job done`, a short note for the operator, and optional
    file output to produce once the commit succeeded (never before: a lost lease must leave no file behind)."""

    write_results: ResultWriter
    completion_note: str | Callable[[], str]  # a callable is evaluated after the commit (e.g. counts it decided)
    after_commit: Callable[[], None] | None = None

    def describe_completion(self) -> str:
        return self.completion_note() if callable(self.completion_note) else self.completion_note


JobHandler = Callable[[AppContext, ClaimedJob], JobHandlerResult]


def handle_review_paper_job(app: AppContext, claimed_job: ClaimedJob) -> JobHandlerResult:
    """Read one paper: rebuild its packet from the saved edition, run the evidence-backed reading,
    and commit the review, its cited passages, and its topic assessments together with `job done`."""
    paper_id = claimed_job.required_paper_id()
    reading_job_input = ReadingJobInput.from_payload(claimed_job.input_payload)
    load_edition_checked_against_catalog(app, claimed_job, reading_job_input.edition_id)
    current_input = select_reading_input(app.connection, paper_id, reading_job_input.reading_generation)
    if current_input is None or current_input.review_input_key != claimed_job.input_version:
        # Newer text arrived after this job was queued (full text was extracted, or an abstract appeared). Queue
        # the reading of the current input in this job's place; this job ends without a model call.
        return _supersede_with_current_input(
            app, claimed_job, reading_job_input, "input superseded by newer text; no model call made"
        )
    if is_title_only_reading_input(app.connection, current_input):
        return _note_instead_of_reading_a_bare_title(claimed_job)
    try:
        review_packet = build_review_packet(
            app.connection,
            extracted_text_settings(app.config),
            paper_id,
            current_input,
            reading_capacity(app.config, app.model_registry),
        )
    except ExtractedTextUnavailable as unavailable_text:
        return _fall_back_from_unusable_text(
            app, claimed_job, reading_job_input, current_input.edition_id, unavailable_text
        )

    topics = app.load_active_topics(pause_expired=True)
    completed_reading = read_paper(
        app,
        review_packet,
        topics=topics,
        reading_settings=app.config.reading,
        screening_settings=app.config.screening,
        job_id=claimed_job.job_id,
    )
    committed_review_ids: list[str] = []

    def write_review_and_mark_paper_complete(connection: sqlite3.Connection) -> None:
        committed_review_ids.append(
            store_completed_reading(
                connection,
                paper_id=paper_id,
                job_id=claimed_job.job_id,
                completed_reading=completed_reading,
            )
        )
        set_paper_status(connection, paper_id, "complete")
        # Compare the new review with its closest comparable neighbour (within the daily limit).
        queue_comparison_for_review(
            connection, comparison_queue_settings(app.config, topics), committed_review_ids[0], utc_now()
        )

    def write_permanent_note() -> None:
        write_paper_note_if_missing(
            app.config.paper_notes_dir,
            load_selected_review(app.connection, committed_review_ids[0]),
            banner=app.config.display.banner,
        )

    best_score = max(
        (assessment.scored.reading_priority_score for assessment in completed_reading.topic_assessments), default=None
    )
    return JobHandlerResult(
        write_review_and_mark_paper_complete,
        f"review saved for paper {paper_id} ({review_packet.coverage}, "
        f"{count_noun(len(review_packet.reading_plan.sections_to_read), 'reading section')}, best reading priority "
        f"{'not rated' if best_score is None else f'{best_score}/100'})",
        after_commit=write_permanent_note,
    )


def _note_instead_of_reading_a_bare_title(claimed_job: ClaimedJob) -> JobHandlerResult:
    """A reading whose only text is the title (queued before such readings were refused): no model call; the paper
    is noted instead, as when its full text does not arrive (paperwatch.storage.title_only_notes)."""
    paper_id = claimed_job.required_paper_id()

    def note_paper(connection: sqlite3.Connection) -> None:
        note_promoted_paper_without_text(connection, paper_id, utc_now_timestamp())

    return JobHandlerResult(note_paper, "the only text is the title: no model call made; the paper is noted, not read")


def _supersede_with_current_input(
    app: AppContext, claimed_job: ClaimedJob, reading_job_input: ReadingJobInput, completion_note: str
) -> JobHandlerResult:
    paper_id = claimed_job.required_paper_id()
    dispatch_order = load_dispatch_order_of_job(app.connection, claimed_job.job_id)

    def queue_current_input(connection: sqlite3.Connection) -> None:
        enqueue_outcome, _reading_input = enqueue_reading_if_needed(
            connection,
            paper_id,
            dispatch_order=dispatch_order,
            max_attempts=claimed_job.max_attempts,
            reading_generation=reading_job_input.reading_generation,
            operator_reason=reading_job_input.operator_reason,
        )
        if enqueue_outcome != ReadingEnqueueOutcome.QUEUED:
            LOGGER.info(
                "superseded job %s: current input of %s is %s",
                claimed_job.job_id,
                paper_id,
                enqueue_outcome,
            )
        refresh_paper_status_from_work(connection, paper_id)

    return JobHandlerResult(queue_current_input, completion_note)


def _fall_back_from_unusable_text(
    app: AppContext,
    claimed_job: ClaimedJob,
    reading_job_input: ReadingJobInput,
    edition_id: str,
    problem: ExtractedTextUnavailable,
) -> JobHandlerResult:
    """The cached full text is gone or altered: record that, and queue the next best input (usually the abstract)."""
    supersede_result = _supersede_with_current_input(
        app, claimed_job, reading_job_input, f"{problem}; the next best input was queued instead"
    )

    def mark_text_failed_then_requeue(connection: sqlite3.Connection) -> None:
        mark_extracted_text_failed(connection, edition_id, error_message=str(problem)[:300])
        supersede_result.write_results(connection)

    return JobHandlerResult(mark_text_failed_then_requeue, supersede_result.completion_note)


def load_edition_checked_against_catalog(app: AppContext, claimed_job: ClaimedJob, edition_id: str) -> StoredEdition:
    """Re-check a queued id against the source records at dispatch: the edition must still exist and
    belong to the job's paper. A mismatch is never "repaired" by reading something else."""
    try:
        edition = load_edition(app.connection, edition_id)
    except LookupError:
        raise SourceInputError(
            f"job {claimed_job.job_id} names edition {edition_id}, which is not in the catalog"
        ) from None
    if edition.paper_id != claimed_job.paper_id:
        raise SourceInputError(
            f"job {claimed_job.job_id} names edition {edition_id} of paper "
            f"{edition.paper_id}, not of its own paper {claimed_job.paper_id}"
        )
    return edition


def handle_select_references_job(app: AppContext, claimed_job: ClaimedJob) -> JobHandlerResult:
    """The research role chooses up to three cited works the parent's argument depends on (and maybe one
    gap search); the host admits the choices as class-3 readings within the daily limit."""
    job_input = ReferenceSelectionJobInput.from_payload(claimed_job.input_payload)
    topics = app.load_active_topics(pause_expired=True)
    active_seed_paper_ids = load_active_seed_library_paper_ids(app.connection, topics)
    try:
        prepared = prepare_reference_selection(
            app.connection,
            job_input,
            reference_settings=app.config.references,
            topics=topics,
            collection_settings=app.config.collection,
            citation_context_text=extracted_text_settings(app.config),
            active_seed_paper_ids=active_seed_paper_ids,
            moment=utc_now(),
            report_timezone=app.config.report_timezone,
        )
    except LookupError as missing_review:
        raise SourceInputError(f"job {claimed_job.job_id}: {missing_review}") from None
    role_result = None
    if prepared.candidates:
        role_result = run_role_with_one_repair(
            role_definition=RESEARCH_ROLE,
            role_input=prepared.role_input,
            model_call_settings=app.model_call_settings,
            model_registry=app.model_registry,
            connection=app.connection,
            job_id=claimed_job.job_id,
        )
    write_summaries = []

    def write_selection(connection: sqlite3.Connection) -> None:
        write_summaries.append(
            write_reference_selection_outcome(
                connection,
                app.config.references,
                prepared,
                role_result,
                max_attempts_per_job=app.config.worker.max_attempts_per_job,
                job_id=claimed_job.job_id,
                active_seed_paper_ids=active_seed_paper_ids,
                moment=utc_now(),
                report_timezone=app.config.report_timezone,
            )
        )

    def describe_after_commit() -> str:  # the outcome is known only once the commit admitted the choices
        return (
            f"references of review {job_input.parent_review_id}: "
            + (write_summaries[0].describe() if write_summaries else "not written")
            + ("" if role_result else " (no unread candidate; no model call made)")
        )

    return JobHandlerResult(write_selection, describe_after_commit)


def handle_compare_reviews_job(app: AppContext, claimed_job: ClaimedJob) -> JobHandlerResult:
    """Compare two saved reviews on the same question; store the comparison once, then write its note."""
    prepared = prepare_comparison(
        app.connection,
        app.load_active_topics(pause_expired=True),
        ComparisonJobInput.from_payload(claimed_job.input_payload),
    )
    if prepared.role_input is None:
        return JobHandlerResult(
            lambda connection: None,
            f"comparison {prepared.job_input.comparison_key} not made: "
            f"{prepared.reason_without_model_call}; no model call made",
        )
    role_result = run_role_with_one_repair(
        role_definition=COMPARISON_ROLE,
        role_input=prepared.role_input,
        model_call_settings=app.model_call_settings,
        model_registry=app.model_registry,
        connection=app.connection,
        job_id=claimed_job.job_id,
    )
    written: list[tuple[str, bool]] = []

    def store_comparison(connection: sqlite3.Connection) -> None:
        written.append(write_comparison(connection, prepared, role_result))

    def write_comparison_note() -> None:
        write_comparison_note_if_missing(
            app.connection, app.config.comparison_notes_dir, written[0][0], banner=app.config.display.banner
        )

    return JobHandlerResult(
        store_comparison,
        f"comparison of reviews {prepared.job_input.review_id_a} and "
        f"{prepared.job_input.review_id_b} "
        f"({role_result.validated_output['conditions_comparability']})",
        after_commit=write_comparison_note,
    )


def handle_reassess_topic_job(app: AppContext, claimed_job: ClaimedJob) -> JobHandlerResult:
    """Re-assess one saved review against one new or changed topic: the topic assessor alone, no new reading."""
    job_input = ReassessmentJobInput.from_payload(claimed_job.input_payload)
    try:
        prepared = reassess_saved_reading(
            app,
            app.load_active_topics(pause_expired=True),
            job_input,
            reading_settings=app.config.reading,
            screening_settings=app.config.screening,
            job_id=claimed_job.job_id,
        )
    except LookupError as missing_record:
        raise SourceInputError(f"job {claimed_job.job_id}: {missing_record}") from None
    if prepared.reason_without_model_call:
        return JobHandlerResult(
            lambda connection: None,
            f"re-assessment of review {job_input.review_id} for topic {prepared.topic_key} not made: "
            f"{prepared.reason_without_model_call}; no model call made",
        )
    best_score = max(assessment.scored.reading_priority_score for assessment in prepared.assessments)

    def write_reassessment(connection: sqlite3.Connection) -> None:
        store_reassessment(connection, prepared)

    return JobHandlerResult(
        write_reassessment,
        f"review {job_input.review_id} re-assessed for topic {prepared.topic_key} (reading priority {best_score}/100)",
    )


def handle_suggest_phrases_job(app: AppContext, claimed_job: ClaimedJob) -> JobHandlerResult:
    """Propose new public phrases for one topic from its best-rated readings; nothing is sent to a provider."""
    discovery_settings = app.config.discovery
    prepared = prepare_phrase_suggestion(
        app.connection,
        app.load_active_topics(pause_expired=True),
        PhraseSuggestionJobInput.from_payload(claimed_job.input_payload),
        discovery_settings,
    )
    if prepared.role_input is None:
        return JobHandlerResult(
            lambda connection: None,
            f"phrase suggestions for topic {prepared.topic_key} not made: {prepared.reason_without_model_call}; "
            "no model call made",
        )
    role_result = run_role_with_one_repair(
        role_definition=PHRASE_SUGGESTER_ROLE,
        role_input=prepared.role_input,
        model_call_settings=app.model_call_settings,
        model_registry=app.model_registry,
        connection=app.connection,
        job_id=claimed_job.job_id,
    )
    stored: list[StoredSuggestions] = []

    def write_suggestions(connection: sqlite3.Connection) -> None:
        stored.append(store_phrase_suggestions(connection, prepared, role_result.validated_output, discovery_settings))

    def describe_after_commit() -> str:
        return stored[0].describe(prepared.topic_key) if stored else f"topic {prepared.topic_key}: not written"

    return JobHandlerResult(write_suggestions, describe_after_commit)


JOB_HANDLERS_BY_KIND: dict[str, JobHandler] = {
    REVIEW_PAPER_JOB_KIND: handle_review_paper_job,
    SELECT_REFERENCES_JOB_KIND: handle_select_references_job,
    COMPARE_REVIEWS_JOB_KIND: handle_compare_reviews_job,
    REASSESS_TOPIC_JOB_KIND: handle_reassess_topic_job,
    SUGGEST_PHRASES_JOB_KIND: handle_suggest_phrases_job,
    ABSTRACT_TRIAGE_JOB_KIND: handle_abstract_triage_job,
}
