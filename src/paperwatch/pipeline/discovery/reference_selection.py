"""From fetched references to class-3 readings.

    collector  queue_reference_selection_jobs: one `select_references` job per reviewed parent whose references were
               fetched and which has at least one candidate. Also admit_waiting_reference_selections, so choices the
               daily limit held back are admitted on a later day.
    worker     prepare_reference_selection builds the research role's input (parent review, its topics, candidates
               with citation contexts, unused branches); write_reference_selection_outcome stores the validated
               decision, admits the choices, and records the chosen gap branch, all in the job's finish transaction.
Admission rules for each choice (enforced here, never by the model):
  * hop depth = parent's depth + 1; above references.max_citation_hops it is skipped;
  * already reviewed, already queued or promoted, withdrawn, or an active seed: skipped (ends cycles, no rereads);
  * at most references.daily_reference_readings admissions per day, counted from the table, so the cap holds
    across restarts; a choice over the cap waits ('waiting_daily_cap') and is admitted on a later day, most important
    first;
  * an admitted choice records a 'reference' promotion and queues the reading in class 3, ordered by importance then
    topic score, held for references.reference_reading_hold_minutes so `collect` can fetch its full text first.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from paperwatch.config import CollectionSettings, ReferenceSettings
from paperwatch.core.clock import day_start_timestamp_at, format_utc_timestamp
from paperwatch.core.plurals import count_noun
from paperwatch.core.topic_records import ActiveTopic
from paperwatch.pipeline.discovery.citation_hops import citation_hop_depth_of_paper, describe_followable_review
from paperwatch.pipeline.discovery.reference_candidates import ReferenceCandidate, list_reference_candidates
from paperwatch.pipeline.discovery.research_branches import ResearchBranch, offer_unused_branches, record_branch_request
from paperwatch.pipeline.fulltext.paper_text import ExtractedTextSettings
from paperwatch.roles.base import RoleRunResult
from paperwatch.roles.research import RESEARCH_ROLE_NAME
from paperwatch.roles.reviewer import summarize_review_for_assessment
from paperwatch.storage.catalog import is_paper_withdrawn
from paperwatch.storage.discovery_references import (
    ReferenceSelectionRecord,
    ReferenceSelectionRunRecord,
    WaitingReferenceSelection,
    count_reference_admissions_since,
    has_reading_job_in_progress,
    is_paper_promoted,
    is_paper_reviewed,
    list_fetched_parents_without_selection,
    list_waiting_reference_selections,
    load_best_topic_score,
    load_parent_review_for_selection,
    record_reference_selection_run,
    record_waiting_reference_selection,
    settle_reference_selection,
)
from paperwatch.storage.dispatch_order import (
    dispatch_order_for_important_reference,
    dispatch_order_for_reference_selection,
)
from paperwatch.storage.jobs import enqueue_job_if_absent
from paperwatch.storage.promotions import record_reference_promotion_and_queue_reading
from paperwatch.storage.reviews import load_latest_topic_assessments

SELECT_REFERENCES_JOB_KIND = "select_references"
ADMISSION_ADMITTED = "admitted"
ADMISSION_SKIPPED = "skipped"
MAXIMUM_STORED_EXPLANATION_CHARACTERS = 1200


def build_select_references_job_key(parent_review_id: str) -> str:
    return f"{SELECT_REFERENCES_JOB_KIND}:{parent_review_id}"


@dataclass(frozen=True)
class ReferenceSelectionJobInput:
    parent_review_id: str
    parent_paper_id: str

    def to_payload(self) -> dict[str, str]:
        return {"parent_review_id": self.parent_review_id, "parent_paper_id": self.parent_paper_id}

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> ReferenceSelectionJobInput:
        return cls(parent_review_id=payload["parent_review_id"], parent_paper_id=payload["parent_paper_id"])


# --------------------------------------------------------------------------------------------------------------------
# Collector: queue the research role's jobs
# --------------------------------------------------------------------------------------------------------------------


def queue_reference_selection_jobs(
    connection: sqlite3.Connection,
    reference_settings: ReferenceSettings,
    *,
    max_attempts_per_job: int,
    active_seed_paper_ids: frozenset[str],
) -> int:
    """One job per parent review whose references were fetched, still qualifies, has a candidate, and was not
    decided yet. Call inside a write transaction. Returns how many jobs were added."""
    if not reference_settings.follow_references:
        return 0
    queued_count = 0
    for fetched_parent in list_fetched_parents_without_selection(connection):
        parent = describe_followable_review(
            connection, reference_settings, fetched_parent.citing_paper_id, fetched_parent.parent_review_id
        )
        if parent is None or not list_reference_candidates(
            connection,
            parent.paper_id,
            active_seed_paper_ids=active_seed_paper_ids,
            limit=1,
            citation_context_text=None,
        ):
            continue
        queued_count += enqueue_job_if_absent(
            connection,
            job_key=build_select_references_job_key(parent.review_id),
            kind=SELECT_REFERENCES_JOB_KIND,
            paper_id=None,
            input_version=parent.review_id,
            input_payload=ReferenceSelectionJobInput(parent.review_id, parent.paper_id).to_payload(),
            dispatch_order=dispatch_order_for_reference_selection(parent.best_reading_priority / 100.0),
            max_attempts=max_attempts_per_job,
        )
    return queued_count


# --------------------------------------------------------------------------------------------------------------------
# Worker: the research role's input
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PreparedReferenceSelection:
    job_input: ReferenceSelectionJobInput
    parent_hop_depth: int
    candidates: list[ReferenceCandidate]
    branches: list[ResearchBranch]
    role_input: dict[str, Any]


def prepare_reference_selection(
    connection: sqlite3.Connection,
    job_input: ReferenceSelectionJobInput,
    *,
    reference_settings: ReferenceSettings,
    topics: tuple[ActiveTopic, ...],
    collection_settings: CollectionSettings,
    citation_context_text: ExtractedTextSettings,
    active_seed_paper_ids: frozenset[str],
    moment: datetime,
    report_timezone: ZoneInfo,
) -> PreparedReferenceSelection:
    """The research role's input: the parent review, the topics it addresses, the cited works with their citation
    contexts (read from the parent's extracted text), and the unused historical windows offered as gap searches."""
    parent_review = load_parent_review_for_selection(connection, job_input.parent_review_id, job_input.parent_paper_id)
    if parent_review is None:
        raise LookupError(f"review {job_input.parent_review_id} of paper {job_input.parent_paper_id} does not exist")
    addressed_topic_ids = [
        assessment.topic_id
        for assessment in load_latest_topic_assessments(connection, job_input.parent_review_id)
        if assessment.question_fit >= reference_settings.minimum_parent_question_fit
    ]
    topic_by_id = {topic.topic_id: topic for topic in topics}
    addressed_topic_ids = [topic_id for topic_id in addressed_topic_ids if topic_id in topic_by_id]
    candidates = list_reference_candidates(
        connection,
        job_input.parent_paper_id,
        active_seed_paper_ids=active_seed_paper_ids,
        limit=reference_settings.candidates_offered_per_selection,
        citation_context_text=citation_context_text,
    )
    branches = offer_unused_branches(
        connection, topics, collection_settings, reference_settings, addressed_topic_ids, moment, report_timezone
    )
    review_content = json.loads(parent_review.review_json)
    role_input = {
        "parent": {
            "review_id": parent_review.review_id,
            "title": parent_review.paper_title,
            "year": (parent_review.paper_first_published_date or "")[:4] or None,
            "coverage": parent_review.coverage,
            **summarize_review_for_assessment(review_content),
        },
        "topics": [
            {"topic_id": topic_id, "question": topic_by_id[topic_id].question_for_models}
            for topic_id in addressed_topic_ids
        ],
        "candidates": [candidate.as_model_input() for candidate in candidates],
        "branches": [branch.as_model_input() for branch in branches],
        "maximum_selections": reference_settings.references_per_paper,
    }
    return PreparedReferenceSelection(
        job_input, citation_hop_depth_of_paper(connection, job_input.parent_paper_id), candidates, branches, role_input
    )


# --------------------------------------------------------------------------------------------------------------------
# Worker: store the decision and admit the choices (inside the job's finish transaction)
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class SelectionWriteSummary:
    admitted: int = 0
    waiting: int = 0
    skipped: int = 0
    branch_recorded: bool = False

    def describe(self) -> str:
        return (
            f"{count_noun(self.admitted, 'reference reading')} admitted, {self.waiting} waiting for the daily limit, "
            f"{self.skipped} skipped" + ("; one gap search requested" if self.branch_recorded else "")
        )


def write_reference_selection_outcome(
    connection: sqlite3.Connection,
    reference_settings: ReferenceSettings,
    prepared: PreparedReferenceSelection,
    role_result: RoleRunResult | None,
    *,
    max_attempts_per_job: int,
    job_id: str,
    active_seed_paper_ids: frozenset[str],
    moment: datetime,
    report_timezone: ZoneInfo,
) -> SelectionWriteSummary:
    """`role_result` is None when there was nothing to choose from (no model call was made)."""
    job_input = prepared.job_input
    research_output = role_result.validated_output if role_result else {}
    record_reference_selection_run(
        connection,
        ReferenceSelectionRunRecord(
            parent_review_id=job_input.parent_review_id,
            parent_paper_id=job_input.parent_paper_id,
            job_id=job_id,
            offered_candidate_count=len(prepared.candidates),
            offered_branch_count=len(prepared.branches),
            research_output_json=json.dumps(research_output, ensure_ascii=False),
            role_name=RESEARCH_ROLE_NAME if role_result else None,
            prompt_version=role_result.prompt_version if role_result else None,
            model_identity=role_result.model_response.model_identity if role_result else None,
            backend_build=role_result.model_response.backend_build if role_result else None,
        ),
    )
    summary = SelectionWriteSummary()
    child_hop_depth = prepared.parent_hop_depth + 1
    for selection in only_offered_choices(research_output, prepared)[0][: reference_settings.references_per_paper]:
        record_waiting_reference_selection(
            connection,
            ReferenceSelectionRecord(
                parent_review_id=job_input.parent_review_id,
                cited_paper_id=selection["candidate_id"],
                parent_paper_id=job_input.parent_paper_id,
                citation_hop_depth=child_hop_depth,
                role_in_parent=selection["role_in_parent"],
                importance=selection["importance"],
                explanation=selection["explanation"][:MAXIMUM_STORED_EXPLANATION_CHARACTERS],
                selected_at=format_utc_timestamp(moment),
            ),
        )
    admission_counts = admit_waiting_reference_selections(
        connection,
        reference_settings,
        max_attempts_per_job=max_attempts_per_job,
        active_seed_paper_ids=active_seed_paper_ids,
        moment=moment,
        report_timezone=report_timezone,
        only_parent_review_id=job_input.parent_review_id,
    )
    summary.admitted, summary.waiting, summary.skipped = admission_counts
    branch_by_id = {branch.branch_id: branch for branch in prepared.branches}
    for gap in only_offered_choices(research_output, prepared)[1][:1]:
        summary.branch_recorded = record_branch_request(
            connection,
            branch_by_id[gap["branch_id"]],
            parent_review_id=job_input.parent_review_id,
            gap_statement=f"{gap['gap']} — {gap['explanation']}",
        )
    return summary


def only_offered_choices(
    research_output: dict[str, Any], prepared: PreparedReferenceSelection
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(selections, gaps) whose ids the host itself offered in this job, each id at most once.

    The role's own check (roles/research.py) already rejects any other id before this point. This repeats it where
    the choice is persisted (defence in depth): even if validation were skipped or changed, a model
    answer can only ever name a catalog paper the parent cites, or an unused branch of an approved search plan."""
    offered_candidate_ids = {candidate.paper_id for candidate in prepared.candidates}
    offered_branch_ids = {branch.branch_id for branch in prepared.branches}
    chosen_candidate_ids: set[str] = set()
    selections = []
    for selection in research_output.get("selected_references", []) or []:
        candidate_id = selection.get("candidate_id") if isinstance(selection, dict) else None
        if candidate_id in offered_candidate_ids and candidate_id not in chosen_candidate_ids:
            chosen_candidate_ids.add(candidate_id)
            selections.append(selection)
    gaps = [
        gap
        for gap in research_output.get("search_gap", []) or []
        if isinstance(gap, dict) and gap.get("branch_id") in offered_branch_ids
    ]
    return selections, gaps


def count_reference_admissions_today(
    connection: sqlite3.Connection, moment: datetime, report_timezone: ZoneInfo
) -> int:
    return count_reference_admissions_since(connection, day_start_timestamp_at(moment, report_timezone))


def admit_waiting_reference_selections(
    connection: sqlite3.Connection,
    reference_settings: ReferenceSettings,
    *,
    max_attempts_per_job: int,
    active_seed_paper_ids: frozenset[str],
    moment: datetime,
    report_timezone: ZoneInfo,
    only_parent_review_id: str | None = None,
) -> tuple[int, int, int]:
    """Admit waiting choices within today's limit, most important first. Call inside a write transaction.
    Returns (admitted, still waiting, skipped) among the rows considered."""
    waiting_selections = list_waiting_reference_selections(connection, only_parent_review_id)
    admitted_today = count_reference_admissions_today(connection, moment, report_timezone)
    admitted = waiting = skipped = 0
    for selection_row in waiting_selections:
        skip_reason = _reason_to_skip(connection, reference_settings, selection_row, active_seed_paper_ids)
        if skip_reason is not None:
            _settle_selection(connection, selection_row, ADMISSION_SKIPPED, skip_reason, None)
            skipped += 1
            continue
        if admitted_today >= reference_settings.daily_reference_readings:
            waiting += 1
            continue
        if _queue_reference_reading(connection, reference_settings, max_attempts_per_job, selection_row, moment):
            _settle_selection(connection, selection_row, ADMISSION_ADMITTED, None, format_utc_timestamp(moment))
            admitted_today += 1
            admitted += 1
        else:
            _settle_selection(connection, selection_row, ADMISSION_SKIPPED, "no edition to read", None)
            skipped += 1
    return admitted, waiting, skipped


def _reason_to_skip(
    connection: sqlite3.Connection,
    reference_settings: ReferenceSettings,
    selection_row: WaitingReferenceSelection,
    active_seed_paper_ids: frozenset[str],
) -> str | None:
    cited_paper_id = selection_row.cited_paper_id
    if selection_row.citation_hop_depth > reference_settings.max_citation_hops:
        return "beyond the citation hop limit"
    if cited_paper_id in active_seed_paper_ids:
        return "already in your seed library"
    if is_paper_withdrawn(connection, cited_paper_id):
        return "withdrawn or retracted"
    if is_paper_reviewed(connection, cited_paper_id):
        return "already reviewed"
    if has_reading_job_in_progress(connection, cited_paper_id) or is_paper_promoted(connection, cited_paper_id):
        return "already queued or chosen for a reading"
    return None


def _queue_reference_reading(
    connection: sqlite3.Connection,
    reference_settings: ReferenceSettings,
    max_attempts_per_job: int,
    selection_row: WaitingReferenceSelection,
    moment: datetime,
) -> bool:
    best_score = load_best_topic_score(connection, selection_row.cited_paper_id)
    topic_score = best_score.unnormalized_score if best_score else None
    hold_minutes = reference_settings.reference_reading_hold_minutes
    return record_reference_promotion_and_queue_reading(
        connection,
        selection_row.cited_paper_id,
        best_topic_id=best_score.topic_id if best_score else None,
        topic_score=topic_score,
        dispatch_order=dispatch_order_for_important_reference(float(selection_row.importance), topic_score or 0.0),
        max_attempts=max_attempts_per_job,
        hold_until=moment + timedelta(minutes=hold_minutes) if hold_minutes > 0 else None,
        moment=moment,
    )


def _settle_selection(
    connection: sqlite3.Connection,
    selection_row: WaitingReferenceSelection,
    admission_status: str,
    skip_reason: str | None,
    admitted_at: str | None,
) -> None:
    settle_reference_selection(
        connection,
        selection_row.parent_review_id,
        selection_row.cited_paper_id,
        admission_status=admission_status,
        skip_reason=skip_reason,
        admitted_at=admitted_at,
    )
