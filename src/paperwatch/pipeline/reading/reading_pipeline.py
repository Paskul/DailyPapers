"""Run one evidence-backed reading of a packet. Called by the worker OUTSIDE any write transaction;
the worker commits the result together with `job done` under its lease check.

    1. section notes   only when the plan has several reading sections: one section_reader call per section, each
                       saved at once (stage_results.py), so a retry continues with the missing sections; up to the
                       section reader model's inference slots run at once, and the notes keep section order
    2. synthesis       one reviewer call over the passages (single section) or over the section notes; also saved
    3. assessment      one topic_assessor call over the validated review and every assessable topic with its
                       comparison anchors; the 0-100 score is computed here, not by the model
Every model answer is validated (schema, passage ids, excerpts, numbers) and gets bounded repair attempts (the model's `repair_attempts`).
A topic list with no assessable topic skips step 3 (the reading is still saved).
"""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing
from dataclasses import dataclass
from typing import Any

from paperwatch.config import ReadingSettings, ScreeningSettings
from paperwatch.core.batch_wait import JobWaitsForBatch
from paperwatch.core.errors import ModelOutputInvalid
from paperwatch.core.reading_priority import RELATIVE_VALUE, ScoredTopicAssessment, score_topic_assessment
from paperwatch.core.topic_records import ActiveTopic
from paperwatch.models.registry import ModelRegistry
from paperwatch.pipeline.model_work_context import ModelWorkContext
from paperwatch.pipeline.reading.comparison_anchors import TopicAnchors, assessable_topic_profiles, build_topic_anchors
from paperwatch.pipeline.reading.reading_plan import COVERAGE_ABSTRACT_ONLY
from paperwatch.pipeline.reading.review_packet import ReviewPacket
from paperwatch.roles.base import (
    ModelCallSettings,
    RoleDefinition,
    RoleInput,
    estimate_prompt_tokens,
    parse_and_validate_role_output,
    run_role_with_repairs,
)
from paperwatch.roles.reviewer import (
    READING_MODE_PASSAGES,
    READING_MODE_SECTION_NOTES,
    REVIEWER_ROLE,
    collect_cited_passage_ids,
    summarize_review_for_assessment,
)
from paperwatch.roles.section_reader import SECTION_READER_ROLE
from paperwatch.roles.topic_assessor import TOPIC_ASSESSOR_ROLE
from paperwatch.storage.activity_log import recorded_activity
from paperwatch.storage.batch_requests import first_batch_request_created_at
from paperwatch.storage.database import connect_database, database_file_of
from paperwatch.storage.reading_queue import select_edition_to_read
from paperwatch.storage.reading_stage_results import (
    SYNTHESIS_STAGE_KEY,
    ReadingStageIdentity,
    SavedStageResult,
    load_saved_stage_results,
    save_stage_result,
)
from paperwatch.topics.research_profile import build_research_profiles

NOTE_FIELDS_DROPPED_FIRST_WHEN_TOO_LONG = ("reviewer_inferences", "ambiguous_passages", "parser_problems")


@dataclass(frozen=True)
class CompletedTopicAssessment:
    topic_id: str
    model_assessment: dict[str, Any]  # validated: ratings with explanations, rationale, matched/compared ids
    scored: ScoredTopicAssessment
    topic_profile_sha256: str
    topic_relevance_sha256: str

    def to_record(self) -> dict[str, Any]:
        return {**self.model_assessment, "scoring": self.scored.to_record()}


@dataclass(frozen=True)
class CompletedReading:
    packet: ReviewPacket
    review_content: dict[str, Any]
    reviewer_prompt_version: str
    model_identity: str
    backend_build: str
    reading_record: dict[str, Any]
    topic_assessments: list[CompletedTopicAssessment]
    topic_assessor_prompt_version: str

    @property
    def cited_passage_ids(self) -> list[str]:
        return collect_cited_passage_ids(self.review_content)


def read_paper(
    app: ModelWorkContext,
    packet: ReviewPacket,
    *,
    topics: tuple[ActiveTopic, ...],
    reading_settings: ReadingSettings,
    screening_settings: ScreeningSettings,
    job_id: str | None,
    stage_connection: sqlite3.Connection | None = None,
) -> CompletedReading:
    """Read the packet's paper and assess it against `topics`. The reading and screening settings choose the
    comparison anchors the topic assessment sees. `stage_connection` is the database that keeps the finished stages
    (default: `app.connection`); a comparison of readings gives a temporary copy (app/reading_evaluation.py)."""
    stage_identity = ReadingStageIdentity(packet.paper_id, packet.review_input_key, packet.reading_plan.plan_sha256)
    stage_connection = app.connection if stage_connection is None else stage_connection
    section_notes: list[dict[str, Any]] = []
    if not packet.reading_plan.is_single_pass:
        section_notes = _read_sections(app, packet, stage_identity, job_id, stage_connection)
    synthesis = _run_or_load_stage(
        app,
        stage_identity,
        SYNTHESIS_STAGE_KEY,
        REVIEWER_ROLE,
        _build_reviewer_input(app, packet, section_notes),
        job_id,
        stage_detail={"stage": "synthesis", "section_notes": len(section_notes), "coverage": packet.coverage},
        stage_connection=stage_connection,
    )
    review_content = synthesis.validated_output
    topic_assessments = assess_reading_against_topics(
        app,
        paper_id=packet.paper_id,
        paper_summary={
            "title": packet.orientation["title"],
            "first_published_date": packet.orientation["first_published_date"],
            "coverage": packet.coverage,
        },
        review_content=review_content,
        job_id=job_id,
        topics=topics,
        reading_settings=reading_settings,
        screening_settings=screening_settings,
    )
    return CompletedReading(
        packet=packet,
        review_content=review_content,
        reviewer_prompt_version=synthesis.prompt_version,
        model_identity=synthesis.model_identity,
        backend_build=synthesis.backend_build,
        reading_record=_build_reading_record(packet, section_notes, review_content),
        topic_assessments=topic_assessments,
        topic_assessor_prompt_version=TOPIC_ASSESSOR_ROLE.prompt_version,
    )


# --------------------------------------------------------------------------------------------------------------------
# Steps 1 and 2: section notes, synthesis
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _SectionThreadContext:
    """What one section reader call in its own thread needs: the shared settings and models, its own connection."""

    model_call_settings: ModelCallSettings
    connection: sqlite3.Connection
    model_registry: ModelRegistry


def _read_sections(
    app: ModelWorkContext,
    packet: ReviewPacket,
    stage_identity: ReadingStageIdentity,
    job_id: str | None,
    stage_connection: sqlite3.Connection,
) -> list[dict[str, Any]]:
    """The notes of every reading section, in section order. Sections do not depend on each other, so up to the
    section reader model's inference slots run at the same time (a local model: one after another); each result
    is saved as it arrives, and the notes are put in section order, so the synthesis sees exactly what a
    sequential reading would give it."""
    sections_to_read = packet.reading_plan.sections_to_read
    section_reader_slots = (
        app.model_registry.model_for_role(SECTION_READER_ROLE.role_name).backend.capabilities().max_concurrent_requests
    )
    parallel_section_count = min(section_reader_slots, len(sections_to_read))
    if parallel_section_count <= 1:
        section_notes: list[dict[str, Any]] = []
        waiting_sections: list[JobWaitsForBatch] = []
        for position in range(1, len(sections_to_read) + 1):
            try:
                section_notes.append(_read_one_section(app, packet, stage_identity, job_id, position, stage_connection))
            except JobWaitsForBatch as batch_wait:  # record every section's request, so they share one batch
                waiting_sections.append(batch_wait)
        if waiting_sections:
            raise JobWaitsForBatch.combining(waiting_sections)
        return section_notes

    database_file, stage_database_file = database_file_of(app.connection), database_file_of(stage_connection)

    def read_section_in_own_thread(position: int) -> dict[str, Any]:
        with (
            closing(connect_database(database_file)) as thread_connection,
            closing(connect_database(stage_database_file)) as thread_stage_connection,
        ):
            thread_context = _SectionThreadContext(app.model_call_settings, thread_connection, app.model_registry)
            return _read_one_section(thread_context, packet, stage_identity, job_id, position, thread_stage_connection)

    with ThreadPoolExecutor(max_workers=parallel_section_count, thread_name_prefix="section-reader") as executor:
        section_futures = [
            executor.submit(read_section_in_own_thread, position) for position in range(1, len(sections_to_read) + 1)
        ]
        wait(section_futures)  # every started call ends (and saves its result) before a failure is raised
    waiting_sections = [
        section_failure
        for section_future in section_futures
        if isinstance(section_failure := section_future.exception(), JobWaitsForBatch)
    ]
    if waiting_sections and len(waiting_sections) == sum(1 for future in section_futures if future.exception()):
        raise JobWaitsForBatch.combining(waiting_sections)
    return [section_future.result() for section_future in section_futures]  # the first failure in section order


def _read_one_section(
    app: ModelWorkContext,
    packet: ReviewPacket,
    stage_identity: ReadingStageIdentity,
    job_id: str | None,
    position: int,
    stage_connection: sqlite3.Connection,
) -> dict[str, Any]:
    sections_to_read = packet.reading_plan.sections_to_read
    reading_section = sections_to_read[position - 1]
    section_input = {
        "paper": packet.orientation,
        "reading_section": {
            "section_number": reading_section.section_number,
            "section_count": len(packet.reading_plan.all_sections),
            "section_titles": list(reading_section.section_titles),
        },
        "passages": [passage.as_model_input() for passage in reading_section.passages],
    }
    stage_result = _run_or_load_stage(
        app,
        stage_identity,
        reading_section.stage_key,
        SECTION_READER_ROLE,
        section_input,
        job_id,
        stage_detail={
            "stage": "section",
            "position": position,
            "sections_to_read": len(sections_to_read),
            "section_number": reading_section.section_number,
            "section_count": len(packet.reading_plan.all_sections),
        },
        stage_connection=stage_connection,
    )
    return {
        "section_number": reading_section.section_number,
        "section_titles": list(reading_section.section_titles),
        "notes": stage_result.validated_output,
    }


def _run_or_load_stage(
    app: ModelWorkContext,
    stage_identity: ReadingStageIdentity,
    stage_key: str,
    role_definition: RoleDefinition,
    role_input: RoleInput,
    job_id: str | None,
    stage_detail: dict[str, Any] | None = None,
    stage_connection: sqlite3.Connection | None = None,
) -> SavedStageResult:
    """A saved result (an earlier attempt finished this stage) is reused without a model call or activity row. A result
    of a reusable earlier prompt version is used only if it passes the role's current checks on this input."""
    stage_connection = app.connection if stage_connection is None else stage_connection
    for saved_result in load_saved_stage_results(
        stage_connection,
        stage_identity,
        stage_key,
        (role_definition.prompt_version, *role_definition.reusable_earlier_prompt_versions),
    ):
        if saved_result.prompt_version == role_definition.prompt_version or _passes_current_checks(
            role_definition, saved_result, role_input
        ):
            return saved_result
    with recorded_activity(app.connection, "reading_stage", stage_detail or {"stage": stage_key}):
        role_result = run_role_with_repairs(
            role_definition=role_definition,
            role_input=role_input,
            model_call_settings=app.model_call_settings,
            model_registry=app.model_registry,
            connection=app.connection,
            job_id=job_id,
        )
    stage_result = SavedStageResult(
        role_result.validated_output,
        role_result.model_response.model_identity,
        role_result.model_response.backend_build,
        role_result.prompt_version,
    )
    save_stage_result(stage_connection, stage_identity, stage_key, role_result.role_name, stage_result, job_id)
    return stage_result


def _passes_current_checks(
    role_definition: RoleDefinition, saved_result: SavedStageResult, role_input: RoleInput
) -> bool:
    try:
        parse_and_validate_role_output(role_definition, json.dumps(saved_result.validated_output), role_input)
    except ModelOutputInvalid:
        return False
    return True


def _build_reviewer_input(
    app: ModelWorkContext, packet: ReviewPacket, section_notes: list[dict[str, Any]]
) -> dict[str, Any]:
    reviewer_input: dict[str, Any] = {
        "paper": packet.orientation,
        "coverage": packet.coverage,
        "citable_passages": packet.citable_passage_texts(),
    }
    if packet.reading_plan.is_single_pass:
        reviewer_input["reading_mode"] = READING_MODE_PASSAGES
        reviewer_input["passages"] = [
            passage.as_model_input() for passage in packet.reading_plan.sections_to_read[0].passages
        ]
        return reviewer_input
    reviewer_input["reading_mode"] = READING_MODE_SECTION_NOTES
    reviewer_input["section_notes"] = _fit_section_notes_into_context(app, packet, section_notes)
    return reviewer_input


def _fit_section_notes_into_context(
    app: ModelWorkContext, packet: ReviewPacket, section_notes: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Section notes are bounded per section, but ten of them can still crowd out the reviewer's reasoning. Drop the
    secondary note fields first; the findings (which carry the evidence) are kept whole whenever possible."""
    available_tokens = (
        app.model_registry.model_for_role(REVIEWER_ROLE.role_name).backend.capabilities().context_window_tokens
        - app.model_call_settings.limits_for_role(REVIEWER_ROLE.role_name).max_output_tokens
    )

    def fits(candidate_notes: list[dict[str, Any]]) -> bool:
        rendered_size = json.dumps(
            {"paper": packet.orientation, "section_notes": candidate_notes}, ensure_ascii=False, indent=1
        )
        return estimate_prompt_tokens(REVIEWER_ROLE.system_prompt, rendered_size) <= available_tokens

    if fits(section_notes):
        return section_notes
    compact_notes = [
        {
            **entry,
            "notes": {
                field_name: value
                for field_name, value in entry["notes"].items()
                if field_name not in NOTE_FIELDS_DROPPED_FIRST_WHEN_TOO_LONG
            },
        }
        for entry in section_notes
    ]
    return compact_notes  # if even these do not fit, run_role_once refuses the call with a clear reason


# --------------------------------------------------------------------------------------------------------------------
# Step 3: topic assessment
# --------------------------------------------------------------------------------------------------------------------


def assess_reading_against_topics(
    app: ModelWorkContext,
    *,
    paper_id: str,
    paper_summary: dict[str, Any],
    review_content: dict[str, Any],
    job_id: str | None,
    topics: tuple[ActiveTopic, ...],
    reading_settings: ReadingSettings,
    screening_settings: ScreeningSettings,
) -> list[CompletedTopicAssessment]:
    """One topic_assessor call over a validated reading and every assessable topic of `topics`. `paper_summary` holds
    the title, first_published_date and coverage. Used by a new reading and by the re-assessment of a saved one."""
    profiles = assessable_topic_profiles(build_research_profiles(app.connection, topics))
    if not profiles:
        return []
    # Anchors are found by the text screening embedded: the preferred edition's title and abstract.
    screened_edition_row = select_edition_to_read(app.connection, paper_id)
    if screened_edition_row is None:
        raise LookupError(f"paper {paper_id} has no edition")
    # A job that waited for a batch compares only with reviews from before its first batch request, so the call it
    # builds again after the wait is the same request (other readings finish meanwhile) and finds its answer.
    topic_anchors = build_topic_anchors(
        app.connection,
        reading_settings,
        screening_settings,
        paper_id=paper_id,
        paper_title=screened_edition_row.title,
        paper_abstract=screened_edition_row.abstract,
        profiles=profiles,
        reviews_as_of=None if job_id is None else first_batch_request_created_at(app.connection, job_id),
    )
    assessor_input = {
        "paper": {
            "title": paper_summary["title"],
            "first_published_date": paper_summary["first_published_date"],
            "coverage": paper_summary["coverage"],
        },
        "reading": summarize_review_for_assessment(review_content),
        "topics": [anchors.as_model_input() for anchors in topic_anchors],
    }
    with recorded_activity(
        app.connection, "reading_stage", {"stage": "topic_assessment", "topic_count": len(topic_anchors)}
    ):
        role_result = run_role_with_repairs(
            role_definition=TOPIC_ASSESSOR_ROLE,
            role_input=assessor_input,
            model_call_settings=app.model_call_settings,
            model_registry=app.model_registry,
            connection=app.connection,
            job_id=job_id,
        )
    anchors_by_topic_id: dict[str, TopicAnchors] = {anchors.topic_id: anchors for anchors in topic_anchors}
    profile_hash_by_topic_id = {profile.topic_id: profile.compute_profile_sha256() for profile in profiles}
    relevance_by_topic_id = {profile.topic_id: profile.topic.relevance_sha256 for profile in profiles}
    completed_assessments = []
    for model_assessment in role_result.validated_output["topic_assessments"]:
        topic_id = model_assessment["topic_id"]
        proposed_ratings = {name: rating["rating"] for name, rating in model_assessment["ratings"].items()}
        proposed_ratings.setdefault(RELATIVE_VALUE.dimension_name, 0)  # ignored when comparison is unavailable
        completed_assessments.append(
            CompletedTopicAssessment(
                topic_id=topic_id,
                model_assessment=model_assessment,
                scored=score_topic_assessment(
                    topic_id,
                    proposed_ratings,
                    comparison_available=anchors_by_topic_id[topic_id].comparison_available,
                    is_abstract_only=paper_summary["coverage"] == COVERAGE_ABSTRACT_ONLY,
                ),
                topic_profile_sha256=profile_hash_by_topic_id[topic_id],
                topic_relevance_sha256=relevance_by_topic_id[topic_id],
            )
        )
    return sorted(completed_assessments, key=lambda assessment: assessment.topic_id)


# --------------------------------------------------------------------------------------------------------------------
# What the review records about its own reading
# --------------------------------------------------------------------------------------------------------------------


def _build_reading_record(
    packet: ReviewPacket, section_notes: list[dict[str, Any]], review_content: dict[str, Any]
) -> dict[str, Any]:
    reported_parser_problems = {
        (problem["passage_id"], problem["problem"])
        for entry in section_notes
        for problem in entry["notes"].get("parser_problems", [])
    }
    reported_parser_problems |= {
        (problem["passage_id"], problem["problem"]) for problem in review_content["parser_problems"]
    }
    reading_record: dict[str, Any] = {
        "text_kind": packet.reading_input.text_kind,
        "edition_id": packet.edition_id,
        "passage_count": len(packet.passages),
        "reading_mode": READING_MODE_PASSAGES if packet.reading_plan.is_single_pass else READING_MODE_SECTION_NOTES,
        **packet.reading_plan.to_record(),
        "parser_problems_reported_by_reviewer": [
            {"passage_id": passage_id, "problem": problem} for passage_id, problem in sorted(reported_parser_problems)
        ],
    }
    if packet.parser_recovery is not None:
        reading_record["parser_recovery"] = packet.parser_recovery.to_record()
    return reading_record
