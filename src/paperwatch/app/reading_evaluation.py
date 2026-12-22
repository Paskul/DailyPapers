"""Read papers both ways, the whole text in one call and section by section, so that a person can judge the two.

It takes papers this home has read in full, whose text fits one call of the reviewer's model but not one reading
section, and reads them through the worker's own code (paperwatch.pipeline.reading.reading_pipeline). The stored
reading is used for the way it was made when a new one could only repeat it. The result is a Markdown file
(paperwatch.pipeline.evaluation.reading_comparison).

What a comparison changes in the home:
  * No review, score, job or report. Papers are read from a temporary copy of the database, which also keeps the finished
    stages of a reading and is deleted at the end.
  * Its own database gets what every model call leaves there: a row in the model-call log and the activity log, a pause
    after an outage, a hosted call's reservation against [spend]. The report's reservation of the next slot is seen
    there too. On the copy, a hosted model would escape its limit and the report would wait behind this run.
  * Each call takes its turn at the model like any other, and first leaves the slot free for a moment, so that a worker
    that waits for it goes first.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import tempfile
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from paperwatch.app.context import READING_ROLE_NAMES, AppContext, extracted_text_settings, reading_capacity
from paperwatch.core.errors import (
    InferenceLockTimeout,
    ModelCallTimedOut,
    ModelOutputInvalid,
    ModelRefusedRequest,
    ModelRequestRejected,
    OutputWriteError,
    PaperwatchError,
)
from paperwatch.core.file_output import write_bytes_atomically
from paperwatch.core.identifiers import READING_GENERATION_ID_PREFIX, new_internal_id
from paperwatch.core.plurals import count_noun
from paperwatch.core.review_inputs import TEXT_KIND_EXTRACTED_TEXT
from paperwatch.models.service_guard import ensure_model_service_available
from paperwatch.pipeline.evaluation.reading_comparison import (
    ComparedPaper,
    MeasuredReading,
    ReadingWay,
    compared_papers_from_json,
    measure_reading,
    render_reading_comparison,
)
from paperwatch.pipeline.fulltext.paper_text import ExtractedTextUnavailable
from paperwatch.pipeline.reading.reading_pipeline import read_paper
from paperwatch.pipeline.reading.reading_plan import PER_PASSAGE_PROMPT_OVERHEAD_CHARACTERS
from paperwatch.pipeline.reading.review_packet import ReviewPacket, build_review_packet
from paperwatch.roles.base import REPAIR_PROMPT_VERSION_SUFFIX
from paperwatch.roles.reviewer import REVIEWER_ROLE
from paperwatch.roles.section_reader import SECTION_READER_ROLE
from paperwatch.storage.catalog import load_paper, load_paper_aliases
from paperwatch.storage.database import connect_database
from paperwatch.storage.database_snapshot import copy_database_snapshot
from paperwatch.storage.evaluation_queries import load_newest_full_text_review_ids, load_reading_calls
from paperwatch.storage.reading_queue import select_reading_input
from paperwatch.storage.reviews import StoredReview, load_review

READINGS_FILE_SUFFIX = ".readings.json"
PAUSE_BEFORE_CALL_SECONDS = 2.0  # several times the interval at which a waiting process looks at the lock
WHAT_CAN_BE_COMPARED = (
    "it takes a paper that was read in full, whose text fits one call of the reviewer's model and is longer than "
    "[reading] section_max_characters"
)
# Failures that say something about a way of reading. Any other error (an outage, a spend limit) stops the comparison.
READING_FAILURES = (ModelOutputInvalid, ModelRefusedRequest, ModelCallTimedOut, ModelRequestRejected)


class ComparisonFiles:
    """The Markdown file the operator named and, beside it, the finished readings it is written from, with which the
    same command continues. A file that is not as this command wrote it is never written over."""

    def __init__(self, output_path: Path) -> None:
        self.output_path = output_path
        self.readings_path = output_path.with_name(output_path.name + READINGS_FILE_SUFFIX)
        self.papers: list[ComparedPaper] = []
        self._written_sha256 = ""
        try:
            if self.readings_path.exists():
                saved = json.loads(self.readings_path.read_text(encoding="utf-8"))
                self.papers, self._written_sha256 = compared_papers_from_json(saved["papers"]), saved["written_sha256"]
            is_edited = self._output_is_edited()
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as read_error:
            raise OutputWriteError(
                f"cannot continue the comparison in {output_path} ({type(read_error).__name__})",
                operator_hint=f"give another file name, or remove {self.readings_path} to start over",
            ) from None
        if is_edited:
            raise OutputWriteError(
                f"{output_path} exists and is not as this command wrote it, so it is left alone",
                operator_hint="give another file name, or move the file away: the finished readings are kept beside it",
            )

    def _output_is_edited(self) -> bool:
        return (
            self.output_path.exists()
            and hashlib.sha256(self.output_path.read_bytes()).hexdigest() != self._written_sha256
        )

    def save(self, planned_count: int, setting_to_change: str) -> bool:
        """Write both files; False if the Markdown file was edited meanwhile, so that only the readings were saved."""
        markdown = render_reading_comparison(self.papers, planned_count, setting_to_change).encode("utf-8")
        is_edited = self._output_is_edited()
        if not is_edited:
            self._written_sha256 = hashlib.sha256(markdown).hexdigest()
        saved = {"written_sha256": self._written_sha256, "papers": [asdict(paper) for paper in self.papers]}
        write_bytes_atomically(self.readings_path, json.dumps(saved, ensure_ascii=False, indent=1).encode("utf-8"))
        if not is_edited:
            write_bytes_atomically(self.output_path, markdown)
        return not is_edited


def compare_readings(
    app: AppContext, output_path: Path, paper_count: int, announce: Callable[[str], None]
) -> ComparisonFiles:
    """Read papers both ways until the file holds `paper_count` of them, and save each one when it is done. An error
    that is not about a reading ends the comparison; the finished papers stay."""
    files = ComparisonFiles(output_path)
    app.sends_model_calls_directly = True  # nothing waits for a batch
    app.pause_before_call_seconds = PAUSE_BEFORE_CALL_SECONDS
    with tempfile.TemporaryDirectory(prefix="paperwatch-readings-") as scratch_dir:
        copy_path = Path(scratch_dir) / "copy.sqlite3"
        copy_database_snapshot(app.config.database_path, copy_path)
        with closing(connect_database(copy_path)) as copy_connection:
            comparer = _ReadingComparer(app, copy_connection, announce)
            candidates = comparer.find_candidates(
                {paper.paper_id for paper in files.papers}, paper_count - len(files.papers)
            )
            planned_count = len(files.papers) + len(candidates)
            if planned_count == 0:
                raise PaperwatchError(f"no paper to compare: {WHAT_CAN_BE_COMPARED}")
            announce(
                f"{count_noun(planned_count, 'paper')}, {len(files.papers)} of them done"
                + (f"; there are no more: {WHAT_CAN_BE_COMPARED}" if planned_count < paper_count else "")
            )
            files.save(planned_count, _describe_setting(app, files.papers))  # fails now if the path cannot be written
            for role_name in READING_ROLE_NAMES if candidates else ():  # after an outage: ask the server now
                ensure_model_service_available(
                    app.connection, app.model_registry.model_for_role(role_name), probe_now_even_if_backing_off=True
                )
            started_monotonic = time.monotonic()
            for position, candidate in enumerate(candidates, start=1):
                announce(f"paper {len(files.papers) + 1} of {planned_count}")
                files.papers.append(comparer.compare(candidate))
                if not files.save(planned_count, _describe_setting(app, files.papers)):
                    announce(f"  {output_path} was edited and is left alone; move it away and run the command again")
                if papers_left := len(candidates) - position:
                    hours_left = (time.monotonic() - started_monotonic) / position * papers_left / 3600.0
                    announce(f"  saved; about {hours_left:.1f} h left")
    return files


@dataclass(frozen=True)
class _Candidate:
    stored_review: StoredReview
    packet_by_way: dict[ReadingWay, ReviewPacket]


@dataclass(frozen=True)
class _ReadingComparer:
    """Reads papers from `copy_connection`, the temporary copy, and logs the model calls in the home's own database."""

    app: AppContext
    copy_connection: sqlite3.Connection
    announce: Callable[[str], None]

    def find_candidates(self, done_paper_ids: set[str], count: int) -> list[_Candidate]:
        """The papers read last come first: their stored reading is the most likely to be used."""
        candidates: list[_Candidate] = []
        for review_id in load_newest_full_text_review_ids(self.copy_connection):
            if len(candidates) >= count:
                break
            stored_review = load_review(self.copy_connection, review_id)
            if stored_review.paper_id in done_paper_ids:
                continue
            packets = {way: self._build_packet(stored_review.paper_id, way) for way in ReadingWay}
            packet_by_way = {way: packet for way, packet in packets.items() if packet is not None}
            if len(packet_by_way) == len(ReadingWay):
                candidates.append(_Candidate(stored_review, packet_by_way))
        return candidates

    def _build_packet(self, paper_id: str, way: ReadingWay) -> ReviewPacket | None:
        """The paper's full text planned for this way of reading, or None if it cannot be read so. A new generation id
        keeps the reading apart from stored stages and names its calls in the log."""
        config = self.app.config
        reading_input = select_reading_input(
            self.copy_connection, paper_id, new_internal_id(READING_GENERATION_ID_PREFIX)
        )
        if reading_input is None or reading_input.text_kind != TEXT_KIND_EXTRACTED_TEXT:
            return None
        longest_single_pass = 0 if way is ReadingWay.ONE_CALL else config.reading.section_max_characters
        capacity = replace(
            reading_capacity(config, self.app.model_registry), single_pass_max_characters=longest_single_pass
        )
        try:
            packet = build_review_packet(
                self.copy_connection, extracted_text_settings(config), paper_id, reading_input, capacity
            )
        except ExtractedTextUnavailable:
            return None
        return packet if packet.reading_plan.is_single_pass == (way is ReadingWay.ONE_CALL) else None

    def compare(self, candidate: _Candidate) -> ComparedPaper:
        stored_review = candidate.stored_review
        (whole_text,) = candidate.packet_by_way[ReadingWay.ONE_CALL].reading_plan.sections_to_read
        compared_paper = ComparedPaper(
            paper_id=stored_review.paper_id,
            title=load_paper(self.copy_connection, stored_review.paper_id).title,
            sources=load_paper_aliases(self.copy_connection, stored_review.paper_id),
            text_characters=sum(
                len(passage.text) + PER_PASSAGE_PROMPT_OVERHEAD_CHARACTERS for passage in whole_text.passages
            ),
            readings={},
        )
        stored_way = json.loads(stored_review.reading_record_json).get("reading_mode")
        readings: dict[ReadingWay, MeasuredReading] = {}
        for way in sorted(ReadingWay, key=lambda way: way == stored_way):  # the new reading shows which model answers
            packet = candidate.packet_by_way[way]
            reading = self._stored_reading(stored_review, packet, readings) if way == stored_way else None
            if reading is None:
                self.announce(f"  reading it now: {way.label}")
                try:
                    reading = self._read_now(packet)
                except READING_FAILURES as failure:
                    self.announce(f"  this reading failed ({failure.model_call_outcome}); the paper is not compared")
                    return replace(compared_paper, failure=f"{way.label}: {failure}")
            readings[way] = reading
            self.announce(
                f"  {way.label}: {reading.minutes:.1f} min, {count_noun(reading.calls, 'call')}"
                + (" (the stored reading)" if reading.is_stored else "")
            )
        if len({reading.model_identity for reading in readings.values()}) > 1:
            return replace(compared_paper, failure="two different models answered")
        return replace(compared_paper, readings=readings)

    def _read_now(self, packet: ReviewPacket) -> MeasuredReading:
        """As many attempts as the worker gives a job; each continues after the last finished section."""
        reading_id = packet.reading_input.reading_generation
        attempts_left = self.app.config.worker.max_attempts_per_job
        while True:
            try:
                completed_reading = read_paper(
                    self.app,
                    packet,
                    topics=(),  # the comparison ends with the review: no topic assessment
                    reading_settings=self.app.config.reading,
                    screening_settings=self.app.config.screening,
                    job_id=reading_id,
                    stage_connection=self.copy_connection,
                )
            except InferenceLockTimeout:
                self.announce("  other paperwatch work still uses the model; waiting for a turn")
            except READING_FAILURES as failure:
                attempts_left -= 1
                if failure.ends_job_immediately or attempts_left <= 0:
                    raise
                self.announce(f"  a call failed ({failure.model_call_outcome}); trying again")
            else:
                return self._measure(
                    completed_reading.review_content, reading_id, packet, completed_reading.model_identity
                )

    def _stored_reading(
        self, stored_review: StoredReview, packet: ReviewPacket, new_readings: dict[ReadingWay, MeasuredReading]
    ) -> MeasuredReading | None:
        """The stored reading if a new one could only repeat it: the same text cut the same way, today's prompts, the
        model that answered just now, and every accepted call in the log."""
        plan, reading_id = packet.reading_plan, stored_review.job_id or ""
        stored_record = json.loads(stored_review.reading_record_json)
        accepted_calls = [call for call in load_reading_calls(self.app.connection, reading_id) if call.outcome == "ok"]
        prompt_versions = {call.prompt_version.removesuffix(REPAIR_PROMPT_VERSION_SUFFIX) for call in accepted_calls}
        model_identities = {call.model_identity for call in accepted_calls}
        if (
            stored_review.source_text_sha256 != packet.reading_input.source_text_sha256
            or any(stored_record.get(key) != value for key, value in plan.to_record().items())
            or not prompt_versions <= {REVIEWER_ROLE.prompt_version, SECTION_READER_ROLE.prompt_version}
            or model_identities != {reading.model_identity for reading in new_readings.values()}
            or len(accepted_calls) < (1 if plan.is_single_pass else len(plan.sections_to_read) + 1)
        ):
            return None
        review_content = json.loads(stored_review.review_json)
        return self._measure(review_content, reading_id, packet, stored_review.model_identity, is_stored=True)

    def _measure(
        self,
        review_content: dict[str, Any],
        reading_id: str,
        packet: ReviewPacket,
        model_identity: str,
        *,
        is_stored: bool = False,
    ) -> MeasuredReading:
        page_by_passage_id = {passage.passage_id: passage.page_number for passage in packet.passages}
        calls = load_reading_calls(self.app.connection, reading_id)
        return measure_reading(review_content, calls, page_by_passage_id, model_identity, is_stored=is_stored)


def _describe_setting(app: AppContext, papers: list[ComparedPaper]) -> str:
    """The file's last line: the setting that chooses between the two ways, for texts as long as those compared."""
    longest_text = max((paper.text_characters for paper in papers if paper.failure is None), default=0)
    if longest_text <= reading_capacity(app.config, app.model_registry).single_pass_characters:
        return (
            "Your settings read these papers in one call. If you prefer section by section, set "
            f"`single_pass_max_characters = {app.config.reading.section_max_characters}` under `[reading]` in config.toml."
        )
    return (
        "Your settings read these papers section by section. If you prefer the single call, set "
        f"`single_pass_max_characters = {math.ceil(longest_text / 1000) * 1000}` under `[reading]` in config.toml: texts "
        "up to that length, about the longest one here, are then read in one call."
    )
