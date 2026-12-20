"""Apply the requests the dashboard left in the request inbox, through the functions the command line uses.

`apply_operator_requests(app)` is the one call the pipeline makes: the scheduler on its tick, `collect`, `work` and
`report` when they start, the worker between jobs and while idle, and `paperwatch requests apply` by hand. Without
an inbox file it does nothing, cheaply.

Guarantees:
  * In order: pending requests are applied oldest first, one transaction each, and only one process applies at a
    time (an exclusive lock next to the inbox; a process that finds it taken leaves the work to the holder).
  * Once: each change is recorded in the main database (`applied_operator_requests`) in the same transaction, so a
    process that stops between the change and the inbox update does not make the change again.
  * A refused or failing request keeps its message and never blocks the ones after it. A busy database leaves the
    rest pending for the next pass.
  * Checked again: the payload is checked as when it was posted, then the topic and feedback functions check it
    against the current state (a topic archived in the meantime, a paper that cannot be a seed).
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import sqlite3
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from paperwatch.app.context import AppContext
from paperwatch.app.operator_request_kinds import (
    OperatorRequest,
    OperatorRequestKind,
    OperatorRequestRefused,
    parse_operator_request,
)
from paperwatch.config import AppConfig
from paperwatch.config.sections.dashboard import request_inbox_path
from paperwatch.core.clock import utc_now_timestamp
from paperwatch.core.errors import PaperwatchError
from paperwatch.core.regular_files import open_lock_file
from paperwatch.storage.applied_operator_requests import (
    find_applied_operator_request_message,
    record_applied_operator_request,
)
from paperwatch.storage.catalog import is_paper_withdrawn, paper_exists, set_paper_status
from paperwatch.storage.database import write_transaction
from paperwatch.storage.dispatch_order import dispatch_order_for_operator_request
from paperwatch.storage.paper_feedback import FeedbackVerdict
from paperwatch.storage.reading_queue import ReadingEnqueueOutcome, enqueue_reading_if_needed
from paperwatch.storage.request_inbox import (
    OperatorRequestStatus,
    StoredOperatorRequest,
    load_pending_operator_requests,
    open_request_inbox,
    record_operator_request_outcome,
)
from paperwatch.topics import topic_operations
from paperwatch.topics.paper_feedback_operations import record_paper_feedback
from paperwatch.topics.topic_operations import TopicChange, TopicContent

LOGGER = logging.getLogger(__name__)
MAXIMUM_REQUESTS_PER_PASS = 200
MAXIMUM_RESULT_MESSAGE_CHARACTERS = 1000
APPLY_LOCK_FILE_NAME = "apply.lock"
SCHEDULER_APPLY_INTERVAL_SECONDS = 3.0
READ_NEXT_REASON = "operator request from the dashboard"


@dataclass(frozen=True)
class OperatorRequestSettings:
    """What applying needs from the configuration (built by app.context's caller)."""

    inbox_path: Path
    max_attempts_per_job: int


@dataclass(frozen=True)
class AppliedOperatorRequest:
    request_id: int
    kind: str
    status: OperatorRequestStatus
    result_message: str


def operator_request_settings(app: AppContext) -> OperatorRequestSettings:
    return operator_request_settings_from_config(app.config)


def operator_request_settings_from_config(app_config: AppConfig) -> OperatorRequestSettings:
    return OperatorRequestSettings(
        inbox_path=request_inbox_path(app_config.state_dir),
        max_attempts_per_job=app_config.worker.max_attempts_per_job,
    )


@dataclass
class ThrottledOperatorRequestApplier:
    """The scheduler's hook: applies pending requests at most once every `interval_seconds` (its tick is shorter),
    and never raises."""

    connection: sqlite3.Connection
    settings: OperatorRequestSettings
    interval_seconds: float = SCHEDULER_APPLY_INTERVAL_SECONDS
    monotonic: Callable[[], float] = time.monotonic
    _last_pass_at: float | None = None

    def __call__(self) -> None:
        now = self.monotonic()
        if self._last_pass_at is not None and now - self._last_pass_at < self.interval_seconds:
            return
        self._last_pass_at = now
        try:
            apply_pending_operator_requests(self.connection, self.settings)
        except Exception:  # the scheduler keeps running; the requests stay pending
            LOGGER.exception("applying dashboard requests failed; they stay pending")


def apply_operator_requests(app: AppContext) -> list[AppliedOperatorRequest]:
    """The pipeline's hook (module docstring). Never raises: a broken inbox is logged and left for the operator,
    so that steering problems never stop collecting, reading, or reporting."""
    try:
        return apply_pending_operator_requests(app.connection, operator_request_settings(app))
    except Exception:  # the hook must not take the pipeline down; `requests apply` shows errors
        LOGGER.exception("applying dashboard requests failed; they stay pending")
        return []


def apply_pending_operator_requests(
    connection: sqlite3.Connection, settings: OperatorRequestSettings
) -> list[AppliedOperatorRequest]:
    """Apply every pending request once, in order (module docstring). Returns what was done in this pass."""
    if not settings.inbox_path.is_file():
        return []
    with _exclusive_apply_lock(settings.inbox_path) as lock_held:
        if not lock_held:
            return []
        inbox = open_request_inbox(settings.inbox_path, create=False)
        if inbox is None:
            return []
        applied: list[AppliedOperatorRequest] = []
        try:
            for stored_request in load_pending_operator_requests(inbox, MAXIMUM_REQUESTS_PER_PASS):
                try:
                    status, message = _apply_one(connection, stored_request, settings)
                except sqlite3.OperationalError as busy_error:
                    LOGGER.warning("dashboard request %d left pending: %s", stored_request.request_id, busy_error)
                    break
                message = message[:MAXIMUM_RESULT_MESSAGE_CHARACTERS]
                record_operator_request_outcome(inbox, stored_request.request_id, status, message, utc_now_timestamp())
                applied.append(AppliedOperatorRequest(stored_request.request_id, stored_request.kind, status, message))
                LOGGER.info("dashboard request %d (%s): %s", stored_request.request_id, stored_request.kind, status)
        finally:
            inbox.close()
        return applied


@contextmanager
def _exclusive_apply_lock(inbox_path: Path) -> Iterator[bool]:
    with os.fdopen(open_lock_file(inbox_path.parent / APPLY_LOCK_FILE_NAME), "a", encoding="utf-8") as lock_file:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _apply_one(
    connection: sqlite3.Connection, stored_request: StoredOperatorRequest, settings: OperatorRequestSettings
) -> tuple[OperatorRequestStatus, str]:
    earlier_message = find_applied_operator_request_message(connection, stored_request.request_uid)
    if earlier_message is not None:
        return OperatorRequestStatus.APPLIED, earlier_message
    try:
        request = parse_operator_request(stored_request.kind, json.loads(stored_request.payload_json))
        with write_transaction(connection):
            message = perform_operator_request(connection, request, stored_request.requested_by, settings)
            record_applied_operator_request(
                connection,
                request_uid=stored_request.request_uid,
                kind=request.kind.value,
                requested_by=stored_request.requested_by,
                result_message=message,
                applied_at=utc_now_timestamp(),
            )
        return OperatorRequestStatus.APPLIED, message
    except sqlite3.OperationalError:
        raise
    except PaperwatchError as refusal:
        hint = f" ({refusal.operator_hint})" if refusal.operator_hint else ""
        return OperatorRequestStatus.REJECTED, f"{refusal}{hint}"
    except Exception as unexpected_error:  # recorded on the request; the next one still runs
        LOGGER.exception("dashboard request %d failed", stored_request.request_id)
        return OperatorRequestStatus.FAILED, f"{type(unexpected_error).__name__}: {unexpected_error}"


def perform_operator_request(
    connection: sqlite3.Connection, request: OperatorRequest, requested_by: str, settings: OperatorRequestSettings
) -> str:
    """Make the change, inside the caller's write transaction, with the command line's functions. Returns what was
    done, for the operator."""
    payload = request.payload
    kind = request.kind
    topic_key = request.topic_key or ""
    change_note = str(payload.get("change_note", ""))
    change: TopicChange
    if kind is OperatorRequestKind.TOPIC_ADD:
        change = topic_operations.add_topic(
            connection,
            topic_key,
            _content(payload),
            created_by=requested_by,
            public_queries=tuple(payload.get("public_queries", ())),
            priority=float(payload.get("priority", 1.0)),
            expires_on=payload.get("expires_on"),
            change_note=change_note,
        )
    elif kind is OperatorRequestKind.TOPIC_EDIT:
        categories = payload.get("arxiv_categories")
        change = topic_operations.edit_topic(
            connection,
            topic_key,
            created_by=requested_by,
            question=payload.get("question"),
            arxiv_categories=None if categories is None else tuple(categories),
            change_note=change_note,
        )
    elif kind is OperatorRequestKind.TOPIC_PAUSE:
        change = topic_operations.pause_topic(connection, topic_key, created_by=requested_by, change_note=change_note)
    elif kind is OperatorRequestKind.TOPIC_RESUME:
        change = topic_operations.resume_topic(connection, topic_key, created_by=requested_by, change_note=change_note)
    elif kind is OperatorRequestKind.TOPIC_ARCHIVE:
        change = topic_operations.archive_topic(connection, topic_key, created_by=requested_by, change_note=change_note)
    elif kind is OperatorRequestKind.TOPIC_REPLACE:
        change = topic_operations.replace_topic(
            connection,
            topic_key,
            _content(payload),
            created_by=requested_by,
            new_topic_key=payload.get("new_topic_key"),
            public_queries=tuple(payload.get("public_queries", ())),
            priority=float(payload.get("priority", 1.0)),
            expires_on=payload.get("expires_on"),
            change_note=change_note,
        )
    elif kind is OperatorRequestKind.TOPIC_SET_PRIORITY:
        change = topic_operations.set_topic_priority(
            connection, topic_key, float(payload["priority"]), created_by=requested_by
        )
    elif kind is OperatorRequestKind.TOPIC_SET_EXPIRY:
        change = topic_operations.set_topic_expiry(
            connection, topic_key, payload["expires_on"], created_by=requested_by
        )
    elif kind in PHRASE_OPERATIONS:
        change = PHRASE_OPERATIONS[kind](connection, topic_key, str(payload["phrase"]), decided_by=requested_by)
    elif kind is OperatorRequestKind.PAPER_FEEDBACK:
        return record_paper_feedback(
            connection,
            str(payload["paper_id"]),
            FeedbackVerdict(payload["verdict"]),
            topic_key=payload.get("topic_key"),
            note=payload.get("note"),
            given_by=requested_by,
        ).summary
    else:
        return _read_next(connection, str(payload["paper_id"]), settings)
    return change.summary + "".join(f"; warning: {warning}" for warning in change.warnings)


PHRASE_OPERATIONS = {
    OperatorRequestKind.PHRASE_ADD: topic_operations.add_operator_phrase,
    OperatorRequestKind.PHRASE_APPROVE: topic_operations.approve_phrase,
    OperatorRequestKind.PHRASE_REJECT: topic_operations.reject_phrase,
    OperatorRequestKind.PHRASE_RETIRE: topic_operations.retire_phrase,
}


def _content(payload: Mapping[str, Any]) -> TopicContent:
    return TopicContent(
        question=str(payload.get("question", "")), arxiv_categories=tuple(payload.get("arxiv_categories", ()))
    )


def _read_next(connection: sqlite3.Connection, paper_id: str, settings: OperatorRequestSettings) -> str:
    """Queue the paper's reading in the operator class, which the worker claims before any other (the same order
    `paperwatch reread` uses), or move its queued reading there."""
    if not paper_exists(connection, paper_id):
        raise OperatorRequestRefused(f"no paper {paper_id} in the catalog")
    if is_paper_withdrawn(connection, paper_id):
        raise OperatorRequestRefused(f"paper {paper_id} was withdrawn or retracted; it is not read")
    outcome, reading_input = enqueue_reading_if_needed(
        connection,
        paper_id,
        dispatch_order=dispatch_order_for_operator_request(),
        max_attempts=settings.max_attempts_per_job,
        operator_reason=READ_NEXT_REASON,
    )
    if outcome is ReadingEnqueueOutcome.QUEUED:
        set_paper_status(connection, paper_id, "queued")
        return f"queued a reading of {paper_id} ({reading_input.text_kind if reading_input else 'text'}) to run next"
    if outcome is ReadingEnqueueOutcome.ALREADY_HAS_JOB:
        return f"{paper_id} already has a reading of this text; if it was waiting, it now runs next"
    if outcome is ReadingEnqueueOutcome.ALREADY_REVIEWED:
        raise OperatorRequestRefused(
            f"{paper_id} was already read from this text", operator_hint="`paperwatch reread` reads it again"
        )
    raise OperatorRequestRefused(f"{paper_id} has no edition to read yet")
