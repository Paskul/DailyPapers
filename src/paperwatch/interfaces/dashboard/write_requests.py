"""The dashboard's write path: the checks every POST must pass before its body is read, and posting a request to the
inbox.

Order of checks for every POST (any failure answers at once and the body is never read):
  1. the Host header names this machine (as for every request);
  2. the path is a write endpoint (/api/v1/requests, /api/v1/session, /api/v1/session/sign-out);
  3. `Content-Type: application/json` (charset utf-8 or none);
  4. exactly one `Origin` header, equal to this request's own scheme and host;
  5. `X-Paperwatch-Request: 1` (a header a cross-site form or a simple request cannot add);
  6. no `Transfer-Encoding`, one `Content-Length` of at most MAXIMUM_BODY_BYTES;
  7. for requests and sign-out: an operator (Tailscale identity or session), which already needs the session's
     secret in `X-Paperwatch-Csrf` (interfaces.dashboard.operator_identity); it is checked here once more.
No CORS header is ever sent, so a browser never lets another origin read an answer or send these headers.

A posted request is checked (app.operator_request_kinds) and compared with the current state through the read-only
connection, so the page sees an error at once; the pipeline checks it again when it applies it.
"""

from __future__ import annotations

import json
import re
import secrets
import sqlite3
from email.message import Message
from http import HTTPStatus
from pathlib import Path
from typing import Any

from paperwatch.app.operator_request_kinds import (
    OperatorRequest,
    OperatorRequestKind,
    OperatorRequestRefused,
    parse_operator_request,
)
from paperwatch.interfaces.dashboard.api_values import ApiRefusal, Viewer, holds_only_valid_unicode
from paperwatch.interfaces.dashboard.operator_identity import SESSION_SECRET_HEADER
from paperwatch.interfaces.dashboard.private_text import ANONYMOUS_DASHBOARD_AUTHOR
from paperwatch.security.dashboard_credentials import anti_forgery_token_matches
from paperwatch.storage.catalog import paper_exists
from paperwatch.storage.request_inbox import (
    StoredOperatorRequest,
    append_operator_request,
    count_pending_operator_requests,
    open_request_inbox,
)
from paperwatch.storage.topic_store import find_topic_query_by_phrase, load_unarchived_topic_by_key

MAXIMUM_BODY_BYTES = 16 * 1024
MAXIMUM_PENDING_REQUESTS = 500
REQUEST_MARKER_HEADER = "X-Paperwatch-Request"
ANTI_FORGERY_HEADER = SESSION_SECRET_HEADER
CONTENT_LENGTH_PATTERN = re.compile(r"[0-9]{1,9}")  # ASCII digits only: "²".isdigit() is true, int("²") fails
WRITE_PATHS = ("/api/v1/requests", "/api/v1/session", "/api/v1/session/sign-out")


def refused(status: HTTPStatus, code: str, message: str) -> ApiRefusal:
    return ApiRefusal(status, code, message)


def check_write_headers(headers: Message, *, expected_origin: str) -> int:
    """Checks 3 to 6 of the module docstring. Returns the body length to read."""
    content_types = headers.get_all("Content-Type") or []
    media_type, _, parameters = (content_types[0] if len(content_types) == 1 else "").partition(";")
    charset = parameters.strip().lower()
    if media_type.strip().lower() != "application/json" or charset not in ("", "charset=utf-8", 'charset="utf-8"'):
        raise refused(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "wrong_content_type", "send Content-Type: application/json")
    origins = headers.get_all("Origin") or []
    if len(origins) != 1 or origins[0].strip().lower() != expected_origin.lower():
        raise refused(HTTPStatus.FORBIDDEN, "wrong_origin", "the Origin header must name this dashboard")
    if (headers.get_all(REQUEST_MARKER_HEADER) or []) != ["1"]:
        raise refused(HTTPStatus.FORBIDDEN, "missing_request_header", f"send {REQUEST_MARKER_HEADER}: 1")
    fetch_site = headers.get("Sec-Fetch-Site")
    if fetch_site is not None and fetch_site.strip().lower() not in ("same-origin", "none"):
        raise refused(HTTPStatus.FORBIDDEN, "cross_site", "a write must come from the dashboard's own page")
    if headers.get("Transfer-Encoding") is not None:
        raise refused(HTTPStatus.LENGTH_REQUIRED, "length_required", "send the body with a Content-Length")
    lengths = headers.get_all("Content-Length") or []
    if len(lengths) != 1 or not CONTENT_LENGTH_PATTERN.fullmatch(lengths[0].strip()):
        raise refused(HTTPStatus.LENGTH_REQUIRED, "length_required", "send the body with one Content-Length")
    body_length = int(lengths[0].strip())
    if body_length > MAXIMUM_BODY_BYTES:
        raise refused(
            HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "body_too_large", f"a body may have at most {MAXIMUM_BODY_BYTES} bytes"
        )
    return body_length


def check_operator(viewer: Viewer, headers: Message) -> None:
    """Check 7: an operator, and the anti-forgery token of their session."""
    if not viewer.is_operator or viewer.csrf_token is None:
        raise refused(HTTPStatus.UNAUTHORIZED, "not_signed_in", "sign in as the operator to make changes")
    candidates = headers.get_all(ANTI_FORGERY_HEADER) or []
    if len(candidates) != 1 or not anti_forgery_token_matches(candidates[0].strip(), viewer.csrf_token):
        raise refused(
            HTTPStatus.FORBIDDEN,
            "bad_anti_forgery_token",
            f"send the session's secret from the sign-in answer in {ANTI_FORGERY_HEADER}",
        )


def parse_json_object(body: bytes) -> dict[str, Any]:
    try:
        parsed = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise refused(HTTPStatus.BAD_REQUEST, "malformed_body", "the body is not JSON") from None
    if not isinstance(parsed, dict):
        raise refused(HTTPStatus.BAD_REQUEST, "malformed_body", "the body must be a JSON object")
    return parsed


def check_operator_request(body: dict[str, Any], connection: sqlite3.Connection) -> OperatorRequest:
    """The posted request, checked as the pipeline will check it and against the current state (422 if not)."""
    unknown_fields = set(body) - {"kind", "payload"}
    if unknown_fields:
        raise refused(HTTPStatus.BAD_REQUEST, "malformed_body", "the body has only 'kind' and 'payload'")
    if not holds_only_valid_unicode(body):
        raise refused(HTTPStatus.BAD_REQUEST, "malformed_body", "the body holds text that is not valid Unicode")
    try:
        request = parse_operator_request(body.get("kind"), body.get("payload", {}))
        _check_against_state(request, connection)
    except OperatorRequestRefused as refusal:
        hint = f" ({refusal.operator_hint})" if refusal.operator_hint else ""
        code = "unknown_kind" if str(refusal) == "unknown request kind" else "invalid_request"
        raise refused(HTTPStatus.UNPROCESSABLE_ENTITY, code, f"{refusal}{hint}") from None
    return request


def _check_against_state(request: OperatorRequest, connection: sqlite3.Connection) -> None:
    payload = request.payload
    if "paper_id" in payload and not paper_exists(connection, str(payload["paper_id"])):
        raise OperatorRequestRefused("no such paper in the catalog")
    topic_key = request.topic_key
    if topic_key is None:
        return
    topic = load_unarchived_topic_by_key(connection, topic_key)
    if request.kind is OperatorRequestKind.TOPIC_ADD:
        if topic is not None:
            raise OperatorRequestRefused(f"a topic {topic_key} exists already")
        return
    if topic is None:
        raise OperatorRequestRefused(f"there is no active or paused topic {topic_key}")
    if (
        request.kind
        in (
            OperatorRequestKind.PHRASE_APPROVE,
            OperatorRequestKind.PHRASE_REJECT,
            OperatorRequestKind.PHRASE_RETIRE,
        )
        and find_topic_query_by_phrase(connection, topic.topic_id, str(payload["phrase"])) is None
    ):
        raise OperatorRequestRefused(f"topic {topic_key} has no such phrase")


def append_to_inbox(
    request: OperatorRequest, viewer: Viewer, inbox_path: Path, now_timestamp: str
) -> StoredOperatorRequest:
    """Append the checked request as pending. Refuses (429) when too many requests are still waiting."""
    inbox = open_request_inbox(inbox_path, create=True)
    if inbox is None:  # create=True always opens one
        raise refused(HTTPStatus.SERVICE_UNAVAILABLE, "inbox_unavailable", "the request inbox could not be opened")
    try:
        if count_pending_operator_requests(inbox) >= MAXIMUM_PENDING_REQUESTS:
            raise refused(
                HTTPStatus.TOO_MANY_REQUESTS,
                "inbox_full",
                f"{MAXIMUM_PENDING_REQUESTS} requests are waiting to be applied; is the pipeline running?",
            )
        return append_operator_request(
            inbox,
            request_uid=secrets.token_hex(16),
            kind=request.kind.value,
            payload_json=request.payload_json(),
            requested_by=viewer.requested_by,
            requested_at=now_timestamp,
        )
    finally:
        inbox.close()


def stored_request_json(stored: StoredOperatorRequest, *, for_operator: bool) -> dict[str, Any]:
    """A request for the API. Its payload (which may hold a topic question or a note) and its result message (built
    from what the operator typed) only for an operator; others see the topic key or paper id it concerns, and that
    the operator asked, not who (a Tailscale login is an e-mail address). The paper of a feedback request is the
    operator's only: its verdict may make the paper a private example of a topic."""
    payload = _payload_of(stored)
    paper_id = payload.get("paper_id") if isinstance(payload.get("paper_id"), str) else None
    if not for_operator and stored.kind == OperatorRequestKind.PAPER_FEEDBACK.value:
        paper_id = None
    request_json: dict[str, Any] = {
        "request_id": stored.request_id,
        "requested_at": stored.requested_at,
        "requested_by": stored.requested_by if for_operator else ANONYMOUS_DASHBOARD_AUTHOR,
        "kind": stored.kind,
        "status": stored.status.value,
        "applied_at": stored.applied_at,
        "topic_key": payload.get("topic_key") if isinstance(payload.get("topic_key"), str) else None,
        "paper_id": paper_id,
    }
    if for_operator:
        request_json["result_message"] = stored.result_message
        request_json["payload"] = payload
    return request_json


def _payload_of(stored: StoredOperatorRequest) -> dict[str, Any]:
    try:
        payload = json.loads(stored.payload_json)
    except ValueError:
        return {}
    return payload if isinstance(payload, dict) else {}
