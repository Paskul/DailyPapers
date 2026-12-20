"""The dashboard's JSON API under /api/v1/ (docs/DASHBOARD_API.md): routing, the read-only database per request, the
viewer's privacy, and the write endpoints after the server has checked their headers.

Every read passes `viewer_access.refuse_unless_readable` before its view runs: what a visitor who is not signed in
may read is the operator's choice ([dashboard] viewer_access), decided in that one place.

Every answer is a JSON object. Reads open the main database read-only for the length of one request. Writes never
touch the main database: a request goes to the inbox (state/inbox/requests.sqlite3), the only file this process
writes.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import urllib.parse
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from http import HTTPStatus
from typing import Any

from paperwatch.config import AppConfig
from paperwatch.config.sections.dashboard import ViewerAccess, request_inbox_path
from paperwatch.core.clock import format_utc_timestamp
from paperwatch.core.errors import PaperwatchError
from paperwatch.interfaces.dashboard.api_activity import build_activity_log, build_job_list, build_provider_summary
from paperwatch.interfaces.dashboard.api_models import build_model_usage
from paperwatch.interfaces.dashboard.api_overview import build_overview
from paperwatch.interfaces.dashboard.api_papers import build_paper_detail, build_paper_list
from paperwatch.interfaces.dashboard.api_quality import build_quality
from paperwatch.interfaces.dashboard.api_reports import build_report_detail, build_report_list
from paperwatch.interfaces.dashboard.api_status import build_status
from paperwatch.interfaces.dashboard.api_topics import build_topic_detail, build_topic_list
from paperwatch.interfaces.dashboard.api_values import (
    ApiRefusal,
    ApiRequest,
    Viewer,
    encode_cursor,
    not_found,
    page_of,
    require_table_cursor,
)
from paperwatch.interfaces.dashboard.operator_identity import OperatorAuthenticator, session_cookie_header
from paperwatch.interfaces.dashboard.page_version import compute_page_version
from paperwatch.interfaces.dashboard.private_text import (
    local_directories,
    snapshot_for_viewer,
    without_local_paths,
    without_private_papers,
    without_private_text,
)
from paperwatch.interfaces.dashboard.viewer_access import SNAPSHOT_ROUTE, refuse_unless_readable
from paperwatch.interfaces.dashboard.write_requests import (
    MAXIMUM_PENDING_REQUESTS,
    append_to_inbox,
    check_operator_request,
    stored_request_json,
)
from paperwatch.storage.dashboard_private_papers import load_private_seed_paper_ids
from paperwatch.storage.dashboard_topic_queries import load_all_topic_questions
from paperwatch.storage.read_only_database import open_read_only_database
from paperwatch.storage.request_inbox import (
    OperatorRequestStatus,
    load_operator_request,
    load_operator_request_page,
    open_request_inbox_read_only,
)

LOGGER = logging.getLogger(__name__)
API_PREFIX = "/api/v1/"
MAXIMUM_PATH_SEGMENT_CHARACTERS = 100
REQUEST_STATUSES = tuple(status.value for status in OperatorRequestStatus)
UNAVAILABLE_MESSAGE = "paperwatch's data cannot be read now; try again"
UNAVAILABLE_HINT = "the dashboard's log has the details"
INTERNAL_ERROR_ANSWER_BODY = {
    "error": {"code": "internal_error", "message": "the dashboard could not answer this", "hint": UNAVAILABLE_HINT}
}

ReadView = Callable[[ApiRequest], dict[str, Any]]
LOG_ESCAPES = {code: f"\\x{code:02x}" for code in (*range(0x20), *range(0x7F, 0xA0))}


@dataclass(frozen=True)
class ApiAnswer:
    status: HTTPStatus
    body: dict[str, Any]
    set_cookie: str | None = None


class DashboardApi:
    """Answers /api/v1/ requests. `snapshot` returns the dashboard snapshot (cached by the server)."""

    def __init__(
        self,
        app_config: AppConfig,
        *,
        authenticator: OperatorAuthenticator,
        snapshot: Callable[[], Mapping[str, Any]],
        clock: Callable[[], datetime],
    ) -> None:
        self.app_config = app_config
        self.authenticator = authenticator
        self.snapshot = snapshot
        self.clock = clock
        self.inbox_path = request_inbox_path(app_config.state_dir)
        self.local_directories = local_directories(app_config)
        self.viewer_access = app_config.dashboard.viewer_access_level
        self.page_version = compute_page_version()  # once, at start: the files do not change while it runs
        self._exact_routes: dict[str, ReadView] = {
            "overview": lambda request: build_overview(request, self._snapshot_for(request.viewer)),
            "status": lambda request: build_status(request, self._snapshot_for(request.viewer)),
            "reports": build_report_list,
            "papers": build_paper_list,
            "topics": build_topic_list,
            "activity": lambda request: self._snapshot_for(request.viewer),
            "activity/log": build_activity_log,
            "activity/jobs": build_job_list,
            "activity/providers": build_provider_summary,
            "models": build_model_usage,
            "quality": build_quality,
            "requests": self._request_list,
            "session": self._session,
        }
        self._parameter_routes: dict[str, ReadView] = {
            "reports": build_report_detail,
            "papers": build_paper_detail,
            "topics": build_topic_detail,
            "requests": self._request_detail,
        }

    # ---- reads -----------------------------------------------------------------------------------------------------

    def answer_get(self, path: str, query_text: str, viewer: Viewer) -> ApiAnswer:
        try:
            route, view, path_parameter = self._route(path)
            refuse_unless_readable(route, viewer, self.viewer_access)
            query = urllib.parse.parse_qs(query_text, keep_blank_values=True, max_num_fields=30)
            connection = open_read_only_database(self.app_config.database_path)
            try:
                request = ApiRequest(connection, self.app_config, viewer, self.clock(), query, path_parameter)
                body = self._for_viewer(view(request), viewer, connection)
            finally:
                connection.close()
            return ApiAnswer(HTTPStatus.OK, body)
        except ApiRefusal as refusal:
            return ApiAnswer(refusal.status, refusal.as_json())
        except ValueError:  # parse_qs refuses too many fields
            return ApiAnswer(HTTPStatus.BAD_REQUEST, {"error": {"code": "bad_query", "message": "malformed query"}})
        except PaperwatchError as failure:
            return unavailable_answer(failure)
        except sqlite3.Error as database_error:
            LOGGER.warning("dashboard API read failed: %s", database_error)
            return ApiAnswer(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {"error": {"code": "database_busy", "message": "the database could not be read; try again"}},
            )
        except Exception as failure:  # a defect, or input no check foresaw: one line, a fixed answer, keep serving
            LOGGER.warning("dashboard API: %s failed: %s", path[:120].translate(LOG_ESCAPES), type(failure).__name__)
            LOGGER.debug("dashboard API failure", exc_info=True)
            return ApiAnswer(HTTPStatus.INTERNAL_SERVER_ERROR, INTERNAL_ERROR_ANSWER_BODY)

    def answer_snapshot(self, snapshot: Callable[[], dict[str, Any]], viewer: Viewer) -> ApiAnswer:
        """The older /api/snapshot: the same snapshot as `activity`, with the same privacy for a viewer. An unexpected
        failure is logged and answered with a fixed message (its text could name files or hold request data)."""
        try:
            refuse_unless_readable(SNAPSHOT_ROUTE, viewer, self.viewer_access)
            body = snapshot() if viewer.is_operator else snapshot_for_viewer(snapshot())
            if not viewer.is_operator:
                connection = open_read_only_database(self.app_config.database_path)
                try:
                    body = self._for_viewer(body, viewer, connection)
                finally:
                    connection.close()
            return ApiAnswer(HTTPStatus.OK, body)
        except ApiRefusal as refusal:
            return ApiAnswer(refusal.status, refusal.as_json())
        except PaperwatchError as failure:
            return unavailable_answer(failure)
        except Exception:  # keep serving; the page shows that the data could not be read
            LOGGER.exception("dashboard snapshot failed")
            return ApiAnswer(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {
                    "error": {
                        "code": "snapshot_failed",
                        "message": "the snapshot could not be built",
                        "hint": UNAVAILABLE_HINT,
                    }
                },
            )

    def _for_viewer(self, body: dict[str, Any], viewer: Viewer, connection: sqlite3.Connection) -> dict[str, Any]:
        """The answer as this viewer may see it (private_text): unchanged for an operator."""
        if viewer.is_operator:
            return body
        without_questions = without_private_text(body, load_all_topic_questions(connection))
        without_seeds = without_private_papers(without_questions, load_private_seed_paper_ids(connection))
        shown: dict[str, Any] = without_local_paths(without_seeds, self.local_directories)
        return shown

    def _snapshot_for(self, viewer: Viewer) -> dict[str, Any]:
        snapshot = dict(self.snapshot())
        return snapshot if viewer.is_operator else snapshot_for_viewer(snapshot)

    def _route(self, path: str) -> tuple[str, ReadView, str | None]:
        """(the route's name in viewer_access, its view, its path parameter)."""
        relative_path = path.removeprefix(API_PREFIX).rstrip("/")
        if relative_path in self._exact_routes:
            return relative_path, self._exact_routes[relative_path], None
        collection, separator, raw_parameter = relative_path.partition("/")
        if separator and collection in self._parameter_routes and "/" not in raw_parameter:
            parameter = urllib.parse.unquote(raw_parameter)
            if 0 < len(parameter) <= MAXIMUM_PATH_SEGMENT_CHARACTERS and parameter.isprintable():
                return f"{collection}/*", self._parameter_routes[collection], parameter
        raise not_found("no such API endpoint")

    def route_names(self) -> list[str]:
        """Every route, as viewer_access names it (for tests that crawl them all)."""
        return [*self._exact_routes, *(f"{collection}/*" for collection in self._parameter_routes)]

    def _session(self, request: ApiRequest) -> dict[str, Any]:
        viewer = request.viewer
        return {
            "viewer": "operator" if viewer.is_operator else "viewer",
            "may_write": viewer.is_operator,
            "operator": None
            if not viewer.is_operator
            else {
                "login": viewer.operator_login,
                "sign_in_method": viewer.sign_in_method,
                "session_expires_at": format_utc_timestamp(viewer.session_expires_at)
                if viewer.session_expires_at
                else None,
            },
            # The session's secret is never in this answer for a cookie: only the sign-in answer carries it. A request
            # proved to come from a configured Tailscale login, without the secret yet, is offered its secret here.
            "csrf_token": viewer.identity_secret_offer,
            "viewer_access": self.viewer_access.value,
            "sign_in": {
                "token": self.authenticator.token_sign_in_enabled,
                "tailscale": self.authenticator.tailscale_identity_enabled,
            },
            # operator text from [display]: a visitor at viewer_access = "none" sees nothing but the sign-in
            "banner": None
            if not viewer.is_operator and self.viewer_access is ViewerAccess.NONE
            else self.app_config.display.banner,
            # every time on the page is shown in the report's time zone, never the browser's
            "timezone": self.app_config.report.timezone,
            # a hash of the page's public files: a page that sees it change knows the server was upgraded
            "page_version": self.page_version,
        }

    def _request_list(self, request: ApiRequest) -> dict[str, Any]:
        limit = request.page_size()
        cursor = require_table_cursor(request.cursor(), int)
        status_text = request.choice("status", REQUEST_STATUSES)
        inbox = open_request_inbox_read_only(self.inbox_path)
        if inbox is None:
            return {"items": [], "next_cursor": None, "limit": limit, "pending_limit": MAXIMUM_PENDING_REQUESTS}
        try:
            rows, has_more = page_of(
                load_operator_request_page(
                    inbox,
                    status=OperatorRequestStatus(status_text) if status_text else None,
                    before_request_id=cursor[0] if cursor else None,
                    limit=limit + 1,
                ),
                limit,
            )
        finally:
            inbox.close()
        return {
            "items": [stored_request_json(row, for_operator=request.viewer.is_operator) for row in rows],
            "next_cursor": encode_cursor([rows[-1].request_id]) if has_more else None,
            "limit": limit,
            "pending_limit": MAXIMUM_PENDING_REQUESTS,
        }

    def _request_detail(self, request: ApiRequest) -> dict[str, Any]:
        request_id_text = request.path_parameter or ""
        if not re.fullmatch(r"[0-9]{1,12}", request_id_text):
            raise not_found("no such request")
        inbox = open_request_inbox_read_only(self.inbox_path)
        stored = None
        if inbox is not None:
            try:
                stored = load_operator_request(inbox, int(request_id_text))
            finally:
                inbox.close()
        if stored is None:
            raise not_found("no such request")
        return stored_request_json(stored, for_operator=request.viewer.is_operator)

    # ---- writes (headers, operator and anti-forgery token already checked by the server) --------------------------

    def post_request(self, body: dict[str, Any], viewer: Viewer) -> ApiAnswer:
        try:
            connection = open_read_only_database(self.app_config.database_path)
            try:
                request = check_operator_request(body, connection)
            finally:
                connection.close()
            stored = append_to_inbox(request, viewer, self.inbox_path, format_utc_timestamp(self.clock()))
        except ApiRefusal as refusal:
            return ApiAnswer(refusal.status, refusal.as_json())
        except PaperwatchError as failure:
            return unavailable_answer(failure)
        return ApiAnswer(HTTPStatus.ACCEPTED, {"request": stored_request_json(stored, for_operator=True)})

    def sign_in(self, body: dict[str, Any], *, secure: bool) -> ApiAnswer:
        if set(body) != {"token"}:
            return ApiAnswer(
                HTTPStatus.BAD_REQUEST, {"error": {"code": "malformed_body", "message": 'send {"token": ...}'}}
            )
        try:
            signed_in = self.authenticator.sign_in(body["token"], secure=secure)
        except ApiRefusal as refusal:
            return ApiAnswer(refusal.status, refusal.as_json())
        except PaperwatchError as failure:  # an unreadable token file
            return unavailable_answer(failure)
        return ApiAnswer(
            HTTPStatus.OK,
            {
                "viewer": "operator",
                "may_write": True,
                "csrf_token": signed_in.viewer.csrf_token,
                "session_expires_at": format_utc_timestamp(signed_in.viewer.session_expires_at)
                if signed_in.viewer.session_expires_at
                else None,
            },
            set_cookie=signed_in.set_cookie_header,
        )

    def sign_out(self, viewer: Viewer, *, secure: bool) -> ApiAnswer:
        """End the session (its cookie here, and the session itself on this server), whatever device holds it."""
        self.authenticator.sign_out(viewer)
        return ApiAnswer(
            HTTPStatus.OK,
            {"viewer": "viewer", "may_write": False},
            set_cookie=session_cookie_header("", max_age_seconds=0, secure=secure),
        )


def unavailable_answer(failure: PaperwatchError) -> ApiAnswer:
    """503 with a fixed message: the failure's own text can name files, so it goes to the log only."""
    LOGGER.warning("dashboard API: %s (%s)", failure, failure.operator_hint)
    return ApiAnswer(
        HTTPStatus.SERVICE_UNAVAILABLE,
        {"error": {"code": "unavailable", "message": UNAVAILABLE_MESSAGE, "hint": UNAVAILABLE_HINT}},
    )
