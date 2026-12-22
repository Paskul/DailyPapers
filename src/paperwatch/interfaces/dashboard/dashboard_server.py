"""The dashboard's web server (stdlib http.server, no dependencies, no external assets).

Routes:  /                 the page (static/index.html)
         /js/..., /css/...  its scripts (ES modules) and style sheet, from the fixed STATIC_FILES table
         /api/snapshot     the JSON snapshot (?hours=N for the history window: one of HISTORY_HOURS_CHOICES)
         /api/v1/...       the JSON API (docs/DASHBOARD_API.md; interfaces.dashboard.dashboard_api)
         /healthz          "ok"
Safeguards:
  * It listens only on a loopback address (default 127.0.0.1) or on this machine's Tailscale address, never on a
    LAN or public interface. From another machine, use an SSH tunnel (ssh -L 8765:127.0.0.1:8765 host) or Tailscale.
  * The Host header must name this server: localhost, a loopback address, the address it listens on, or a name the
    operator allowed (--allow-host, [dashboard] allowed_host_names). That defeats DNS-rebinding pages that would
    otherwise read the API from a browser; the machine's own host and mDNS names are not allowed by default, because
    another device on the network can answer for them.
  * The main database is opened read-only per request, always. The only writes are POSTs to /api/v1/requests and
    /api/v1/session, accepted only after every check in interfaces.dashboard.write_requests (content type, Origin,
    a custom header, a bounded Content-Length, and for requests an operator with the session's anti-forgery token),
    all before the body is read. A request goes to the inbox file; the pipeline applies it. No CORS headers.
  * Slow or numerous clients: a request (its line, headers and body) must arrive within REQUEST_DEADLINE_SECONDS of
    the connection, at most MAXIMUM_OPEN_CONNECTIONS are served at once and at most MAXIMUM_CONNECTIONS_PER_ADDRESS
    from one client address (`tailscale serve` is one address for all its visitors, so this is half the total).
    More are closed at once.
  * Malformed requests get a short 4xx answer with the security headers and one log line (INFO); a client that hangs
    up early is logged at DEBUG only.
  * Paper titles are untrusted text: the API returns them as JSON values, and the page inserts them only as text.
  * A strict Content-Security-Policy: scripts, styles, and requests only from this server, no inline code, no frames.
"""

from __future__ import annotations

import errno
import io
import json
import logging
import socket
import sys
import threading
import time
import urllib.parse
from collections.abc import Callable
from datetime import datetime, timedelta
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from typing import Any

from paperwatch.config import AppConfig
from paperwatch.config.dashboard_defaults import (
    DEFAULT_HISTORY_HOURS,
    DEFAULT_LISTEN_ADDRESS,
    DEFAULT_PORT,
    validate_listen_address,
)
from paperwatch.config.sections.dashboard import operator_token_path
from paperwatch.core.clock import utc_now
from paperwatch.core.errors import ConfigurationError, PaperwatchError
from paperwatch.interfaces.dashboard.api_values import ANONYMOUS_VIEWER, ApiRefusal, Viewer
from paperwatch.interfaces.dashboard.dashboard_api import API_PREFIX, ApiAnswer, DashboardApi
from paperwatch.interfaces.dashboard.operator_identity import OperatorAuthenticator, is_loopback_address
from paperwatch.interfaces.dashboard.peer_socket_owner import ConnectionEnds
from paperwatch.interfaces.dashboard.schedule_state import ScheduleState, read_schedule_state
from paperwatch.interfaces.dashboard.snapshot import build_dashboard_snapshot
from paperwatch.interfaces.dashboard.write_requests import (
    WRITE_PATHS,
    check_operator,
    check_write_headers,
    parse_json_object,
)
from paperwatch.storage.read_only_database import open_read_only_database

LOGGER = logging.getLogger(__name__)

SNAPSHOT_CACHE_SECONDS = 3.0
CONNECTION_TIMEOUT_SECONDS = 15.0  # the longest wait for one send of the answer
REQUEST_DEADLINE_SECONDS = 10.0  # the whole request (line, headers, body) must arrive within this from the connection
MAXIMUM_OPEN_CONNECTIONS = 64
MAXIMUM_CONNECTIONS_PER_ADDRESS = MAXIMUM_OPEN_CONNECTIONS // 2
# The history windows the page offers; any other ?hours= is answered with the next larger one, so the snapshot cache
# holds at most one entry per choice (and one for the default window).
HISTORY_HOURS_CHOICES = (6.0, 12.0, 24.0, 36.0, 48.0, 72.0, 168.0)
HTTP_0_9 = "HTTP/0.9"  # http.server's version of a request line it could not read
CONNECTION_DROPPED_ERRORS = (ConnectionResetError, BrokenPipeError, ConnectionAbortedError, TimeoutError)
PAGE_SCRIPTS = (
    "api.js",
    "charts.js",
    "dom.js",
    "format.js",
    "main.js",
    "page.js",
    "signin.js",
    "writes.js",
    "views/activity.js",
    "views/models.js",
    "views/overview.js",
    "views/paper.js",
    "views/papers.js",
    "views/quality.js",
    "views/reports.js",
    "views/requests.js",
    "views/spend.js",
    "views/status.js",
    "views/timeline.js",
    "views/topic.js",
    "views/topic_forms.js",
    "views/topics.js",
)
# route -> (path under paperwatch/interfaces/dashboard/static, content type). A fixed table: no request path is ever
# turned into a file path.
STATIC_FILES: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/css/dashboard.css": ("css/dashboard.css", "text/css; charset=utf-8"),
    **{f"/js/{script}": (f"js/{script}", "text/javascript; charset=utf-8") for script in PAGE_SCRIPTS},
}
# As http.server escapes what it logs: C0 and C1 control characters and the backslash become visible escapes.
CONTROL_CHARACTER_ESCAPES = {
    **{code: f"\\x{code:02x}" for code in (*range(0x20), *range(0x7F, 0xA0))},
    ord("\\"): "\\\\",
}
SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
    "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cache-Control": "no-store",
}


def build_allowed_host_names(listen_address: str, extra_host_names: tuple[str, ...] = ()) -> frozenset[str]:
    """The names a request's Host header may give: loopback names, the listen address, and the operator's names."""
    return frozenset(
        {
            "localhost",
            "127.0.0.1",
            "::1",
            listen_address.lower(),
            *(name.lower().rstrip(".") for name in extra_host_names),
        }
    )


def history_window_hours(requested_hours: float | None, default_hours: float) -> float:
    """The history window a snapshot is built for: the default, or the smallest offered choice that covers the
    request (the largest for anything beyond, or not a number)."""
    if requested_hours is None:
        return default_hours
    for choice in HISTORY_HOURS_CHOICES:
        if requested_hours <= choice:  # False for NaN
            return choice
    return HISTORY_HOURS_CHOICES[-1]


class DeadlineSocketReader(io.RawIOBase):
    """Reads from a socket until a deadline for the whole request: each receive may wait only for the time left, so
    a client that sends one byte every few seconds cannot keep its connection (and a connection slot) for ever."""

    def __init__(self, connection: socket.socket, deadline: float) -> None:
        super().__init__()
        self.connection = connection
        self.deadline = deadline

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("the request did not arrive in time")
        self.connection.settimeout(remaining)
        return self.connection.recv_into(buffer)


class SnapshotProvider:
    """Builds snapshots on demand, at most one every SNAPSHOT_CACHE_SECONDS per history window."""

    def __init__(
        self,
        app_config: AppConfig,
        *,
        default_history_hours: float,
        clock: Callable[[], datetime] = utc_now,
        read_schedule: Callable[..., ScheduleState] = read_schedule_state,
    ) -> None:
        self.app_config = app_config
        self.default_history_hours = default_history_hours
        self.clock = clock
        self.read_schedule = read_schedule
        self._lock = threading.Lock()
        # keyed by a window from history_window_hours: at most len(HISTORY_HOURS_CHOICES) + 1 entries
        self._cache: dict[float, tuple[float, bytes]] = {}

    def snapshot_json(self, history_hours: float | None = None) -> bytes:
        hours = history_window_hours(history_hours, self.default_history_hours)
        with self._lock:
            cached = self._cache.get(hours)
            if cached is not None and time.monotonic() - cached[0] < SNAPSHOT_CACHE_SECONDS:
                return cached[1]
            body = json.dumps(self.build(hours), ensure_ascii=False, default=str).encode("utf-8")
            self._cache[hours] = (time.monotonic(), body)
            return body

    def snapshot_data(self) -> dict[str, Any]:
        """The default window's snapshot as data (from the same cache as snapshot_json)."""
        snapshot: dict[str, Any] = json.loads(self.snapshot_json())
        return snapshot

    def build(self, history_hours: float) -> dict[str, Any]:
        now = self.clock()
        schedule = self.read_schedule(
            home_dir=self.app_config.home_dir,
            window_start=now - timedelta(hours=history_hours),
            window_end=now + timedelta(hours=30),
        )
        connection = open_read_only_database(self.app_config.database_path)
        try:
            return build_dashboard_snapshot(
                connection, self.app_config, now=now, history_hours=history_hours, schedule=schedule
            )
        finally:
            connection.close()


def build_request_handler(
    snapshot_provider: SnapshotProvider,
    allowed_host_names: frozenset[str],
    dashboard_api: DashboardApi,
    *,
    listens_on_loopback_only: bool = True,
) -> type[BaseHTTPRequestHandler]:
    class DashboardRequestHandler(BaseHTTPRequestHandler):
        server_version = "paperwatch-dashboard"
        sys_version = ""
        timeout = CONNECTION_TIMEOUT_SECONDS

        def setup(self) -> None:
            super().setup()
            self.rfile.close()  # the file StreamRequestHandler made; its reference would keep the socket open
            self.rfile = io.BufferedReader(
                DeadlineSocketReader(self.connection, time.monotonic() + REQUEST_DEADLINE_SECONDS)
            )

        def _request_was_read(self) -> None:
            """The request is in: the answer is sent with the ordinary per-send timeout."""
            self.connection.settimeout(CONNECTION_TIMEOUT_SECONDS)

        def parse_request(self) -> bool:
            """http.server's parsing, without HTTP/0.9: a request line without a version is refused."""
            if not super().parse_request():
                return False
            if self.request_version == HTTP_0_9:
                self.send_error(HTTPStatus.BAD_REQUEST, "request line without an HTTP version")
                return False
            return True

        def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
            """http.server's own refusals (a malformed request line or header, an unknown method): a short answer with
            the security headers, one log line, and the connection closed."""
            self._request_was_read()
            if self.request_version == HTTP_0_9:  # http.server would send the body alone, without status or headers
                self.request_version = "HTTP/1.0"
            try:
                status = HTTPStatus(code)
            except ValueError:
                status = HTTPStatus.BAD_REQUEST
            LOGGER.info(
                "dashboard %s: refused a request: %d %s",
                self.client_address[0],
                status.value,
                (message or status.phrase)[:80].translate(CONTROL_CHARACTER_ESCAPES),
            )
            self._send(
                status,
                f"{status.value} {status.phrase}\n".encode("ascii"),
                "text/plain; charset=utf-8",
                self.command != "HEAD" and status.value >= 200 and status not in (204, 304),
                close_connection=True,
            )

        def do_GET(self) -> None:
            self._request_was_read()
            self._respond(include_body=True)

        def do_HEAD(self) -> None:
            self._request_was_read()
            self._respond(include_body=False)

        def _respond(self, *, include_body: bool) -> None:
            if not self._host_is_allowed():
                self._send(HTTPStatus.MISDIRECTED_REQUEST, b"unknown host\n", "text/plain; charset=utf-8", include_body)
                return
            parsed_url = urllib.parse.urlsplit(self.path)
            if parsed_url.path in STATIC_FILES:
                file_name, content_type = STATIC_FILES[parsed_url.path]
                body = (
                    resources.files("paperwatch.interfaces.dashboard")
                    .joinpath("static", *file_name.split("/"))
                    .read_bytes()
                )
                self._send(HTTPStatus.OK, body, content_type, include_body)
            elif parsed_url.path == "/api/snapshot":
                self._send_snapshot(parsed_url.query, include_body)
            elif parsed_url.path.startswith(API_PREFIX):
                self._send_answer(
                    dashboard_api.answer_get(parsed_url.path, parsed_url.query, self._viewer()), include_body
                )
            elif parsed_url.path == "/healthz":
                self._send(HTTPStatus.OK, b"ok\n", "text/plain; charset=utf-8", include_body)
            else:
                self._send(HTTPStatus.NOT_FOUND, b"not found\n", "text/plain; charset=utf-8", include_body)

        def _send_snapshot(self, query: str, include_body: bool) -> None:
            try:
                hours_values = urllib.parse.parse_qs(query, max_num_fields=30).get("hours", [])
                history_hours = float(hours_values[0]) if hours_values and len(hours_values[0]) <= 20 else None
            except ValueError:
                history_hours = None

            def snapshot() -> dict[str, Any]:
                snapshot_data: dict[str, Any] = json.loads(snapshot_provider.snapshot_json(history_hours))
                return snapshot_data

            self._send_answer(dashboard_api.answer_snapshot(snapshot, self._viewer()), include_body)

        def _viewer(self) -> Viewer:
            """Who sent this request; a viewer when the operator's token file cannot be read (logged)."""
            try:
                return dashboard_api.authenticator.viewer_for(self._connection_ends(), self.headers)
            except PaperwatchError as failure:
                LOGGER.warning("dashboard: cannot check the operator's session: %s", failure)
                return ANONYMOUS_VIEWER

        def _connection_ends(self) -> ConnectionEnds:
            local = self.connection.getsockname()
            return ConnectionEnds(
                peer_address=str(self.client_address[0]),
                peer_port=int(self.client_address[1]),
                local_address=str(local[0]),
                local_port=int(local[1]),
            )

        def _host_is_allowed(self) -> bool:
            host_header = (self.headers.get("Host") or "").strip().lower()
            if host_header.startswith("["):  # [::1]:8765
                host_name = host_header[1 : host_header.find("]")] if "]" in host_header else host_header
            else:
                host_name = host_header.rsplit(":", 1)[0] if host_header.count(":") == 1 else host_header
            return host_name.rstrip(".") in allowed_host_names

        def _send(
            self,
            status: HTTPStatus,
            body: bytes,
            content_type: str,
            include_body: bool,
            *,
            set_cookie: str | None = None,
            close_connection: bool = False,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            for header_name, header_value in SECURITY_HEADERS.items():
                self.send_header(header_name, header_value)
            if set_cookie is not None:
                self.send_header("Set-Cookie", set_cookie)
            if close_connection:  # a refused write whose body was never read must not be parsed as a next request
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            if include_body:
                self.wfile.write(body)

        def _send_answer(self, answer: ApiAnswer, include_body: bool = True, *, close_connection: bool = False) -> None:
            body = json.dumps(answer.body, ensure_ascii=False, default=str).encode("utf-8")
            self._send(
                answer.status,
                body,
                "application/json; charset=utf-8",
                include_body,
                set_cookie=answer.set_cookie,
                close_connection=close_connection,
            )

        def _request_scheme(self) -> str:
            """https when `tailscale serve` (a proxy on loopback in front of a loopback-only server) says so."""
            forwarded_protocols = self.headers.get_all("X-Forwarded-Proto") or []
            if (
                listens_on_loopback_only
                and is_loopback_address(self.client_address[0])
                and [protocol.strip().lower() for protocol in forwarded_protocols] == ["https"]
            ):
                return "https"
            return "http"

        def do_POST(self) -> None:
            if not self._host_is_allowed():
                self._send(
                    HTTPStatus.MISDIRECTED_REQUEST,
                    b"unknown host\n",
                    "text/plain; charset=utf-8",
                    True,
                    close_connection=True,
                )
                return
            path = urllib.parse.urlsplit(self.path).path
            if path not in WRITE_PATHS:
                self._send(
                    HTTPStatus.METHOD_NOT_ALLOWED,
                    b"read-only\n",
                    "text/plain; charset=utf-8",
                    True,
                    close_connection=True,
                )
                return
            scheme = self._request_scheme()
            try:
                body_length = check_write_headers(
                    self.headers, expected_origin=f"{scheme}://{(self.headers.get('Host') or '').strip()}"
                )
                viewer = self._viewer()
                if path != "/api/v1/session":
                    check_operator(viewer, self.headers)
                body = parse_json_object(self._read_body(body_length))
                self._request_was_read()
            except ApiRefusal as refusal:
                self._send_answer(ApiAnswer(refusal.status, refusal.as_json()), close_connection=True)
                return
            except (TimeoutError, OSError):
                self.close_connection = True
                return
            if path == "/api/v1/requests":
                self._send_answer(dashboard_api.post_request(body, viewer))
            elif path == "/api/v1/session":
                self._send_answer(dashboard_api.sign_in(body, secure=scheme == "https"))
            else:
                self._send_answer(dashboard_api.sign_out(viewer, secure=scheme == "https"))

        def _read_body(self, body_length: int) -> bytes:
            body = self.rfile.read(body_length)
            if len(body) != body_length:  # the client ended its side early
                raise ApiRefusal(
                    HTTPStatus.BAD_REQUEST, "malformed_body", "the body is shorter than its Content-Length"
                )
            return body

        def do_PUT(self) -> None:
            self._send(
                HTTPStatus.METHOD_NOT_ALLOWED,
                b"not allowed\n",
                "text/plain; charset=utf-8",
                True,
                close_connection=True,
            )

        do_DELETE = do_PATCH = do_OPTIONS = do_PUT

        def log_message(self, format_text: str, *arguments: Any) -> None:
            """The request line comes from the client: control characters are logged as visible escapes."""
            if LOGGER.isEnabledFor(logging.DEBUG):
                message = (format_text % arguments).translate(CONTROL_CHARACTER_ESCAPES)
                LOGGER.debug("dashboard %s: %s", self.client_address[0], message)

    return DashboardRequestHandler


class ConnectionSlots:
    """At most `total` open connections, and at most `per_address` from one client address."""

    def __init__(self, total: int, per_address: int) -> None:
        self.total = total
        self.per_address = per_address
        self._open_by_address: dict[str, int] = {}
        self._lock = threading.Lock()

    def acquire(self, client_address: str) -> bool:
        with self._lock:
            from_address = self._open_by_address.get(client_address, 0)
            if sum(self._open_by_address.values()) >= self.total or from_address >= self.per_address:
                return False
            self._open_by_address[client_address] = from_address + 1
            return True

    def release(self, client_address: str) -> None:
        with self._lock:
            remaining = self._open_by_address.get(client_address, 0) - 1
            if remaining > 0:
                self._open_by_address[client_address] = remaining
            else:
                self._open_by_address.pop(client_address, None)


class DashboardPortUnavailable(ConfigurationError):
    """The page's port is out of range, taken by another program, or not allowed to this account."""

    def __init__(self, message: str, *, address_in_use: bool, operator_hint: str) -> None:
        super().__init__(message, operator_hint=operator_hint)
        self.address_in_use = address_in_use


def create_dashboard_server(
    app_config: AppConfig,
    *,
    listen_address: str = DEFAULT_LISTEN_ADDRESS,
    port: int = DEFAULT_PORT,
    history_hours: float = DEFAULT_HISTORY_HOURS,
    extra_host_names: tuple[str, ...] = (),
    snapshot_provider: SnapshotProvider | None = None,
    clock: Callable[[], datetime] = utc_now,
) -> ThreadingHTTPServer:
    address = validate_listen_address(listen_address)
    provider = snapshot_provider or SnapshotProvider(app_config, default_history_hours=history_hours)
    authenticator = OperatorAuthenticator(
        app_config.dashboard,
        token_path=operator_token_path(app_config.state_dir),
        listens_on_loopback_only=address.is_loopback,
        clock=clock,
    )
    dashboard_api = DashboardApi(app_config, authenticator=authenticator, snapshot=provider.snapshot_data, clock=clock)
    handler_class = build_request_handler(
        provider,
        build_allowed_host_names(str(address), (*extra_host_names, *app_config.dashboard.allowed_host_names)),
        dashboard_api,
        listens_on_loopback_only=address.is_loopback,
    )
    connection_slots = ConnectionSlots(MAXIMUM_OPEN_CONNECTIONS, MAXIMUM_CONNECTIONS_PER_ADDRESS)

    class DashboardHttpServer(ThreadingHTTPServer):
        address_family = socket.AF_INET6 if address.version == 6 else socket.AF_INET
        daemon_threads = True

        def process_request(self, request: Any, client_address: Any) -> None:
            client = str(client_address[0])
            if not connection_slots.acquire(client):  # too many open connections: drop this one at once
                self.shutdown_request(request)
                return
            try:
                super().process_request(request, client_address)
            except BaseException:
                connection_slots.release(client)
                raise

        def process_request_thread(self, request: Any, client_address: Any) -> None:
            try:
                super().process_request_thread(request, client_address)
            finally:
                connection_slots.release(str(client_address[0]))

        def handle_error(self, request: Any, client_address: Any) -> None:
            """One line, not a traceback: a client that hung up is DEBUG; anything else is a WARNING."""
            failure = sys.exc_info()[1]
            if isinstance(failure, CONNECTION_DROPPED_ERRORS):
                LOGGER.debug("dashboard %s: the connection ended early (%s)", client_address[0], type(failure).__name__)
                return
            LOGGER.warning("dashboard %s: a request failed: %s", client_address[0], type(failure).__name__)
            LOGGER.debug("dashboard request failure", exc_info=failure)

        def server_bind(self) -> None:  # skip http.server's reverse DNS lookup of the listen address
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.socket.bind(self.server_address)
            self.server_name, self.server_port = str(address), self.socket.getsockname()[1]

    if not 0 <= port <= 65535:
        raise DashboardPortUnavailable(
            f"port {port} is not a port number",
            address_in_use=False,
            operator_hint="choose a port from 1 to 65535 (0 picks a free one)",
        )
    try:
        server = DashboardHttpServer((str(address), port), handler_class)
    except OSError as bind_failure:
        in_use = bind_failure.errno == errno.EADDRINUSE
        raise DashboardPortUnavailable(
            f"cannot serve the page on {address} port {port}: {bind_failure.strerror or bind_failure}",
            address_in_use=in_use,
            operator_hint=(
                "another program (perhaps another paperwatch dashboard) is using that port; choose another with "
                "--port, or --port 0 for any free one"
                if in_use
                else "choose another port with --port, or --port 0 for any free one; ports below 1024 need privileges"
            ),
        ) from bind_failure
    server.authenticator = authenticator  # type: ignore[attr-defined]  # for the start-up lines
    return server
