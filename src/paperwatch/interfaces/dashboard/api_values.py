"""What every dashboard API view shares: the request it answers, the viewer, refusals, page cursors, and parameters.

A view reads query parameters only through the functions here, which bound every value (lengths, ranges, enums),
so a hostile or malformed URL gets a 400 with a short reason and never reaches a query unchecked. Stored JSON
(model output, explanations) is parsed and returned as data; nothing here builds HTML, a header, or a path.
"""

from __future__ import annotations

import base64
import binascii
import json
import math
import re
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from http import HTTPStatus
from typing import Any

from paperwatch.config import AppConfig

DEFAULT_PAGE_SIZE = 50
MAXIMUM_PAGE_SIZE = 200
MAXIMUM_CURSOR_CHARACTERS = 300
MAXIMUM_PARAMETER_CHARACTERS = 200
PAPER_ID_PATTERN = re.compile(r"^p_[0-9a-f]{16}$")
REVIEW_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.:-]{1,80}$")
DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
TOPIC_ID_PATTERN = re.compile(r"^tpc_[0-9a-f]{1,64}$")
SAFE_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_.:@/+-]{1,120}$")  # route names, job kinds, components, statuses


class ApiRefusal(Exception):
    """An answer other than 200: the status, a stable code for the page, and a short message (never echoing input
    longer than a few characters)."""

    def __init__(self, status: HTTPStatus, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message

    def as_json(self) -> dict[str, Any]:
        return {"error": {"code": self.code, "message": self.message}}


def is_valid_unicode(text: str) -> bool:
    """Whether `text` can be encoded (JSON can carry lone surrogates such as "\\ud800", which no encoder accepts)."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def holds_only_valid_unicode(value: Any) -> bool:
    """Whether every text in `value` (parsed JSON: keys and values, at any depth) is valid Unicode."""
    if isinstance(value, str):
        return is_valid_unicode(value)
    if isinstance(value, dict):
        return all(holds_only_valid_unicode(key) and holds_only_valid_unicode(item) for key, item in value.items())
    if isinstance(value, list):
        return all(holds_only_valid_unicode(item) for item in value)
    return True


def not_found(message: str) -> ApiRefusal:
    return ApiRefusal(HTTPStatus.NOT_FOUND, "not_found", message)


def bad_parameter(name: str, reason: str) -> ApiRefusal:
    return ApiRefusal(HTTPStatus.BAD_REQUEST, "bad_parameter", f"{name}: {reason}")


@dataclass(frozen=True)
class Viewer:
    """Who is looking. An operator may write; everyone else reads, without private text."""

    operator_login: str | None = None  # a Tailscale login, or 'token' for the operator token
    sign_in_method: str | None = None  # tailscale | token
    session_expires_at: datetime | None = None  # token sessions only
    csrf_token: str | None = None  # the session's secret: X-Paperwatch-Csrf of every operator request
    session_nonce: str | None = None  # token sessions only: which session sign-out ends
    # A request proved to come from a configured Tailscale login, but without the secret: a viewer, whose session
    # answer offers the secret so that the page can send it from then on.
    identity_secret_offer: str | None = None

    @property
    def is_operator(self) -> bool:
        return self.operator_login is not None

    @property
    def requested_by(self) -> str:
        """The author recorded with a change: 'dashboard:<login>' (the convention of `created_by` columns)."""
        return f"dashboard:{self.operator_login}"


ANONYMOUS_VIEWER = Viewer()


@dataclass(frozen=True)
class ApiRequest:
    """One GET of the API, as a view sees it. `connection` is the main database, opened read-only."""

    connection: sqlite3.Connection
    app_config: AppConfig
    viewer: Viewer
    now: datetime
    query: Mapping[str, list[str]] = field(default_factory=dict)
    path_parameter: str | None = None  # e.g. the date of /api/v1/reports/<date>

    def single(self, name: str) -> str | None:
        values = self.query.get(name, [])
        if not values or values[-1] == "":
            return None
        value = values[-1]
        if len(value) > MAXIMUM_PARAMETER_CHARACTERS:
            raise bad_parameter(name, f"longer than {MAXIMUM_PARAMETER_CHARACTERS} characters")
        return value

    def integer(self, name: str, *, default: int, minimum: int, maximum: int) -> int:
        text = self.single(name)
        if text is None:
            return default
        if not re.fullmatch(r"[0-9]{1,9}", text):
            raise bad_parameter(name, "not a whole number")
        value = int(text)
        if not minimum <= value <= maximum:
            raise bad_parameter(name, f"must be between {minimum} and {maximum}")
        return value

    def page_size(self) -> int:
        return self.integer("limit", default=DEFAULT_PAGE_SIZE, minimum=1, maximum=MAXIMUM_PAGE_SIZE)

    def choice(self, name: str, allowed: tuple[str, ...]) -> str | None:
        text = self.single(name)
        if text is not None and text not in allowed:
            raise bad_parameter(name, "one of " + ", ".join(allowed))
        return text

    def name(self, name: str) -> str | None:
        text = self.single(name)
        if text is not None and not SAFE_NAME_PATTERN.match(text):
            raise bad_parameter(name, "not a valid name")
        return text

    def date(self, name: str) -> str | None:
        text = self.single(name)
        if text is not None and not DATE_PATTERN.match(text):
            raise bad_parameter(name, "a date as YYYY-MM-DD")
        return text

    def cursor(self) -> list[Any] | None:
        text = self.single("cursor")
        return None if text is None else decode_cursor(text)


def encode_cursor(sort_values: list[Any]) -> str:
    """An opaque page cursor: the last row's sort key as base64url JSON."""
    return base64.urlsafe_b64encode(json.dumps(sort_values, separators=(",", ":")).encode("utf-8")).decode("ascii")


def decode_cursor(cursor_text: str) -> list[Any]:
    if len(cursor_text) > MAXIMUM_CURSOR_CHARACTERS or not re.fullmatch(r"[A-Za-z0-9_=-]+", cursor_text):
        raise bad_parameter("cursor", "not a cursor from this API")
    try:
        decoded = json.loads(base64.urlsafe_b64decode(cursor_text.encode("ascii")))
    except (binascii.Error, ValueError, UnicodeDecodeError):
        raise bad_parameter("cursor", "not a cursor from this API") from None
    if not isinstance(decoded, list) or not all(isinstance(item, str | int | float) for item in decoded):
        raise bad_parameter("cursor", "not a cursor from this API")
    return decoded


def page_of[ItemT](rows: list[ItemT], limit: int) -> tuple[list[ItemT], bool]:
    """(the page, whether there is another) from `limit + 1` fetched rows."""
    return rows[:limit], len(rows) > limit


def parsed_json(json_text: str | None) -> Any:
    """Stored JSON as data; unparseable text (which a valid database never holds) as None."""
    if json_text is None:
        return None
    try:
        return json.loads(json_text)
    except ValueError:
        return None


SQLITE_INTEGER_RANGE = range(-(2**63), 2**63)


def _fits_the_cursor_type(value: Any, expected: type) -> bool:
    """`value` is of `expected` and can be bound in SQLite: no bool for int, integers in the signed 64-bit range, and
    finite floats (a forged cursor can hold 10**400 or Infinity)."""
    if isinstance(value, bool):
        return False
    if expected is float:
        return isinstance(value, float) and math.isfinite(value)
    if not isinstance(value, expected):
        return False
    return not isinstance(value, int) or value in SQLITE_INTEGER_RANGE


def require_table_cursor(cursor: list[Any] | None, *types: type) -> list[Any] | None:
    """The cursor if its values have the expected types and can be bound, else a 400."""
    if cursor is None:
        return None
    if len(cursor) != len(types) or not all(
        _fits_the_cursor_type(value, expected) for value, expected in zip(cursor, types, strict=True)
    ):
        raise bad_parameter("cursor", "does not belong to this list")
    return cursor
