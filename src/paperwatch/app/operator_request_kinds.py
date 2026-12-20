"""The requests an operator may make from the dashboard, and how a request's payload is checked.

A payload is checked twice: by the dashboard when it is posted (so the page can show the error at once), and again
by the pipeline when it is applied. Checking is pure (no database): unknown fields, wrong types, and values outside
the limits the command line enforces are refused. Whether the topic or paper exists is decided when applying, by the
same functions `paperwatch topic ...` and `paperwatch feedback ...` use.

The dashboard offers no way to name seed library sources (Zotero collections, CSL JSON files): those name files and
accounts on the server and stay with the command line.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from paperwatch.core.errors import ConfigurationError, TopicChangeRejected
from paperwatch.storage.paper_feedback import FeedbackVerdict
from paperwatch.topics.paper_feedback_operations import MAXIMUM_FEEDBACK_NOTE_CHARACTERS
from paperwatch.topics.topic_validation import (
    normalize_public_phrase,
    validate_arxiv_categories,
    validate_change_note,
    validate_expiry_date,
    validate_priority,
    validate_question,
    validate_topic_key,
)

PAPER_ID_PATTERN = re.compile(r"^p_[0-9a-f]{16}$")
MAXIMUM_LIST_ITEMS = 50
MAXIMUM_PHRASE_CHARACTERS = 200
MAXIMUM_PAYLOAD_CHARACTERS = 16_000


class OperatorRequestRefused(ConfigurationError):
    """A dashboard request that is malformed or names something that cannot be changed; nothing was written."""

    failed_component = "dashboard requests"


class OperatorRequestKind(StrEnum):
    TOPIC_ADD = "topic_add"
    TOPIC_EDIT = "topic_edit"
    TOPIC_PAUSE = "topic_pause"
    TOPIC_RESUME = "topic_resume"
    TOPIC_ARCHIVE = "topic_archive"
    TOPIC_REPLACE = "topic_replace"
    TOPIC_SET_PRIORITY = "topic_set_priority"
    TOPIC_SET_EXPIRY = "topic_set_expiry"
    PHRASE_ADD = "phrase_add"
    PHRASE_APPROVE = "phrase_approve"
    PHRASE_REJECT = "phrase_reject"
    PHRASE_RETIRE = "phrase_retire"
    PAPER_FEEDBACK = "paper_feedback"
    PAPER_READ_NEXT = "paper_read_next"


@dataclass(frozen=True)
class OperatorRequest:
    """A checked request: its kind and its payload with every value normalized (what the inbox stores)."""

    kind: OperatorRequestKind
    payload: Mapping[str, Any]

    def payload_json(self) -> str:
        return json.dumps(dict(self.payload), ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    @property
    def topic_key(self) -> str | None:
        topic_key = self.payload.get("topic_key")
        return topic_key if isinstance(topic_key, str) else None


# Field checkers: (the raw JSON value, the topic key for messages) -> the normalized value, or raise.
FieldChecker = Callable[[Any, str], Any]


def _text(value: Any, field_name: str, maximum_characters: int) -> str:
    if not isinstance(value, str):
        raise OperatorRequestRefused(f"{field_name} must be text")
    if len(value) > maximum_characters:
        raise OperatorRequestRefused(f"{field_name} is longer than {maximum_characters} characters")
    if any(ord(character) < 32 and character not in "\n\t" for character in value):
        raise OperatorRequestRefused(f"{field_name} contains control characters")
    return value


def _check_topic_key(value: Any, _topic_key: str) -> str:
    return validate_topic_key(_text(value, "topic_key", 64))


def _check_question(value: Any, topic_key: str) -> str:
    return validate_question(topic_key, _text(value, "question", 4000))


def _check_change_note(value: Any, _topic_key: str) -> str:
    return validate_change_note(_text(value, "change_note", 500))


def _check_text_list(value: Any, field_name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or len(value) > MAXIMUM_LIST_ITEMS:
        raise OperatorRequestRefused(f"{field_name} must be a list of at most {MAXIMUM_LIST_ITEMS} texts")
    return tuple(_text(item, field_name, MAXIMUM_PHRASE_CHARACTERS) for item in value)


def _check_categories(value: Any, topic_key: str) -> list[str]:
    return list(validate_arxiv_categories(topic_key, _check_text_list(value, "arxiv_categories")))


def _check_phrases(value: Any, topic_key: str) -> list[str]:
    return [normalize_public_phrase(topic_key, phrase) for phrase in _check_text_list(value, "public_queries")]


def _check_phrase(value: Any, topic_key: str) -> str:
    return normalize_public_phrase(topic_key, _text(value, "phrase", MAXIMUM_PHRASE_CHARACTERS))


def _check_priority(value: Any, topic_key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise OperatorRequestRefused("priority must be a number")
    return validate_priority(topic_key, float(value))


def _check_expiry(value: Any, topic_key: str) -> str | None:
    if value is None:
        return None
    return validate_expiry_date(topic_key, _text(value, "expires_on", 10))


def _check_paper_id(value: Any, _topic_key: str) -> str:
    paper_id = _text(value, "paper_id", 18)
    if not PAPER_ID_PATTERN.match(paper_id):
        raise OperatorRequestRefused("paper_id must be an internal paper id (p_ and 16 hex digits)")
    return paper_id


def _check_verdict(value: Any, _topic_key: str) -> str:
    verdicts = [verdict.value for verdict in FeedbackVerdict]
    if value not in verdicts:
        raise OperatorRequestRefused("verdict must be one of " + ", ".join(verdicts))
    return str(value)


def _check_note(value: Any, _topic_key: str) -> str | None:
    return None if value is None else _text(value, "note", MAXIMUM_FEEDBACK_NOTE_CHARACTERS)


def _check_optional_topic_key(value: Any, topic_key: str) -> str | None:
    return None if value is None else _check_topic_key(value, topic_key)


@dataclass(frozen=True)
class FieldRule:
    checker: FieldChecker
    required: bool = False


_TOPIC = {"topic_key": FieldRule(_check_topic_key, required=True)}
_NOTE = {"change_note": FieldRule(_check_change_note)}
_PHRASE = {**_TOPIC, "phrase": FieldRule(_check_phrase, required=True)}
_NEW_TOPIC_CONTENT = {
    "question": FieldRule(_check_question),
    "arxiv_categories": FieldRule(_check_categories),
    "public_queries": FieldRule(_check_phrases),
    "priority": FieldRule(_check_priority),
    "expires_on": FieldRule(_check_expiry),
    **_NOTE,
}

FIELD_RULES: dict[OperatorRequestKind, dict[str, FieldRule]] = {
    OperatorRequestKind.TOPIC_ADD: {**_TOPIC, **_NEW_TOPIC_CONTENT},
    OperatorRequestKind.TOPIC_EDIT: {
        **_TOPIC,
        "question": FieldRule(_check_question),
        "arxiv_categories": FieldRule(_check_categories),
        **_NOTE,
    },
    OperatorRequestKind.TOPIC_PAUSE: {**_TOPIC, **_NOTE},
    OperatorRequestKind.TOPIC_RESUME: {**_TOPIC, **_NOTE},
    OperatorRequestKind.TOPIC_ARCHIVE: {**_TOPIC, **_NOTE},
    OperatorRequestKind.TOPIC_REPLACE: {
        **_TOPIC,
        "new_topic_key": FieldRule(_check_optional_topic_key),
        **_NEW_TOPIC_CONTENT,
    },
    OperatorRequestKind.TOPIC_SET_PRIORITY: {**_TOPIC, "priority": FieldRule(_check_priority, required=True)},
    OperatorRequestKind.TOPIC_SET_EXPIRY: {**_TOPIC, "expires_on": FieldRule(_check_expiry, required=True)},
    OperatorRequestKind.PHRASE_ADD: _PHRASE,
    OperatorRequestKind.PHRASE_APPROVE: _PHRASE,
    OperatorRequestKind.PHRASE_REJECT: _PHRASE,
    OperatorRequestKind.PHRASE_RETIRE: _PHRASE,
    OperatorRequestKind.PAPER_FEEDBACK: {
        "paper_id": FieldRule(_check_paper_id, required=True),
        "verdict": FieldRule(_check_verdict, required=True),
        "topic_key": FieldRule(_check_optional_topic_key),
        "note": FieldRule(_check_note),
    },
    OperatorRequestKind.PAPER_READ_NEXT: {"paper_id": FieldRule(_check_paper_id, required=True)},
}


def parse_operator_request(kind_text: object, payload: object) -> OperatorRequest:
    """Check a request (module docstring). Raises OperatorRequestRefused with a message for the operator."""
    if not isinstance(kind_text, str) or kind_text not in {kind.value for kind in OperatorRequestKind}:
        raise OperatorRequestRefused(
            "unknown request kind", operator_hint="kinds: " + ", ".join(kind.value for kind in OperatorRequestKind)
        )
    kind = OperatorRequestKind(kind_text)
    if not isinstance(payload, dict):
        raise OperatorRequestRefused("the payload must be a JSON object")
    rules = FIELD_RULES[kind]
    unknown_fields = sorted(set(payload) - set(rules))
    if unknown_fields:
        raise OperatorRequestRefused(
            f"{kind.value} has no {'field' if len(unknown_fields) == 1 else 'fields'} {', '.join(name[:40] for name in unknown_fields[:5])}",
            operator_hint="fields: " + ", ".join(sorted(rules)),
        )
    missing_fields = sorted(name for name, rule in rules.items() if rule.required and name not in payload)
    if missing_fields:
        raise OperatorRequestRefused(f"{kind.value} needs {', '.join(missing_fields)}")
    raw_topic_key = payload.get("topic_key")
    topic_key_for_messages = raw_topic_key if isinstance(raw_topic_key, str) and len(raw_topic_key) <= 64 else "topic"
    try:
        normalized = {name: rules[name].checker(value, topic_key_for_messages) for name, value in payload.items()}
    except TopicChangeRejected as rejection:
        raise OperatorRequestRefused(str(rejection), operator_hint=rejection.operator_hint) from None
    if kind is OperatorRequestKind.TOPIC_EDIT and not {"question", "arxiv_categories"} & set(normalized):
        raise OperatorRequestRefused("topic_edit needs a new question or new arxiv_categories")
    request = OperatorRequest(kind, normalized)
    if len(request.payload_json()) > MAXIMUM_PAYLOAD_CHARACTERS:
        raise OperatorRequestRefused(f"the payload is longer than {MAXIMUM_PAYLOAD_CHARACTERS} characters")
    return request
