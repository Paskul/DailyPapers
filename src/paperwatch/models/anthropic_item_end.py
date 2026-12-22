"""Keeps the arrays of a structured answer whole on models later than Claude 5.5.

There, an array may stop after its first item when the last property of each item is long free text
(platform.claude.com/docs/en/build-with-claude/structured-outputs/later-models). Most role answers are such arrays, and
a missing finding or result would pass every host check. The remedy the documentation gives is a short required
property listed after the text. Only the hosted request gets it: the role schemas, their prompt versions and what local
models see stay as they are, and the property is removed from the answer before anything reads it.
"""

from __future__ import annotations

import json
from typing import Any

ITEM_END_KEY = "end_of_item"  # no role schema has a property of this name (tests/test_anthropic_item_end.py)
ITEM_END_SCHEMA = {"type": "string", "enum": ["end"]}


def with_item_end_property(schema: Any) -> Any:
    """A copy of `schema` in which every object that is an array's item requires ITEM_END_KEY as its last property."""
    if isinstance(schema, list):
        return [with_item_end_property(member) for member in schema]
    if not isinstance(schema, dict):
        return schema
    copied = {keyword: with_item_end_property(value) for keyword, value in schema.items()}
    items = copied.get("items")
    if copied.get("type") == "array" and isinstance(items, dict) and "properties" in items:
        items["properties"] = {**items["properties"], ITEM_END_KEY: dict(ITEM_END_SCHEMA)}
        items["required"] = [*items.get("required", []), ITEM_END_KEY]
    return copied


def without_item_end_property(answer_text: str) -> str:
    """The answer without any ITEM_END_KEY. A text that holds none, or is not JSON, is returned unchanged."""
    if ITEM_END_KEY not in answer_text:
        return answer_text
    try:
        answer = json.loads(answer_text)
    except json.JSONDecodeError:
        return answer_text  # roles/base.py reports it
    return json.dumps(_without_key(answer), ensure_ascii=False)


def _without_key(value: Any) -> Any:
    if isinstance(value, list):
        return [_without_key(member) for member in value]
    if isinstance(value, dict):
        return {key: _without_key(member) for key, member in value.items() if key != ITEM_END_KEY}
    return value
