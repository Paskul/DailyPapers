"""The short last property that keeps a hosted model's arrays whole (models/anthropic_item_end.py)."""

import importlib
import json
import pkgutil
from typing import Any

import paperwatch.roles
from paperwatch.models.anthropic_item_end import ITEM_END_KEY, with_item_end_property, without_item_end_property
from paperwatch.roles.base import RoleDefinition


def every_role_definition() -> list[RoleDefinition]:
    modules = [
        importlib.import_module(f"paperwatch.roles.{found.name}")
        for found in pkgutil.iter_modules(paperwatch.roles.__path__)
    ]
    return list(
        {
            value.role_name: value
            for module in modules
            for value in vars(module).values()
            if isinstance(value, RoleDefinition)
        }.values()
    )


def object_item_schemas(schema: Any):
    if isinstance(schema, dict):
        items = schema.get("items")
        if schema.get("type") == "array" and isinstance(items, dict) and items.get("type") == "object":
            yield items
        for value in schema.values():
            yield from object_item_schemas(value)


def test_every_array_item_of_every_role_ends_in_the_short_property_and_the_role_schema_is_unchanged():
    checked = 0
    for role in every_role_definition():
        before = json.dumps(role.output_schema)
        assert ITEM_END_KEY not in before
        for items in object_item_schemas(with_item_end_property(role.output_schema)):
            checked += 1
            assert list(items["properties"])[-1] == ITEM_END_KEY == items["required"][-1]
        assert json.dumps(role.output_schema) == before
    assert checked > 10


def test_the_property_is_removed_from_the_answer_and_other_text_is_left_alone():
    answer = {"ratings": [{"reason": "é", ITEM_END_KEY: "end"}, {"evidence": [{"excerpt": "x", ITEM_END_KEY: "end"}]}]}

    assert json.loads(without_item_end_property(json.dumps(answer))) == {
        "ratings": [{"reason": "é"}, {"evidence": [{"excerpt": "x"}]}]
    }
    for untouched in ('{"status":  "ready"}', f'{{"{ITEM_END_KEY}": '):
        assert without_item_end_property(untouched) == untouched
