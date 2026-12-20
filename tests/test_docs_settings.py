"""Every setting the loader reads must be documented in the configuration template and the README.

The template documents a key either as a line of its own (`key = value`) or, for optional tables such as
[models.<name>], as a commented example (`# key = value`). The README's configuration reference names every table.
"""

from __future__ import annotations

import dataclasses
import re
import typing
from pathlib import Path

from paperwatch.config.app_config import KNOWN_SECTIONS, AppConfig

REPOSITORY = Path(__file__).parent.parent
TEMPLATE = REPOSITORY / "src" / "paperwatch" / "config" / "templates" / "config.toml"
README = REPOSITORY / "README.md"
TEMPLATE_KEY = re.compile(r"^#?\s*([a-z_0-9]+)\s*=", flags=re.MULTILINE)
# AppConfig fields that are not settings tables of their own name.
NOT_A_TABLE = {"home_dir", "role_limits", "named_models", "triage"}


def _section_classes() -> dict[str, type]:
    hints = typing.get_type_hints(AppConfig)
    classes: dict[str, type] = {}
    for config_field in dataclasses.fields(AppConfig):
        field_type = hints[config_field.name]
        arguments = typing.get_args(field_type)
        section_class = arguments[-1] if arguments else field_type
        if dataclasses.is_dataclass(section_class):
            classes[config_field.name] = typing.cast(type, section_class)
    return classes


def test_every_key_the_loader_reads_is_documented_in_the_template() -> None:
    documented = set(TEMPLATE_KEY.findall(TEMPLATE.read_text()))
    undocumented = {
        f"{section}.{setting.name}"
        for section, section_class in _section_classes().items()
        for setting in dataclasses.fields(section_class)
        if setting.name not in documented
    }
    assert not undocumented, sorted(undocumented)


def test_every_table_is_in_the_template_and_the_readme_reference() -> None:
    template = TEMPLATE.read_text()
    readme = README.read_text()
    reference = readme[readme.index("\n## Configuration\n") : readme.index("\n## Troubleshooting\n")]
    for table in sorted(KNOWN_SECTIONS) + ["screening.triage"]:
        heading = f"[{table}.<name>]" if table in ("models", "roles") else f"[{table}]"
        assert heading in reference, heading
        assert re.search(rf"^#? ?\[{re.escape(table)}[\].]", template, flags=re.MULTILINE), table


def test_the_loader_tables_and_the_section_classes_agree() -> None:
    tables = set(_section_classes()) - NOT_A_TABLE
    assert tables <= KNOWN_SECTIONS
    assert KNOWN_SECTIONS - tables == {"models", "roles"}
