"""Every place that parses XML refuses a document type or entity declaration, wherever it stands and in any encoding,
so a provider response or a local source file cannot make expat expand entities."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

from paperwatch.core.errors import SourceResponseRejected
from paperwatch.providers.record_cleaning import parse_untrusted_xml, xml_declares_document_type_or_entities

EXTRACTOR_ENTRYPOINT = Path(__file__).resolve().parents[1] / "deploy" / "extractor" / "extract_text.py"
NESTED_ENTITIES = (
    '<!ENTITY a0 "'
    + "A" * 1000
    + '">'
    + "".join(f'<!ENTITY a{level} "{f"&a{level - 1};" * 10}">' for level in range(1, 6))
)
HOSTILE_DOCUMENTS = {
    "doctype after a long comment": (
        '<?xml version="1.0"?><!--' + " " * 5000 + "--><!DOCTYPE feed [" + NESTED_ENTITIES + "]>"
        "<feed><title>&a3;</title></feed>"
    ).encode(),
    "utf-16 document": (
        '<?xml version="1.0" encoding="UTF-16"?><!DOCTYPE feed [' + NESTED_ENTITIES + "]>"
        "<feed><title>&a3;</title></feed>"
    ).encode("utf-16"),
    "doctype without entities": b'<?xml version="1.0"?><!DOCTYPE feed SYSTEM "http://example.org/x.dtd"><feed/>',
    "lower-case looking doctype after padding": (
        b"<!--" + b"x" * 10_000 + b'--><!DOCTYPE feed [<!ENTITY e "x">]><feed/>'
    ),
}


@pytest.mark.parametrize("label", sorted(HOSTILE_DOCUMENTS))
def test_provider_xml_with_a_declaration_anywhere_is_refused_before_any_expansion(label):
    assert xml_declares_document_type_or_entities(HOSTILE_DOCUMENTS[label])
    with pytest.raises(SourceResponseRejected, match="declares a document type"):
        parse_untrusted_xml(HOSTILE_DOCUMENTS[label], "test feed")


def test_provider_xml_without_declarations_parses_in_any_encoding():
    plain = '<?xml version="1.0"?><feed><title>Caf\u00e9 &amp; &#233;t\u00e9</title></feed>'
    assert parse_untrusted_xml(plain.encode(), "test").findtext("title") == "Caf\u00e9 & \u00e9t\u00e9"
    utf16 = plain.replace('version="1.0"', 'version="1.0" encoding="UTF-16"').encode("utf-16")
    assert parse_untrusted_xml(utf16, "test").findtext("title") == "Caf\u00e9 & \u00e9t\u00e9"


def test_provider_xml_that_is_not_well_formed_is_still_refused():
    with pytest.raises(SourceResponseRejected, match="not well-formed"):
        parse_untrusted_xml(b"<feed><title>open", "test")


def _load_extractor(input_path: Path) -> Any:
    module_spec = importlib.util.spec_from_file_location("paperwatch_extractor_entrypoint_xml", EXTRACTOR_ENTRYPOINT)
    assert module_spec is not None and module_spec.loader is not None
    module: Any = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    module.INPUT_PATH = str(input_path)
    return module


@pytest.mark.parametrize("label", ["doctype after a long comment", "doctype without entities"])
def test_extractor_image_refuses_a_declaration_anywhere_in_a_local_xml_source(tmp_path, capsys, label):
    input_path = tmp_path / "source"
    input_path.write_bytes(HOSTILE_DOCUMENTS[label])
    assert _load_extractor(input_path).main() == 2
    assert "refused" in capsys.readouterr().err


def test_extractor_image_scan_refuses_a_utf16_document_with_entities(tmp_path):
    extractor = _load_extractor(tmp_path / "unused")
    assert extractor.declares_document_type_or_entities(HOSTILE_DOCUMENTS["utf-16 document"])
    assert not extractor.declares_document_type_or_entities(b"<article><p>fine</p></article>")
