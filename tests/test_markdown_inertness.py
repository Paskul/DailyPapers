"""Untrusted text written into notes and reports stays inert Markdown: no live link, no escape sequence, no text
reordered or hidden, no Obsidian comment."""

from __future__ import annotations

import pytest

from paperwatch.rendering.notes import render_code_span
from paperwatch.security.markdown_safety import escape_untrusted_inline_text


@pytest.mark.parametrize(
    "untrusted_text",
    [
        "see _https://evil.example/x",
        "see *https://evil.example",
        "see ~https://evil.example",
        "x(https://evil.example)",
        "aaaaaaaaaaaaaaaaaaaahttps://evil.example",
        "see _www.evil.example/x",
        "x(www.evil.example)",
        "Visitwww.evil.example",
    ],
)
def test_every_web_address_is_defanged_whatever_character_stands_before_it(untrusted_text):
    escaped = escape_untrusted_inline_text(untrusted_text)
    assert "://" not in escaped
    assert "www." not in escaped.lower()


@pytest.mark.parametrize(
    "untrusted_text", ["mail attacker@evil.example", "_a.b+c@mail.evil.example)", "mailto:x@y.example"]
)
def test_bare_email_addresses_are_defanged_so_no_viewer_autolinks_them(untrusted_text):
    escaped = escape_untrusted_inline_text(untrusted_text)
    assert "[@]" in escaped.replace("\\", "")
    assert "@evil" not in escaped and "@mail" not in escaped and "@y" not in escaped


@pytest.mark.parametrize(
    "hidden_character",
    ["\x1b", "\x07", "\r", "\x9b", "\u202e", "\u2066", "\u200b", "\u200f", "\u2028", "\ufeff"],
)
def test_model_and_pdf_text_loses_control_and_text_reordering_characters(hidden_character):
    untrusted_text = f"before{hidden_character}]0;title{hidden_character}after"
    escaped = escape_untrusted_inline_text(untrusted_text)
    assert hidden_character not in escaped
    assert all(character.isprintable() for character in escaped)
    assert all(character.isprintable() for character in render_code_span(untrusted_text))


def test_two_percent_signs_from_untrusted_text_cannot_open_an_obsidian_comment():
    report_text = (
        escape_untrusted_inline_text("Hidden %% from here") + " other paper " + escape_untrusted_inline_text("%%")
    )
    assert "%%" not in report_text
    assert (
        escape_untrusted_inline_text("Accuracy rose by 12% on 3% of queries") == "Accuracy rose by 12% on 3% of queries"
    )


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Attention Is All You Need", "Attention Is All You Need"),
        (
            "Self-RAG: Learning to Retrieve, Generate, and Critique",
            "Self-RAG: Learning to Retrieve, Generate, and Critique",
        ),
        ("Q&A at 95% accuracy", "Q&amp;A at 95% accuracy"),
        ("Café: naïve Bayes for e-mail routing", "Café: naïve Bayes for e-mail routing"),
        ("Data at https://example.org/data", "Data at https\\[:\\]//example.org/data"),
    ],
)
def test_ordinary_titles_stay_readable(title, expected):
    assert escape_untrusted_inline_text(title) == expected
