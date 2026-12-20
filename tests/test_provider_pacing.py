"""The spacing of requests to OpenAlex follows the provider rules."""

from __future__ import annotations


def test_openalex_pdf_downloads_are_spaced_more_widely_than_metadata_requests():
    from paperwatch.providers.provider_rules import load_provider_access_rules

    rules = load_provider_access_rules()
    assert rules.operation_rule("openalex", "get_text").minimum_seconds_between_requests == 1.5
    assert rules.operation_rule("openalex", "search").minimum_seconds_between_requests is None
    assert rules.provider_rule("openalex").minimum_seconds_between_requests == 0.2
