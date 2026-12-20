"""An identifier cannot reach another path at a provider: a DOI with dot segments is refused when it is normalized,
and the gateway refuses any request path with a dot segment, for every operation, before it checks the rule."""

from __future__ import annotations

import httpx
import pytest

from paperwatch.core.errors import SourceAccessDenied, SourceInputError
from paperwatch.core.scholarly_identifiers import normalize_identifier
from paperwatch.providers.provider_gateway import _require_request_within_rule
from paperwatch.providers.provider_requests import ProviderRequest, build_get_work_request
from paperwatch.providers.provider_rules import load_provider_access_rules


@pytest.mark.parametrize(
    ("scheme", "value"),
    [
        ("doi", "10.1234/../../authors/A123"),
        ("doi", "10.1234/x/../../../institutions"),
        ("doi", "https://doi.org/10.1234/%2e%2e/%2e%2e/sources"),
        ("doi", "10.1234/./x"),
        ("doi", "10.1234/x/.."),
        ("doi", "doi:10.1234/%2E/x"),
    ],
)
def test_a_doi_with_a_dot_segment_is_refused_when_normalized(scheme, value):
    with pytest.raises(SourceInputError, match="segment"):
        normalize_identifier(scheme, value)


@pytest.mark.parametrize("value", ["10.1000/abc..def", "10.1000/a.b/c.d", "10.48550/arxiv.2401.01234"])
def test_a_doi_with_dots_inside_its_segments_stays_valid(value):
    assert normalize_identifier("doi", value).value == value


def test_the_path_checked_for_a_valid_doi_is_the_path_the_http_client_sends():
    request = build_get_work_request(normalize_identifier("doi", "10.1000/a.b/c.d"))
    assert httpx.URL(f"https://api.openalex.org{request.path}").raw_path.decode() == request.path


@pytest.mark.parametrize("dot_segment", ["..", ".", "%2e%2e", "%2E", ".%2e"])
def test_the_gateway_refuses_a_dot_segment_in_the_path_of_every_operation(dot_segment):
    rules = load_provider_access_rules()
    checked_operations = 0
    for provider_name, provider_rule in rules.providers.items():
        for operation, operation_rule in provider_rule.operations.items():
            request = ProviderRequest(
                provider_name,
                operation,
                f"/works/{dot_segment}/authors/A1",
                json_body=(("ids", ("x",)),) if operation_rule.method == "POST" else (),
            )
            with pytest.raises(SourceAccessDenied):
                _require_request_within_rule(request, operation_rule)
            checked_operations += 1
    assert checked_operations > 5


def test_the_gateway_refuses_a_dot_segment_even_where_the_path_pattern_would_match():
    """The OpenAlex get_work pattern allows '.' and '/', so only the dot-segment check stops this path."""
    operation_rule = load_provider_access_rules().operation_rule("openalex", "get_work")
    dotted_path = "/works/doi:10.1234/../../authors/a1"
    assert operation_rule.path_pattern.fullmatch(dotted_path)
    with pytest.raises(SourceAccessDenied, match="segment"):
        _require_request_within_rule(ProviderRequest("openalex", "get_work", dotted_path), operation_rule)
