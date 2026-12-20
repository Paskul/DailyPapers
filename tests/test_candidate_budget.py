"""The candidate safety limit of a run counts provider routes and leaves the operator's own inputs unbounded."""

from __future__ import annotations

from paperwatch.config import CollectionSettings
from paperwatch.core.discovery_routes import RouteKind
from paperwatch.pipeline.candidate_budget import CandidateAdmissionBudget


def test_the_candidate_limit_counts_provider_routes_per_run_and_leaves_seeds_and_references_unbounded():
    budget = CandidateAdmissionBudget(run_safety_limit=10)
    budget.record_route_admissions("arxiv-feed:cs.AI", 4)
    budget.record_route_admissions("history:q", 3)
    budget.record_route_admissions("openalex-citing:pap_1", 2)
    budget.record_route_admissions("zotero-seed:ABCDEFGH", 50)  # the operator's own library: not counted
    assert budget.remaining_for_route("openalex-semantic:q") == 1
    assert budget.remaining_for(RouteKind.REFERENCE) > 1_000_000
    budget.record_cut("arxiv-feed:cs.AI", 7)
    assert "candidate_safety_limit_per_run = 10" in budget.describe_cuts()[0]
    assert "4 current, 3 historical, 2 expansion" in budget.describe()
    assert CollectionSettings().candidate_safety_limit_per_run == 20000
