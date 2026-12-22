"""`paperwatch explain PAPER [--topic KEY]`: why a paper ranks where it does, and why it was promoted.

Prints only what is stored, never recomputing: each topic's signals, fused score and fusion
(`candidate_topic_scores`), the promotion's reason with the selecting topic's signals, weights and rank
(`paper_promotions.explanation_json`; older versions also had a diversity step, which is still shown for the papers
they promoted), each topic's learned-fusion decision, how many of the topic's
best-ranked candidates cite the paper (`core_reference_parents` and their stored reference lists), whether the paper was
scored on its title only and noted instead of read (`title_only_notes`). Runs under the
no-network egress policy. Titles are untrusted text; control characters are removed before printing.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping

from paperwatch.app.context import AppContext
from paperwatch.core.discovery_routes import core_reference_route
from paperwatch.core.ranking_signals import RANKING_SIGNALS
from paperwatch.interfaces.cli.commands.feedback_command import printable_text
from paperwatch.interfaces.cli.commands.triage_status import print_pair_triage
from paperwatch.pipeline.screening.title_only_notes import describe_note_reason, describe_title_only_comparison
from paperwatch.storage.catalog import load_discovery_routes, load_paper
from paperwatch.storage.core_references import load_core_reference_count_of_paper
from paperwatch.storage.promotion_exclusions import load_stored_exclusion
from paperwatch.storage.ranking_store import (
    StoredPairExplanation,
    StoredPromotionExplanation,
    load_fusion_fit,
    load_pair_explanations,
    load_promotion_explanation,
)
from paperwatch.storage.title_only_notes import load_note
from paperwatch.topics.paper_feedback_operations import resolve_paper_reference


def describe_standard_value(value: float) -> str:
    """A standard score in words: "1.8 standard deviations above the pool's mean"."""
    if abs(value) < 0.05:
        return "at the pool's mean"
    return f"{abs(value):.1f} standard deviations {'above' if value > 0 else 'below'} the pool's mean"


def describe_core_reference_count(citing_candidates: int, best_candidate_count: int, added_by_the_route: bool) -> str:
    """Why the discovery evidence counts the paper's citations (pipeline/screening/discovery_evidence.py), and
    whether the core-references route brought the paper in."""
    return f"referenced by {citing_candidates} of this topic's {best_candidate_count} best-ranked candidates" + (
        " (added to the pool for that reason)" if added_by_the_route else ""
    )


def _number(value: object) -> str:
    return "-" if not isinstance(value, int | float) else f"{value:.3f}"


def run_explain_command(app: AppContext, arguments: argparse.Namespace) -> int:
    paper_id = resolve_paper_reference(app.connection, arguments.paper_reference)
    paper = load_paper(app.connection, paper_id)
    print(f"Paper {paper_id}: {printable_text(paper.title, 100)}")
    exclusion = load_stored_exclusion(app.connection, paper_id)
    if exclusion is not None:
        print(f"Not ranked: {printable_text(exclusion.reason, 160)}")
    pair_explanations = [
        explanation
        for explanation in load_pair_explanations(app.connection, paper_id)
        if arguments.topic_key is None or explanation.topic_key == arguments.topic_key
    ]
    if not pair_explanations:
        print("  No stored screening score (not screened yet, an active seed, or no such topic).")
    for explanation in pair_explanations:
        _print_pair(app, paper_id, explanation)
        print_pair_triage(app.connection, paper_id, explanation.topic_id)
    promotion = load_promotion_explanation(app.connection, paper_id)
    if promotion is None:
        print("Promotion: not promoted")
    else:
        _print_promotion(promotion)
    note = load_note(app.connection, paper_id)
    if note is not None:
        print(f"Noted, not read, at {note.noted_at}: {describe_note_reason(note.note_reason)}")
    return 0


def _print_pair(app: AppContext, paper_id: str, explanation: StoredPairExplanation) -> None:
    topic_label = printable_text(explanation.topic_key, 40)
    fused = (
        f"fused score {_number(explanation.fused_score)} by {explanation.fusion} (ranked {explanation.ranked_at})"
        if explanation.fused_score is not None
        else "no fused score (not in the last ranked pool: promoted, read, or not yet ranked)"
    )
    print(f"Topic {topic_label} ({explanation.topic_status}): {fused}")
    print(f"  raw text score {_number(explanation.unnormalized_score)} (scored {explanation.scored_at})")
    for signal in RANKING_SIGNALS:
        print(f"  {signal.value:<22} {_number(explanation.signal_values.get(signal.value))}")
    if explanation.matched_phrases:
        print(f"  matched phrases: {', '.join(printable_text(phrase, 60) for phrase in explanation.matched_phrases)}")
    if explanation.title_only:
        print(f"  {describe_title_only_comparison(explanation.title_only_candidates_in_pool)}")
    core_reference_count = load_core_reference_count_of_paper(app.connection, paper_id, explanation.topic_id)
    if core_reference_count is not None and core_reference_count[0] > 0:
        added_by_the_route = core_reference_route(explanation.topic_id) in load_discovery_routes(
            app.connection, paper_id
        )
        print(f"  {describe_core_reference_count(*core_reference_count, added_by_the_route)}")
    fit = load_fusion_fit(app.connection, explanation.topic_id)
    if fit is not None:
        print(f"  learned fusion: {fit.decision} ({fit.decision_reason})")


def _print_promotion(promotion: StoredPromotionExplanation) -> None:
    selecting_topic = printable_text(promotion.topic_key, 40) if promotion.topic_key else "-"
    print(
        f"Promotion: {promotion.promotion_reason} at {promotion.promoted_at}, selected for topic {selecting_topic}, "
        f"screening score {_number(promotion.screening_score)}, queued in class {promotion.priority_class}"
    )
    explanation = promotion.explanation
    if not explanation:
        return
    print(
        f"  fusion {explanation.get('fusion')}: rank {explanation.get('rank_in_topic')} of "
        f"{explanation.get('pool_size')} candidates, fused score {_number(explanation.get('fused_score'))}"
    )
    if explanation.get("fusion_note"):
        print(f"  {explanation.get('fusion_note')}")
    standard_value = explanation.get("standard_fused_value")
    if isinstance(standard_value, int | float):
        print(f"  {describe_standard_value(float(standard_value))} (weighted mean of the standardized signals)")
    signals = explanation.get("signals")
    if isinstance(signals, Mapping):
        with_standard = isinstance(standard_value, int | float)
        print(
            f"  {'signal':<22} {'raw':>7} {'pool %':>7}" + (f" {'std':>7}" if with_standard else "") + f" {'weight':>7}"
        )
        for signal in RANKING_SIGNALS:
            values = signals.get(signal.value)
            if isinstance(values, Mapping):
                print(
                    f"  {signal.value:<22} {_number(values.get('raw')):>7} {_number(values.get('percentile')):>7} "
                    + (f"{_number(values.get('standard_score')):>7} " if with_standard else "")
                    + f"{_number(values.get('weight')):>7}"
                )
    if isinstance(explanation.get("diversity"), int | float) and float(explanation["diversity"]) > 0:  # type: ignore[arg-type]
        similar = explanation.get("most_similar_taken_paper_id")
        print(
            f"  diversity {_number(explanation.get('diversity'))}: redundancy {_number(explanation.get('redundancy'))}"
            + (f" (most similar earlier paper {similar})" if similar else "")
            + f", selection value {_number(explanation.get('selection_value'))}"
        )
