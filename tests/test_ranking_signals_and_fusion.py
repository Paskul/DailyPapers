"""The ranker beyond text similarity: the four additional signals, the three fusions, the learned fusion's safety
rules, diversity in promotion, and determinism.

Pure functions are tested with hand-made values. End-to-end tests build a home in this process with the hashing test
embedder, so nothing depends on which embedding model is installed.
"""

from __future__ import annotations

import json
import shutil
from datetime import UTC, date, datetime

import numpy as np
import pytest
from conftest import build_in_process_app, topic_id_by_key

from paperwatch.app.context import AppContext
from paperwatch.config import load_app_config
from paperwatch.core.discovery_routes import (
    openalex_citing_route,
    openalex_semantic_route,
    semantic_scholar_recommendation_route,
)
from paperwatch.core.errors import ConfigurationError
from paperwatch.core.paper_records import CollectedPaperRecord
from paperwatch.core.ranking_signals import FUSION_MODES, RANKING_SIGNALS, FusionMode, RankingSignal
from paperwatch.pipeline.screening.candidate_ranking import rank_candidates
from paperwatch.pipeline.screening.citation_prior import CitationEvidence, compute_citation_priors
from paperwatch.pipeline.screening.discovery_evidence import (
    DiscoverySighting,
    TopicDiscoveryLinks,
    compute_discovery_evidence,
)
from paperwatch.pipeline.screening.feedback_similarity import compute_feedback_similarity
from paperwatch.pipeline.screening.learned_fusion import (
    LabelledPaper,
    LabelSource,
    decide_learned_fusion,
    fit_nonnegative_weights,
)
from paperwatch.pipeline.screening.lexical_relevance import (
    build_topic_query_terms,
    compute_lexical_relevance,
    count_document_words,
)
from paperwatch.pipeline.screening.promotion_diversity import RedundancyTracker
from paperwatch.pipeline.screening.promotion_selection import (
    PromotionCandidate,
    PromotionReason,
    SlotsAvailable,
    compute_slots_available,
    select_papers_for_promotion,
)
from paperwatch.pipeline.screening.screening_score import ScreeningSignals, SignalWeights
from paperwatch.pipeline.screening.screening_stage import run_screening_and_promotion, score_active_topic_candidates
from paperwatch.pipeline.screening.signal_fusion import reciprocal_rank_fusion, weighted_fusion
from paperwatch.pipeline.screening.signal_normalization import (
    compute_pool_normalized_scores,
    normalize_topic_signals_within_pool,
)
from paperwatch.roles.fake_answers import build_fake_model_client
from paperwatch.storage.catalog import record_collected_paper
from paperwatch.topics.research_profile import load_active_seed_library_paper_ids

RANKING_MOMENT = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
DEFAULT_WEIGHTS = SignalWeights(0.25, 0.5, 0.0, 0.25, 0.25, 0.1, 0.05)
THREE_SIGNAL_WEIGHTS = SignalWeights(0.5, 0.3, 0.2)


# --------------------------------------------------------------------------------------------------------------------
# Vocabulary and settings
# --------------------------------------------------------------------------------------------------------------------


def test_signal_and_fusion_names_are_listed_in_one_place_and_match_the_signal_fields():
    assert [signal.value for signal in RANKING_SIGNALS] == [
        "question_similarity",
        "seed_similarity",
        "phrase_match_fraction",
        "lexical_relevance",
        "feedback_similarity",
        "discovery_evidence",
        "citation_prior",
    ]
    assert set(FUSION_MODES) == {FusionMode.WEIGHTED, FusionMode.RRF, FusionMode.LEARNED}
    every_signal = ScreeningSignals(0.1, 0.2, 0.3, (), (), 0.4, 0.5, 0.6, 0.7)
    assert [every_signal.value_of(signal) for signal in RANKING_SIGNALS] == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    assert SignalWeights.from_mapping(DEFAULT_WEIGHTS.as_mapping()) == DEFAULT_WEIGHTS


def test_ranking_settings_are_validated(tmp_path):
    for good_line, bad_line in (
        ('fusion = "learned"', 'fusion = "magic"'),
        ("diversity = 0.0", "diversity = 1.0"),
        ("duplicate_similarity = 0.98", "duplicate_similarity = 1.5"),
        ("new_release_rank_window = 2.0", "new_release_rank_window = -1"),
        ("citation_prior_weight = 0.05", "citation_prior_weight = -0.1"),
        ("learned_minimum_labels = 30", "learned_minimum_labels = 10"),  # below twice the per-class minimum
    ):
        app = build_in_process_app(tmp_path / bad_line[:12].replace(" ", "_"))
        config_path = app.config.home_dir / "config.toml"
        config_path.write_text(config_path.read_text().replace(good_line, bad_line))
        with pytest.raises(ConfigurationError):
            load_app_config(app.config.home_dir)
        app.close()


# --------------------------------------------------------------------------------------------------------------------
# Fusion: exact reproduction of the three-signal score, rrf
# --------------------------------------------------------------------------------------------------------------------


def three_signal_reference_scores(signals_by_paper: dict[str, ScreeningSignals]) -> dict[str, float]:
    """The three-signal formula, written out independently: per signal the mid-rank percentile among the papers that
    have it, then the weighted mean over the available ones with weights 0.5 / 0.3 / 0.2."""
    weights = {"question_similarity": 0.5, "seed_similarity": 0.3, "phrase_match_fraction": 0.2}
    percentiles: dict[tuple[str, str], float] = {}
    for name in weights:
        values = [getattr(signals, name) for signals in signals_by_paper.values() if getattr(signals, name) is not None]
        for paper_id, signals in signals_by_paper.items():
            value = getattr(signals, name)
            if value is not None:
                lower = sum(other < value for other in values)
                equal = sum(other == value for other in values)
                percentiles[(paper_id, name)] = (lower + 0.5 * equal) / len(values)
    scores = {}
    for paper_id in signals_by_paper:
        available = [
            (weight, percentiles[(paper_id, name)])
            for name, weight in weights.items()
            if (paper_id, name) in percentiles
        ]
        scores[paper_id] = sum(weight * value for weight, value in available) / sum(weight for weight, _v in available)
    return scores


def test_weighted_fusion_with_the_new_weights_at_zero_reproduces_the_three_signal_score_exactly():
    random_generator = np.random.default_rng(11)
    signals_by_paper = {
        f"p{index:03d}": ScreeningSignals(
            question_similarity=float(random_generator.uniform(0.3, 0.8)),
            seed_similarity=None if index % 7 == 0 else float(random_generator.uniform(0.2, 0.9)),
            phrase_match_fraction=float(random_generator.integers(0, 3)) / 2,
            lexical_relevance=float(random_generator.uniform()),
            feedback_similarity=float(random_generator.uniform()),
            discovery_evidence=float(random_generator.uniform()),
            citation_prior=None if index % 3 else float(random_generator.uniform()),
        )
        for index in range(200)
    }
    zero_new_weights = SignalWeights(0.5, 0.3, 0.2, 0.0, 0.0, 0.0, 0.0)
    fused = weighted_fusion(normalize_topic_signals_within_pool(signals_by_paper), zero_new_weights)
    reference = three_signal_reference_scores(signals_by_paper)
    assert fused == reference  # exactly, not approximately
    assert compute_pool_normalized_scores(
        {paper: {"t": s} for paper, s in signals_by_paper.items()}, zero_new_weights
    ) == {paper: {"t": score} for paper, score in reference.items()}
    # With their default weights the new signals do change the scores.
    assert weighted_fusion(normalize_topic_signals_within_pool(signals_by_paper), DEFAULT_WEIGHTS) != reference


def test_reciprocal_rank_fusion_needs_no_weights_and_scores_the_best_paper_on_every_signal_one():
    signals = {
        "best": ScreeningSignals(0.9, 0.9, 1.0),
        "middle": ScreeningSignals(0.5, 0.6, 0.0),
        "worst": ScreeningSignals(0.1, 0.2, 0.0),
    }
    fused = reciprocal_rank_fusion(signals, THREE_SIGNAL_WEIGHTS)
    assert fused["best"] == pytest.approx(1.0)
    assert fused["best"] > fused["middle"] > fused["worst"]
    # Weights above 0 do not matter; a weight of 0 switches a signal off.
    assert reciprocal_rank_fusion(signals, SignalWeights(5.0, 0.01, 1.0)) == fused
    question_only = reciprocal_rank_fusion(signals, SignalWeights(1.0, 0.0, 0.0))
    assert question_only["middle"] == pytest.approx((1 / 62) / (1 / 61))
    # Tied values share their average rank ("middle" and "worst" tie on the phrase signal at ranks 2 and 3).
    phrase_only = reciprocal_rank_fusion(signals, SignalWeights(0.0, 0.0, 1.0))
    assert phrase_only["middle"] == phrase_only["worst"] == pytest.approx((1 / 62.5) / (1 / 61))


# --------------------------------------------------------------------------------------------------------------------
# The four additional signals
# --------------------------------------------------------------------------------------------------------------------


def test_lexical_relevance_rewards_a_rare_exact_term_and_is_unavailable_when_no_term_occurs():
    query_terms = build_topic_query_terms(["Which Dafny programs verify robot plans?", "verified Dafny"])
    pool = {
        "exact": count_document_words("Verified Dafny programs for robot plans."),
        "common": count_document_words("Robot plans and robot programs for robot teams."),
        "unrelated": count_document_words("Genome sequencing of a desert beetle."),
    }
    relevance = compute_lexical_relevance(query_terms, pool)
    exact, common, unrelated = relevance["exact"], relevance["common"], relevance["unrelated"]
    assert exact is not None and common is not None and unrelated is not None
    assert exact == 1.0 and exact > common > unrelated == 0.0
    no_match = compute_lexical_relevance(build_topic_query_terms(["quantum chromodynamics"]), pool)
    assert set(no_match.values()) == {None}
    # A paper outside the pool is scored with the pool's statistics and capped at 1.
    with_outside = compute_lexical_relevance(query_terms, pool, {"read": count_document_words("Dafny Dafny Dafny")})
    read_relevance = with_outside["read"]
    assert read_relevance is not None and 0.0 < read_relevance <= 1.0 and with_outside["exact"] == exact


def test_discovery_evidence_counts_independent_routes_and_routes_tied_to_the_topic():
    links = TopicDiscoveryLinks("tpc_topic", frozenset({"p_seed"}), frozenset({"tqp_query"}))
    one_route = compute_discovery_evidence([DiscoverySighting("arxiv-feed:cs.RO")], links)
    same_family_twice = compute_discovery_evidence(
        [DiscoverySighting("arxiv-feed:cs.RO"), DiscoverySighting("arxiv-recovery:cs.RO")], links
    )
    two_families = compute_discovery_evidence(
        [DiscoverySighting("arxiv-feed:cs.RO"), DiscoverySighting("openalex-recent:tqp_query")], links
    )
    cites_a_seed = compute_discovery_evidence([DiscoverySighting(openalex_citing_route("p_seed"))], links)
    cites_another_paper = compute_discovery_evidence([DiscoverySighting(openalex_citing_route("p_other"))], links)
    recommended_first = compute_discovery_evidence(
        [DiscoverySighting(semantic_scholar_recommendation_route("tpc_topic"), 1)], links
    )
    recommended_eleventh = compute_discovery_evidence(
        [DiscoverySighting(semantic_scholar_recommendation_route("tpc_topic"), 11)], links
    )
    recommended_for_another_topic = compute_discovery_evidence(
        [DiscoverySighting(semantic_scholar_recommendation_route("tpc_other"), 1)], links
    )
    semantic = compute_discovery_evidence([DiscoverySighting(openalex_semantic_route("tqp_query"), 1)], links)
    assert one_route == same_family_twice == cites_another_paper == recommended_for_another_topic == 0.0
    assert two_families == pytest.approx(0.25)
    assert cites_a_seed == pytest.approx(0.5) and recommended_first == pytest.approx(0.5)
    assert recommended_eleventh == pytest.approx(0.25) and semantic == pytest.approx(0.3)
    every_kind = compute_discovery_evidence(  # three families, two topic links
        [
            DiscoverySighting("arxiv-feed:cs.RO"),
            DiscoverySighting(openalex_citing_route("p_seed")),
            DiscoverySighting(semantic_scholar_recommendation_route("tpc_topic"), 1),
        ],
        links,
    )
    assert every_kind == pytest.approx(1 - 0.75**2 * 0.5 * 0.5)


def test_citation_prior_compares_papers_of_similar_age_and_is_neutral_for_new_papers_and_missing_counts():
    ranking_day = date(2026, 12, 10)
    pool = {
        "old-cited": CitationEvidence("2019-03", 400),
        "old-uncited": CitationEvidence("2019-05", 3),
        "old-middle": CitationEvidence("2019", 40),
        "two-years-cited": CitationEvidence("2024-06-01", 10),
        "new": CitationEvidence("2026-11-01", 50),
        "no-count": CitationEvidence("2018-01", None),
        "no-date": CitationEvidence(None, 99),
    }
    priors = compute_citation_priors(pool, ranking_day)
    assert priors["old-cited"] == pytest.approx(5 / 6) and priors["old-uncited"] == pytest.approx(1 / 6)
    assert priors["old-middle"] == pytest.approx(0.5)
    assert priors["two-years-cited"] == pytest.approx(
        0.5
    )  # alone in its age group: 10 citations is not compared to 400
    assert priors["new"] is None and priors["no-count"] is None and priors["no-date"] is None


def test_feedback_similarity_leans_toward_relevant_papers_excludes_the_paper_itself_and_needs_feedback():
    toward_relevant = compute_feedback_similarity(
        np.array([0.9]), ("p_good",), np.array([0.1]), ("p_bad",), "p_candidate", 3
    )
    toward_not_relevant = compute_feedback_similarity(
        np.array([0.1]), ("p_good",), np.array([0.9]), ("p_bad",), "p_candidate", 3
    )
    assert toward_relevant == pytest.approx(0.9) and toward_not_relevant == pytest.approx(0.1)
    # A paper marked relevant does not count as its own neighbour: here no other verdict remains.
    assert compute_feedback_similarity(np.array([1.0]), ("p_good",), np.array([]), (), "p_good", 3) is None
    assert compute_feedback_similarity(np.array([]), (), np.array([]), (), "p_candidate", 3) is None


# --------------------------------------------------------------------------------------------------------------------
# The learned fusion
# --------------------------------------------------------------------------------------------------------------------

FITTED_SIGNALS = {
    RankingSignal.QUESTION_SIMILARITY: 0.5,
    RankingSignal.SEED_SIMILARITY: 0.3,
    RankingSignal.CITATION_PRIOR: 0.05,
}


def labelled_papers(count_per_class: int, *, relevant_follow_signal: int, seed: int = 3) -> list[LabelledPaper]:
    """Labels whose class is told by one signal (index into FITTED_SIGNALS); the other signals are noise."""
    random_generator = np.random.default_rng(seed)
    papers = []
    for index in range(2 * count_per_class):
        relevant = index < count_per_class
        features = [float(random_generator.uniform(0.2, 0.8)) for _signal in FITTED_SIGNALS]
        features[relevant_follow_signal] = float(
            random_generator.uniform(0.6, 1.0) if relevant else random_generator.uniform(0.0, 0.5)
        )
        papers.append(LabelledPaper(f"p{index:03d}", relevant, LabelSource.ASSESSMENT, tuple(features)))
    return papers


def test_the_too_few_labels_reason_names_the_short_kind_and_what_each_count_includes():
    labels = (
        [LabelledPaper(f"r{index}", True, LabelSource.FEEDBACK, (0.5, 0.5, 0.5)) for index in range(2)]
        + [LabelledPaper("s0", True, LabelSource.SEED, (0.5, 0.5, 0.5))]
        + [LabelledPaper(f"n{index}", False, LabelSource.ASSESSMENT, (0.5, 0.5, 0.5)) for index in range(20)]
        + [LabelledPaper(f"t{index}", False, LabelSource.TRIAGE, (0.5, 0.5, 0.5)) for index in range(8)]
        + [LabelledPaper(f"w{index}", False, LabelSource.WEAK_NEGATIVE, (0.1, 0.1, 0.1)) for index in range(40)]
    )
    decision = decide_learned_fusion(labels, FITTED_SIGNALS, minimum_labels=30, minimum_labels_per_class=8)
    # 31 labels pass the total of 30: only the relevant kind is short, and the reason says so, not "31 of 30"
    assert decision.reason == (
        "too few labels: 3 relevant, at least 8 needed. Counted, each paper once: 31 labelled papers (3 relevant, "
        "28 not relevant): assessed readings 20, your verdicts 2, example papers 1, abstract ratings 8"
    )
    assert (decision.relevant_labels, decision.not_relevant_labels, decision.weak_negatives) == (3, 28, 40)


def test_learned_fusion_is_the_weighted_fusion_until_there_are_enough_labels_of_both_kinds():
    decision = decide_learned_fusion(
        labelled_papers(7, relevant_follow_signal=2), FITTED_SIGNALS, minimum_labels=10, minimum_labels_per_class=8
    )
    assert decision.fusion == FusionMode.WEIGHTED and decision.weights == {}
    assert decision.reason == (
        "too few labels: 7 relevant, at least 8 needed; 7 not relevant, at least 8 needed. Counted, each paper once: "
        "14 labelled papers (7 relevant, 7 not relevant): assessed readings 14"
    )
    weak_negatives_only = [
        LabelledPaper(f"w{index}", False, LabelSource.WEAK_NEGATIVE, (0.1, 0.1, 0.1)) for index in range(50)
    ]
    assert (
        decide_learned_fusion(
            weak_negatives_only, FITTED_SIGNALS, minimum_labels=30, minimum_labels_per_class=8
        ).relevant_labels
        == 0
    )  # weak negatives never count as labels


def test_learned_fusion_is_used_when_it_ranks_the_labelled_papers_better_than_the_default_weights():
    # The citation prior (default weight 0.05) tells the classes apart; the heavy default signals are noise.
    decision = decide_learned_fusion(
        labelled_papers(20, relevant_follow_signal=2), FITTED_SIGNALS, minimum_labels=30, minimum_labels_per_class=8
    )
    assert decision.fusion == FusionMode.LEARNED, decision.reason
    assert decision.learned_quality is not None and decision.default_quality is not None
    assert decision.learned_quality >= decision.default_quality
    assert decision.weights[RankingSignal.CITATION_PRIOR] > FITTED_SIGNALS[RankingSignal.CITATION_PRIOR]
    assert all(weight >= 0 for weight in decision.weights.values())


def test_learned_fusion_keeps_the_default_weights_when_they_rank_better_and_records_why():
    # The labels follow the question signal, which the default weights already weigh most: no gain to be had.
    decision = decide_learned_fusion(
        labelled_papers(20, relevant_follow_signal=0), FITTED_SIGNALS, minimum_labels=30, minimum_labels_per_class=8
    )
    if decision.fusion == FusionMode.WEIGHTED:
        assert "worse than the default weights" in decision.reason
    else:
        assert decision.learned_quality is not None and decision.default_quality is not None
        assert decision.learned_quality >= decision.default_quality


def test_learned_weights_are_never_negative_even_for_a_signal_that_points_the_wrong_way():
    random_generator = np.random.default_rng(5)
    labels = np.array([1.0] * 30 + [0.0] * 30)
    contrary_signal = np.where(labels > 0, 0.1, 0.9) + random_generator.normal(0, 0.05, 60)
    useful_signal = np.where(labels > 0, 0.8, 0.3) + random_generator.normal(0, 0.05, 60)
    weights = fit_nonnegative_weights(
        np.column_stack([useful_signal, contrary_signal]), labels, np.ones(60), np.array([0.5, 0.5])
    )
    assert weights[1] == 0.0 and weights[0] > 0
    assert weights.sum() == pytest.approx(1.0)  # rescaled to the default weights' sum


def test_learned_weights_with_uninformative_labels_stay_at_the_default_weights():
    random_generator = np.random.default_rng(8)
    features = random_generator.uniform(size=(40, 3))
    labels = np.array([1.0, 0.0] * 20)
    default_weights = np.array([0.5, 0.3, 0.2])
    weights = fit_nonnegative_weights(features, labels, np.ones(40), default_weights)
    assert np.allclose(weights, default_weights, atol=0.1)


def test_learned_fusion_training_is_deterministic():
    examples = labelled_papers(20, relevant_follow_signal=2)
    first = decide_learned_fusion(examples, FITTED_SIGNALS, minimum_labels=30, minimum_labels_per_class=8)
    second = decide_learned_fusion(
        list(reversed(examples)), FITTED_SIGNALS, minimum_labels=30, minimum_labels_per_class=8
    )
    assert first == second


# --------------------------------------------------------------------------------------------------------------------
# Diversity in promotion
# --------------------------------------------------------------------------------------------------------------------


def unit_vector(*components: float) -> np.ndarray:
    vector = np.array(components, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def one_topic_slots(regular: int) -> SlotsAvailable:
    return compute_slots_available(
        active_topic_ids=("t",),
        daily_promotion_limit=regular,
        near_cutoff_promotions=0,
        regular_promotions_today=0,
        near_cutoff_promotions_today=0,
        topic_share_promotions_today_by_topic_id={},
    )


def test_diversity_makes_a_near_duplicate_of_a_paper_chosen_in_the_same_run_yield_its_slot():
    candidates = [
        PromotionCandidate("a-original", {"t": 0.95}),
        PromotionCandidate("b-near-duplicate", {"t": 0.94}),
        PromotionCandidate("c-different", {"t": 0.90}),
    ]
    vectors = {
        "a-original": unit_vector(1, 0, 0),
        "b-near-duplicate": unit_vector(1, 0.05, 0),
        "c-different": unit_vector(0, 1, 0),
    }
    by_score = select_papers_for_promotion(candidates, one_topic_slots(2), 0.0)
    assert [decision.paper_id for decision in by_score] == ["a-original", "b-near-duplicate"]
    diverse = select_papers_for_promotion(
        candidates, one_topic_slots(2), 0.0, diversity=0.3, redundancy_tracker=RedundancyTracker(vectors.get, {})
    )
    assert [decision.paper_id for decision in diverse] == ["a-original", "c-different"]
    assert diverse[1].redundancy == pytest.approx(0.0) and diverse[1].selection_value == pytest.approx(0.7 * 0.90)
    # Diversity 0 selects exactly by score, tracker or not.
    assert (
        select_papers_for_promotion(
            candidates, one_topic_slots(2), 0.0, diversity=0.0, redundancy_tracker=RedundancyTracker(vectors.get, {})
        )
        == by_score
    )


def test_diversity_makes_a_near_duplicate_of_an_already_read_paper_yield_its_slot_and_names_it():
    candidates = [PromotionCandidate("copy-of-read", {"t": 0.95}), PromotionCandidate("new-idea", {"t": 0.85})]
    vectors = {"copy-of-read": unit_vector(1, 0.02), "new-idea": unit_vector(0, 1)}
    tracker = RedundancyTracker(vectors.get, {"p_read_before": unit_vector(1, 0)})
    [decision] = select_papers_for_promotion(
        candidates, one_topic_slots(1), 0.0, diversity=0.3, redundancy_tracker=tracker
    )
    assert decision.paper_id == "new-idea" and decision.promotion_reason == PromotionReason.TOPIC_SHARE


def test_diversity_keeps_every_topics_share():
    candidates = [PromotionCandidate(f"loud{index}", {"loud": 0.9 - index / 100, "quiet": 0.1}) for index in range(4)]
    candidates += [PromotionCandidate(f"quiet{index}", {"quiet": 0.5 - index / 100}) for index in range(4)]
    vectors = {candidate.paper_id: unit_vector(1, index / 10) for index, candidate in enumerate(candidates)}
    slots = compute_slots_available(
        active_topic_ids=("loud", "quiet"),
        daily_promotion_limit=4,
        near_cutoff_promotions=0,
        regular_promotions_today=0,
        near_cutoff_promotions_today=0,
        topic_share_promotions_today_by_topic_id={},
    )
    decisions = select_papers_for_promotion(
        candidates, slots, 0.0, diversity=0.5, redundancy_tracker=RedundancyTracker(vectors.get, {})
    )
    assert [decision.selecting_topic_id for decision in decisions] == ["loud", "quiet", "loud", "quiet"]


# --------------------------------------------------------------------------------------------------------------------
# End to end: stored signals, neutral signals, determinism, explanation
# --------------------------------------------------------------------------------------------------------------------

TOPIC_TOML = """
[[topics]]
id = "verification"
question = "Which verified Dafny programs check robot plans before they run?"
public_queries = ["verified Dafny programs"]
arxiv_categories = ["cs.LO"]
"""


def catalogue_candidates(
    app: AppContext, routes_by_number: dict[int, list[str]] | None = None, published: str = "2021-05-01"
) -> list[str]:
    abstracts = [
        "We check robot plans with verified Dafny programs before execution.",
        "A survey of robot plans and their execution monitors.",
        "Dafny proofs for verified programs in general.",
        "Genome sequencing of a desert beetle.",
        "Verified Dafny programs check plans of robot teams; a near copy of the first abstract.",
        "Weather forecasting with neural networks.",
    ]
    paper_ids = []
    for number, abstract in enumerate(abstracts):
        for route in (routes_by_number or {}).get(number, ["fixture:ranking-test"]):
            paper_ids.append(
                record_collected_paper(
                    app.connection,
                    CollectedPaperRecord(
                        provider="fixture",
                        provider_paper_id=f"candidate-{number}",
                        title=f"Candidate {number}",
                        authors=("A. Author",),
                        abstract=abstract,
                        first_published_date=published,
                        latest_revision_date=None,
                        source_version=None,
                        discovery_route=route,
                        citation_count=10 * number,
                    ),
                ).paper_id
            )
    return list(dict.fromkeys(paper_ids))


def screen_now(app: AppContext):
    topics = app.load_active_topics()
    return run_screening_and_promotion(
        app.connection,
        topics,
        app.config.screening,
        embedding_model_dir=app.config.embedding_model_dir,
        max_attempts_per_job=app.config.worker.max_attempts_per_job,
        active_seed_paper_ids=load_active_seed_library_paper_ids(app.connection, topics),
        report_timezone=app.config.report_timezone,
        moment=RANKING_MOMENT,
    )


def test_every_signal_and_the_fused_score_are_stored_and_a_promotion_records_why(tmp_path):
    app = build_in_process_app(
        tmp_path / "home",
        topics_toml=TOPIC_TOML,
        config_replacements={
            "daily_promotion_limit = 30": "daily_promotion_limit = 3",
            "near_cutoff_promotions = 3": "near_cutoff_promotions = 0",
        },
    )
    catalogue_candidates(app)
    screen_now(app)
    rows = [dict(row) for row in app.connection.execute("SELECT * FROM candidate_topic_scores ORDER BY paper_id")]
    assert len(rows) == 6
    for row in rows:
        assert row["lexical_relevance"] is not None and row["citation_prior"] is not None
        assert row["discovery_evidence"] is None  # one route family for every paper: no information, neutral
        assert row["feedback_similarity"] is None  # no feedback yet
        assert row["fusion"] == "weighted"  # learned, without labels, is the weighted fusion
        assert row["fused_score"] is not None and 0.0 <= row["fused_score"] <= 1.0
    best_lexical = max(rows, key=lambda row: row["lexical_relevance"])
    assert (
        "Dafny"
        in app.connection.execute(
            "SELECT abstract FROM papers WHERE paper_id = ?", (best_lexical["paper_id"],)
        ).fetchone()[0]
    )

    promotions = [dict(row) for row in app.connection.execute("SELECT * FROM paper_promotions")]
    assert len(promotions) == 3
    for promotion in promotions:
        explanation = json.loads(promotion["explanation_json"])
        assert promotion["fusion"] == "weighted"
        assert explanation["fusion_note"].startswith("learned fusion not used: too few labels")
        assert set(explanation["signals"]) == {signal.value for signal in RANKING_SIGNALS}
        assert explanation["pool_size"] == 6 and 1 <= explanation["rank_in_topic"] <= 6
        assert explanation["fused_score"] == pytest.approx(promotion["screening_score"])
        assert explanation["diversity"] == 0.0 and explanation["duplicate_similarity"] == 0.98
    fit = app.connection.execute("SELECT * FROM topic_fusion_fits").fetchone()
    assert fit["decision"] == "weighted" and fit["relevant_labels"] == 0
    app.close()


def test_the_discovery_evidence_signal_counts_once_a_route_kind_has_rows(tmp_path):
    app = build_in_process_app(tmp_path / "home", topics_toml=TOPIC_TOML)
    topic_id = topic_id_by_key(app.connection, "verification")
    catalogue_candidates(
        app,
        {
            0: ["fixture:ranking-test", semantic_scholar_recommendation_route(topic_id)],
            3: ["fixture:ranking-test", "arxiv-feed:cs.LO", "openalex-recent:tqp_any"],
        },
    )
    screen_now(app)
    evidence = dict(app.connection.execute("SELECT paper_id, discovery_evidence FROM candidate_topic_scores"))
    values = sorted(evidence.values())
    assert values[-1] == pytest.approx(0.5) and values[-2] == pytest.approx(0.25) and values[0] == 0.0
    app.close()


def test_the_same_database_gives_the_same_scores_and_promotions(tmp_path):
    app = build_in_process_app(tmp_path / "home", topics_toml=TOPIC_TOML)
    catalogue_candidates(app)
    app.close()
    copy_dir = tmp_path / "copy"
    shutil.copytree(tmp_path / "home", copy_dir)

    def run_and_read(home_dir) -> tuple[list, list]:
        run_app = AppContext.load(home_dir, model_backend=build_fake_model_client())
        screen_now(run_app)
        scores = [
            tuple(row)
            for row in run_app.connection.execute(
                """SELECT score.paper_id, topic.topic_key, unnormalized_score, question_similarity, seed_similarity,
                          phrase_match_fraction, lexical_relevance, feedback_similarity, discovery_evidence,
                          citation_prior, fused_score, fusion
                   FROM candidate_topic_scores AS score JOIN topics AS topic USING (topic_id)
                   ORDER BY score.paper_id"""
            )
        ]
        promotions = [
            tuple(row)
            for row in run_app.connection.execute(
                "SELECT paper_id, promotion_reason, screening_score, explanation_json FROM paper_promotions ORDER BY paper_id"
            )
        ]
        run_app.close()
        return scores, promotions

    first = run_and_read(tmp_path / "home")
    second = run_and_read(copy_dir)
    assert first == second and first[1]


def test_the_scoring_entry_point_ranks_every_fusion_mode_without_promoting(tmp_path):
    app = build_in_process_app(tmp_path / "home", topics_toml=TOPIC_TOML)
    catalogue_candidates(app)
    topics = app.load_active_topics()
    scores = score_active_topic_candidates(
        app.connection,
        topics,
        app.config.screening,
        embedding_model_dir=app.config.embedding_model_dir,
        active_seed_paper_ids=frozenset(),
    )
    for fusion_mode in FUSION_MODES:
        ranking = rank_candidates(
            app.connection,
            app.config.screening,
            scores.topic_profiles,
            scores.screening_outcome,
            active_topic_ids=scores.topic_ids,
            moment=RANKING_MOMENT,
            fusion_mode=fusion_mode,
        )
        [topic_ranking] = ranking.topics.values()
        assert topic_ranking.pool_size == 6 and len(topic_ranking.fused_scores()) == 6
        assert topic_ranking.fusion == (FusionMode.WEIGHTED if fusion_mode == FusionMode.LEARNED else fusion_mode)
    assert app.connection.execute("SELECT COUNT(*) FROM paper_promotions").fetchone()[0] == 0
    assert app.connection.execute("SELECT COUNT(*) FROM topic_fusion_fits").fetchone()[0] == 0
    app.close()


def test_a_near_duplicate_of_a_paper_chosen_in_the_same_run_yields_its_slot_end_to_end(tmp_path):
    """Over the cached embeddings, with two slots, the copy of the best paper yields to a different one: by the
    near-duplicate rule (the default), and by diversity when the rule is off."""

    def promoted_titles(diversity: str, duplicate_similarity: str = "1.0") -> set[str]:
        replacements = {
            "daily_promotion_limit = 30": "daily_promotion_limit = 2",
            "near_cutoff_promotions = 3": "near_cutoff_promotions = 0",
            "diversity = 0.0": f"diversity = {diversity}",
            "duplicate_similarity = 0.98": f"duplicate_similarity = {duplicate_similarity}",
        }
        app = build_in_process_app(
            tmp_path / f"{diversity}-{duplicate_similarity}", topics_toml=TOPIC_TOML, config_replacements=replacements
        )
        catalogue_candidates(app)
        record_collected_paper(
            app.connection,
            CollectedPaperRecord(
                provider="fixture",
                provider_paper_id="candidate-copy",
                title="Candidate copy",
                authors=("B. Author",),
                abstract="We check robot plans with verified Dafny programs before execution.",
                first_published_date="2021-05-01",
                latest_revision_date=None,
                source_version=None,
                discovery_route="fixture:ranking-test",
            ),
        )
        screen_now(app)
        titles = {
            row["title"]
            for row in app.connection.execute(
                "SELECT title FROM papers WHERE paper_id IN (SELECT paper_id FROM paper_promotions)"
            )
        }
        app.close()
        return titles

    by_score = promoted_titles("0.0")
    assert by_score == {"Candidate 0", "Candidate copy"}  # the two copies score best
    with_diversity = promoted_titles("0.3")
    assert len(with_diversity) == 2 and len(with_diversity & {"Candidate 0", "Candidate copy"}) == 1
    with_the_duplicate_rule = promoted_titles("0.0", "0.9")  # the hashing stand-in: the copy differs in its title
    assert len(with_the_duplicate_rule) == 2 and len(with_the_duplicate_rule & {"Candidate 0", "Candidate copy"}) == 1


def test_promotion_ranks_before_its_write_transaction_and_again_only_after_a_concurrent_promotion(
    tmp_path, monkeypatch
):
    from paperwatch.pipeline.screening.candidate_ranking import rank_candidates

    app = build_in_process_app(
        tmp_path / "home",
        topics_toml=TOPIC_TOML,
        config_replacements={
            "daily_promotion_limit = 30": "daily_promotion_limit = 3",
            "near_cutoff_promotions = 3": "near_cutoff_promotions = 0",
        },
    )
    catalogue_candidates(app)
    original_rank = rank_candidates
    calls: list[tuple[bool, frozenset[str]]] = []
    concurrently_promoted: list[str] = []

    def rank_and_let_another_collector_promote(connection, *args, **kwargs):
        calls.append((connection.in_transaction, frozenset(kwargs["excluded_paper_ids"])))
        ranking = original_rank(connection, *args, **kwargs)
        if not concurrently_promoted:  # another run promotes this run's best paper while it ranks
            (topic_ranking,) = ranking.topics.values()
            best_paper_id = max(topic_ranking.fused_scores().items(), key=lambda item: item[1])[0]
            connection.execute(
                """INSERT INTO paper_promotions (paper_id, promotion_reason, priority_class, promoted_at)
                   VALUES (?, 'direct', 1, '2026-01-01T00:00:00Z')""",
                (best_paper_id,),
            )
            connection.commit()
            concurrently_promoted.append(best_paper_id)
        return ranking

    monkeypatch.setattr(
        "paperwatch.pipeline.screening.review_promotion.rank_candidates", rank_and_let_another_collector_promote
    )
    screen_now(app)
    assert [in_transaction for in_transaction, _excluded in calls] == [False, True]
    assert concurrently_promoted[0] not in calls[0][1] and concurrently_promoted[0] in calls[1][1]
    promoted_by_screening = [
        row["paper_id"]
        for row in app.connection.execute("SELECT paper_id FROM paper_promotions WHERE promotion_reason != 'direct'")
    ]
    assert len(promoted_by_screening) == 3 and concurrently_promoted[0] not in promoted_by_screening
    stored = app.connection.execute(
        "SELECT fused_score FROM candidate_topic_scores WHERE paper_id = ?", (concurrently_promoted[0],)
    ).fetchone()
    assert stored["fused_score"] is None  # it left the pool before the ranking was stored

    calls.clear()
    screen_now(app)  # nothing changes between ranking and the transaction: ranked once, outside it
    assert [in_transaction for in_transaction, _excluded in calls] == [False]
    app.close()


def test_document_word_counts_are_the_counted_match_words():
    from collections import Counter

    from paperwatch.pipeline.screening.lexical_relevance import count_document_words
    from paperwatch.pipeline.screening.phrase_matching import split_into_match_words

    text = "Monitors monitor the Monitors; glass, glasses, Multi-Robot plans and plan's 3 IDs, ids. Ünïcode wörds"
    assert count_document_words(text) == Counter(split_into_match_words(text))
