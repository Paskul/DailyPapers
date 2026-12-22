"""Possible copies are never ranked or promoted, and a share of each topic's slots goes first to new releases."""

from __future__ import annotations

import argparse
import random
from dataclasses import replace

import numpy as np
from conftest import build_in_process_app
from test_ranking_signals_and_fusion import (
    RANKING_MOMENT,
    TOPIC_TOML,
    catalogue_candidates,
    screen_now,
    unit_vector,
)

from paperwatch.interfaces.cli.commands.explain_command import run_explain_command
from paperwatch.pipeline.admission_filter import AdmissionFilter
from paperwatch.pipeline.screening.promotion_diversity import RedundancyTracker
from paperwatch.pipeline.screening.promotion_selection import (
    PromotionCandidate,
    PromotionReason,
    SlotsAvailable,
    compute_slots_available,
    select_papers_for_promotion,
)
from paperwatch.pipeline.screening.screening_stage import run_screening_and_promotion
from paperwatch.storage.promotion_exclusions import (
    NOT_ADMITTED_WORK_KIND,
    POSSIBLE_COPY_KIND,
    load_possible_match_partners,
    load_unpromotable_papers,
)
from paperwatch.topics.research_profile import load_active_seed_library_paper_ids

SMALL_DAY = {
    "daily_promotion_limit = 30": "daily_promotion_limit = 3",
    "near_cutoff_promotions = 3": "near_cutoff_promotions = 0",
}


def slots_for(regular: int, *, new_release_share: float = 0.0, near_cutoff: int = 0, topics=("t",)) -> SlotsAvailable:
    return compute_slots_available(
        active_topic_ids=topics,
        daily_promotion_limit=regular + near_cutoff,
        near_cutoff_promotions=near_cutoff,
        regular_promotions_today=0,
        near_cutoff_promotions_today=0,
        topic_share_promotions_today_by_topic_id={},
        new_release_share=new_release_share,
    )


def record_possible_match(connection, first_paper_id: str, second_paper_id: str, resolution: str = "unresolved"):
    first, second = sorted((first_paper_id, second_paper_id))
    connection.execute(
        """INSERT INTO paper_possible_matches (first_paper_id, second_paper_id, match_reason, detected_at, resolution)
           VALUES (?, ?, 'same_title_shared_author', '2026-12-01T00:00:00Z', ?)""",
        (first, second, resolution),
    )
    connection.commit()


def promote_directly(connection, paper_id: str) -> None:
    connection.execute(
        """INSERT INTO paper_promotions (paper_id, promotion_reason, priority_class, promoted_at)
           VALUES (?, 'direct', 1, '2026-01-01T00:00:00Z')""",
        (paper_id,),
    )
    connection.commit()


# --------------------------------------------------------------------------------------------------------------------
# Possible copies
# --------------------------------------------------------------------------------------------------------------------


def test_a_possible_copy_of_a_seed_or_of_a_promoted_queued_or_read_paper_is_unpromotable_with_its_reason(tmp_path):
    app = build_in_process_app(tmp_path / "home", topics_toml=TOPIC_TOML)
    paper_ids = catalogue_candidates(app)
    connection = app.connection
    record_possible_match(connection, paper_ids[0], paper_ids[1])  # 0 is a seed
    record_possible_match(connection, paper_ids[2], paper_ids[3])  # 2 was promoted
    record_possible_match(connection, paper_ids[4], paper_ids[5], resolution="different_works")
    promote_directly(connection, paper_ids[2])

    unpromotable = load_unpromotable_papers(connection, {paper_ids[0], paper_ids[4]})
    assert unpromotable[paper_ids[1]].kind == POSSIBLE_COPY_KIND
    assert unpromotable[paper_ids[1]].reason == f"possible copy of {paper_ids[0]} (seed or example paper)"
    assert unpromotable[paper_ids[3]].reason == f"possible copy of {paper_ids[2]} (promoted)"
    assert paper_ids[5] not in unpromotable  # resolved as different works: ignored
    assert paper_ids[0] not in unpromotable  # the seed is not a copy of its copy (it is not a candidate anyway)
    app.close()


def test_a_pair_resolved_as_the_same_work_still_keeps_the_copy_out(tmp_path):
    app = build_in_process_app(tmp_path / "home", topics_toml=TOPIC_TOML)
    paper_ids = catalogue_candidates(app)
    record_possible_match(app.connection, paper_ids[0], paper_ids[1], resolution="same_work")
    promote_directly(app.connection, paper_ids[0])
    assert paper_ids[1] in load_unpromotable_papers(app.connection)
    app.close()


def test_a_possible_copy_of_a_promoted_paper_is_not_ranked_promoted_or_an_anchor_and_explain_says_why(tmp_path, capsys):
    app = build_in_process_app(tmp_path / "home", topics_toml=TOPIC_TOML, config_replacements=SMALL_DAY)
    paper_ids = catalogue_candidates(app)
    promote_directly(app.connection, paper_ids[0])
    copy_id = paper_ids[4]  # the near copy of the first abstract: it would rank at the top
    record_possible_match(app.connection, paper_ids[0], copy_id)
    stage_result = screen_now(app)

    assert any("1 candidate not ranked (possible copy)" in line for line in stage_result.report_lines)
    promoted = {row[0] for row in app.connection.execute("SELECT paper_id FROM paper_promotions")}
    assert copy_id not in promoted and len(promoted) == 4  # the direct one and three screening promotions
    stored = app.connection.execute(
        "SELECT fused_score FROM candidate_topic_scores WHERE paper_id = ?", (copy_id,)
    ).fetchone()
    assert stored[0] is None  # not in any pool
    reason = app.connection.execute(
        "SELECT reason FROM paper_promotion_exclusions WHERE paper_id = ?", (copy_id,)
    ).fetchone()[0]
    assert reason == f"possible copy of {paper_ids[0]} (promoted)"

    # The command itself, in process (main() would arm the command's egress policy for the whole test process).
    capsys.readouterr()
    assert run_explain_command(app, argparse.Namespace(paper_reference=copy_id, topic_key=None)) == 0
    assert f"Not ranked: possible copy of {paper_ids[0]} (promoted)" in capsys.readouterr().out
    app.close()


def test_a_possible_copy_never_becomes_a_label_of_the_learned_fusion(tmp_path):
    from paperwatch.pipeline.screening.candidate_ranking import gather_ranking_inputs
    from paperwatch.pipeline.screening.screening_stage import score_active_topic_candidates
    from paperwatch.storage.paper_feedback import FeedbackVerdict, insert_feedback

    app = build_in_process_app(tmp_path / "home", topics_toml=TOPIC_TOML)
    paper_ids = catalogue_candidates(app)
    topics = app.load_active_topics()
    insert_feedback(
        app.connection,
        paper_id=paper_ids[4],
        topic_id=topics[0].topic_id,
        verdict=FeedbackVerdict.RELEVANT,
        note=None,
        given_by="test",
        given_at="2026-12-01T00:00:00Z",
    )
    app.connection.commit()
    scores = score_active_topic_candidates(
        app.connection,
        topics,
        app.config.screening,
        embedding_model_dir=app.config.embedding_model_dir,
        active_seed_paper_ids=frozenset(),
    )
    inputs = gather_ranking_inputs(
        app.connection,
        app.config.screening,
        scores.topic_profiles,
        scores.screening_outcome,
        active_topic_ids=scores.topic_ids,
        moment=RANKING_MOMENT,
        with_labels=True,
        unpromotable_paper_ids=frozenset({paper_ids[4]}),
    )
    (topic_input,) = inputs.topics.values()
    assert paper_ids[4] not in topic_input.raw_pool and paper_ids[4] not in topic_input.labels
    app.close()


def test_a_catalogued_work_of_an_excluded_type_or_language_is_not_ranked_and_explain_says_why(tmp_path, capsys):
    """A paper catalogued before its type or language was known is not deleted; promotion keeps it out instead."""
    app = build_in_process_app(tmp_path / "home", topics_toml=TOPIC_TOML, config_replacements=SMALL_DAY)
    paper_ids = catalogue_candidates(app)
    dataset_id, other_language_id = paper_ids[4], paper_ids[1]  # both rank near the top by their text
    connection = app.connection
    connection.execute(
        "UPDATE papers SET work_type = 'dataset', work_type_provider = 'openalex' WHERE paper_id = ?", (dataset_id,)
    )
    connection.execute(
        "UPDATE papers SET language = 'pt', language_provider = 'openalex' WHERE paper_id = ?", (other_language_id,)
    )
    connection.commit()
    topics = app.load_active_topics()
    stage_result = run_screening_and_promotion(
        connection,
        topics,
        app.config.screening,
        embedding_model_dir=app.config.embedding_model_dir,
        max_attempts_per_job=app.config.worker.max_attempts_per_job,
        active_seed_paper_ids=load_active_seed_library_paper_ids(connection, topics),
        report_timezone=app.config.report_timezone,
        moment=RANKING_MOMENT,
        admission_filter=AdmissionFilter(frozenset({"dataset"}), frozenset({"en"})),
    )

    assert any("2 candidates not ranked (work type or language)" in line for line in stage_result.report_lines)
    promoted = {row[0] for row in connection.execute("SELECT paper_id FROM paper_promotions")}
    assert promoted and not promoted & {dataset_id, other_language_id}
    unpromotable = load_unpromotable_papers(connection, excluded_work_types=["dataset"], languages=["en"])
    assert set(unpromotable) == {dataset_id, other_language_id}  # an unknown type or language never excludes
    assert unpromotable[dataset_id].kind == NOT_ADMITTED_WORK_KIND
    assert "type dataset, language not stated" in unpromotable[dataset_id].reason
    assert "type not stated, language pt" in unpromotable[other_language_id].reason
    assert load_unpromotable_papers(connection) == {}  # without the two settings the rule excludes nothing
    assert load_unpromotable_papers(connection, excluded_work_types=["dataset"], languages=[]) == {
        dataset_id: unpromotable[dataset_id]  # an empty language list admits every language
    }
    capsys.readouterr()
    assert run_explain_command(app, argparse.Namespace(paper_reference=dataset_id, topic_key=None)) == 0
    assert "Not ranked: left out by its work type or language (type dataset" in capsys.readouterr().out
    app.close()


def test_a_work_of_an_excluded_type_that_the_user_judged_relevant_stays_rankable(tmp_path):
    app = build_in_process_app(tmp_path / "home", topics_toml=TOPIC_TOML)
    paper_ids = catalogue_candidates(app)
    connection = app.connection
    connection.execute("UPDATE papers SET work_type = 'dataset' WHERE paper_id IN (?, ?)", (paper_ids[1], paper_ids[2]))
    connection.execute(
        """INSERT INTO paper_feedback (paper_id, topic_id, verdict, given_by, given_at)
           VALUES (?, NULL, 'relevant', 'cli', '2026-12-01T00:00:00Z')""",
        (paper_ids[1],),
    )
    connection.commit()
    assert set(load_unpromotable_papers(connection, excluded_work_types=["dataset"])) == {paper_ids[2]}
    app.close()


def test_of_two_candidates_that_may_be_the_same_work_only_the_better_ranked_is_chosen():
    candidates = [
        PromotionCandidate("a-best", {"t": 0.99}),
        PromotionCandidate("b-copy-of-best", {"t": 0.98}),
        PromotionCandidate("c-other", {"t": 0.5}),
    ]
    partners = {"a-best": frozenset({"b-copy-of-best"}), "b-copy-of-best": frozenset({"a-best"})}
    for diversity, tracker in ((0.0, None), (0.3, RedundancyTracker(lambda _paper_id: None, {}))):
        decisions = select_papers_for_promotion(
            candidates,
            slots_for(2, near_cutoff=1),
            0.0,
            diversity=diversity,
            redundancy_tracker=tracker,
            possible_match_partners=partners,
        )
        assert [decision.paper_id for decision in decisions] == ["a-best", "c-other"]  # not even near the cutoff


def test_possible_match_partners_are_found_among_the_given_candidates_only(tmp_path):
    app = build_in_process_app(tmp_path / "home", topics_toml=TOPIC_TOML)
    paper_ids = catalogue_candidates(app)
    record_possible_match(app.connection, paper_ids[0], paper_ids[1])
    record_possible_match(app.connection, paper_ids[2], paper_ids[3], resolution="different_works")
    partners = load_possible_match_partners(app.connection, paper_ids[:4])
    assert partners == {paper_ids[0]: frozenset({paper_ids[1]}), paper_ids[1]: frozenset({paper_ids[0]})}
    assert load_possible_match_partners(app.connection, paper_ids[1:]) == {}
    app.close()


# --------------------------------------------------------------------------------------------------------------------
# New releases
# --------------------------------------------------------------------------------------------------------------------


def random_candidates(seed: int, count: int = 40, topics=("t", "u")) -> list[PromotionCandidate]:
    rng = random.Random(seed)
    return [
        PromotionCandidate(
            f"p{index:03d}",
            {topic: round(rng.random(), 3) for topic in topics if rng.random() < 0.8} or {topics[0]: rng.random()},
            is_new_release=rng.random() < 0.3,
        )
        for index in range(count)
    ]


def test_with_the_new_release_share_at_zero_the_selection_is_exactly_the_old_one():
    for seed in range(20):
        candidates = random_candidates(seed)
        without_flags = [replace(candidate, is_new_release=False) for candidate in candidates]
        slots = slots_for(9, new_release_share=0.0, near_cutoff=2, topics=("t", "u"))
        assert set(slots.remaining_new_release_by_topic_id.values()) == {0}  # nothing reserved
        old_slots = SlotsAvailable(slots.remaining_share_by_topic_id, slots.remaining_regular_slots, 2)
        for diversity in (0.0, 0.3):
            vectors = {c.paper_id: unit_vector(1.0, (int(c.paper_id[1:]) % 5) / 5.0) for c in candidates}

            def select(cands, slots_given, diversity=diversity, vectors=vectors):
                return select_papers_for_promotion(
                    cands,
                    slots_given,
                    0.2,
                    diversity=diversity,
                    redundancy_tracker=RedundancyTracker(vectors.get, {}) if diversity else None,
                    new_release_minimum_score=0.0,
                )

            # The selection is the one made without any new-release flag and without the new field (as before).
            assert select(candidates, slots) == select(without_flags, old_slots)


def test_new_releases_take_their_reserved_share_first_and_unused_reserved_slots_return_to_the_ranking():
    candidates = [PromotionCandidate(f"old-{n}", {"t": 0.99 - n / 100}) for n in range(10)] + [
        PromotionCandidate("new-good", {"t": 0.93}, is_new_release=True),
        PromotionCandidate("new-weak", {"t": 0.5}, is_new_release=True),
    ]
    slots = slots_for(6, new_release_share=0.5)  # 3 slots reserved
    assert slots.remaining_new_release_by_topic_id == {"t": 3}
    decisions = select_papers_for_promotion(candidates, slots, 0.0, new_release_minimum_score=0.9)
    assert [(d.paper_id, d.promotion_reason) for d in decisions][:1] == [("new-good", PromotionReason.NEW_RELEASE)]
    # new-weak is below the minimum: its two reserved slots return to the ranking.
    assert [d.paper_id for d in decisions[1:]] == ["old-0", "old-1", "old-2", "old-3", "old-4"]
    assert all(d.promotion_reason == PromotionReason.TOPIC_SHARE for d in decisions[1:])


def test_new_releases_never_exceed_the_topic_share_or_the_days_slots():
    candidates = [PromotionCandidate(f"new-{n}", {"t": 0.99 - n / 100}, is_new_release=True) for n in range(10)]
    slots = slots_for(4, new_release_share=0.5)
    decisions = select_papers_for_promotion(candidates, slots, 0.0, new_release_minimum_score=0.0)
    reasons = [d.promotion_reason for d in decisions]
    assert len(decisions) == 4 and reasons.count(PromotionReason.NEW_RELEASE) == 2
    # Promoted earlier today as new releases: nothing is reserved any more.
    used_up = compute_slots_available(
        active_topic_ids=("t",),
        daily_promotion_limit=4,
        near_cutoff_promotions=0,
        regular_promotions_today=2,
        near_cutoff_promotions_today=0,
        topic_share_promotions_today_by_topic_id={"t": 2},
        new_release_share=0.5,
        new_release_promotions_today_by_topic_id={"t": 2},
    )
    assert used_up.remaining_new_release_by_topic_id == {"t": 0} and used_up.remaining_share_by_topic_id == {"t": 2}


def test_diversity_applies_to_the_new_release_picks_too():
    same, other = unit_vector(1.0, 0.0), unit_vector(0.0, 1.0)
    candidates = [
        PromotionCandidate("new-a", {"t": 0.99}, is_new_release=True),
        PromotionCandidate("new-a-again", {"t": 0.98}, is_new_release=True),
        PromotionCandidate("new-b", {"t": 0.95}, is_new_release=True),
    ]
    vectors: dict[str, np.ndarray] = {"new-a": same, "new-a-again": same, "new-b": other}
    decisions = select_papers_for_promotion(
        candidates,
        slots_for(2, new_release_share=1.0),
        0.0,
        diversity=0.5,
        redundancy_tracker=RedundancyTracker(vectors.get, {}),
        new_release_minimum_score=0.9,
    )
    assert [(d.paper_id, d.promotion_reason) for d in decisions] == [
        ("new-a", PromotionReason.NEW_RELEASE),
        ("new-b", PromotionReason.NEW_RELEASE),
    ]


def test_a_new_release_promotion_is_recorded_with_its_reason_and_counted_in_the_run_summary(tmp_path):
    app = build_in_process_app(
        tmp_path / "home",
        topics_toml=TOPIC_TOML,
        config_replacements={
            **SMALL_DAY,
            "new_release_share = 0.33": "new_release_share = 1.0",
            "new_release_minimum_score = 0.9": "new_release_minimum_score = 0.0",
        },
    )
    catalogue_candidates(app, published="2026-12-08")  # two days before the ranking moment: new releases
    stage_result = screen_now(app)
    reasons = [row[0] for row in app.connection.execute("SELECT promotion_reason FROM paper_promotions")]
    assert reasons == ["new_release"] * 3
    assert any("3 as new releases" in line for line in stage_result.report_lines)
    app.close()
