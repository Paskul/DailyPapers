"""Comparisons go to the reviews a report will show: a review is given a comparison only when its best topic score
reaches report.minimum_reading_priority, at its commit and in `collect`'s sweep; the sweep takes the best scores
first. The topic assessor of test_daily_report scores "Strong" papers 82 and "Weak" papers 44 (floor 65)."""

from __future__ import annotations

from dataclasses import replace

from conftest import build_in_process_app
from test_collection import test_clock  # noqa: F401  (pytest fixture)
from test_daily_report import HOURS_TO_PASS_THE_FIRST_CUTOFF, add_reviewed_papers, publish, rate_strong_papers_high

from paperwatch.app.context import comparison_queue_settings
from paperwatch.pipeline.comparisons import comparison_queue
from paperwatch.pipeline.comparisons.comparison_queue import queue_comparisons_for_recent_reviews
from paperwatch.roles.fake_answers import build_fake_model_client
from paperwatch.storage.database import write_transaction

TWO_COMPARISONS_A_DAY = {"daily_comparison_jobs = 5": "daily_comparison_jobs = 2"}
NO_COMPARISONS_AT_COMMIT = {"daily_comparison_jobs = 5": "daily_comparison_jobs = 0"}


def open_app(tmp_path, config_replacements: dict[str, str]):
    return build_in_process_app(
        tmp_path / "home",
        model_client=build_fake_model_client({"topic_assessor": rate_strong_papers_high}),
        config_replacements=config_replacements,
    )


def review_id_by_paper_id(app) -> dict[str, str]:
    return dict(app.connection.execute("SELECT paper_id, review_id FROM reviews").fetchall())


def compared_review_pairs(app) -> list[set[str]]:
    return [
        {row["review_id_a"], row["review_id_b"]}
        for row in app.connection.execute(
            """SELECT json_extract(input_json, '$.review_id_a') AS review_id_a,
                      json_extract(input_json, '$.review_id_b') AS review_id_b
               FROM jobs WHERE kind = 'compare_reviews'"""
        )
    ]


def test_the_daily_comparisons_go_to_reviews_that_reach_the_threshold_even_when_low_scores_finish_first(
    tmp_path,
    test_clock,  # noqa: F811
):
    app = open_app(tmp_path, TWO_COMPARISONS_A_DAY)
    add_reviewed_papers(app, 3, strong=False)  # 44: completed first, below the floor
    strong_paper_ids = add_reviewed_papers(app, 2, strong=True, first_number=10)  # 82
    review_ids = review_id_by_paper_id(app)
    strong_review_ids = {review_ids[paper_id] for paper_id in strong_paper_ids}

    pairs = compared_review_pairs(app)
    assert len(pairs) == 2, "the daily limit went to the two strong reviews, not to the weak ones that came first"
    assert all(pair & strong_review_ids for pair in pairs)
    assert strong_review_ids <= set().union(*pairs), "each strong review was given its comparison"

    # The sweep, with room left today, still gives no weak review a comparison of its own.
    sweep_settings = comparison_queue_settings(app.config, app.load_active_topics())
    sweep_settings = replace(sweep_settings, comparisons=replace(sweep_settings.comparisons, daily_comparison_jobs=10))
    with write_transaction(app.connection):
        assert queue_comparisons_for_recent_reviews(app.connection, sweep_settings, test_clock()) == 0
    assert len(compared_review_pairs(app)) == 2

    # The comparisons were run by the worker, and the report, which ranks the strong papers, shows them.
    assert app.connection.execute("SELECT COUNT(*) FROM comparisons").fetchone()[0] == 2
    test_clock.advance(hours=HOURS_TO_PASS_THE_FIRST_CUTOFF)
    report_text = publish(app)
    comparisons_section = report_text.split("### Comparisons", 1)[1]
    for (comparison_id,) in app.connection.execute("SELECT comparison_id FROM comparisons"):
        assert f"../comparisons/{comparison_id}.md" in comparisons_section
    app.close()


def test_the_sweep_skips_reviews_below_the_threshold_and_takes_the_best_scores_first(
    tmp_path,
    test_clock,  # noqa: F811
    monkeypatch,
):
    app = open_app(tmp_path, NO_COMPARISONS_AT_COMMIT)
    strong_paper_id = add_reviewed_papers(app, 1, strong=True)[0]  # 82, the oldest review
    weak_paper_ids = add_reviewed_papers(app, 2, strong=False, first_number=10)  # 44, newer
    review_ids = review_id_by_paper_id(app)
    assert compared_review_pairs(app) == [], "a daily limit of 0 queues nothing at commit"

    offered_review_ids: list[str] = []
    monkeypatch.setattr(
        comparison_queue,
        "queue_comparison_for_review",
        lambda connection, queue_settings, review_id, moment: offered_review_ids.append(review_id),
    )
    settings = comparison_queue_settings(app.config, app.load_active_topics())
    settings = replace(settings, comparisons=replace(settings.comparisons, daily_comparison_jobs=10))
    with write_transaction(app.connection):
        queue_comparisons_for_recent_reviews(app.connection, settings, test_clock())
    assert offered_review_ids == [review_ids[strong_paper_id]], "the weak reviews are below the floor of 65"

    offered_review_ids.clear()
    with write_transaction(app.connection):
        queue_comparisons_for_recent_reviews(
            app.connection, replace(settings, minimum_reading_priority=40), test_clock()
        )
    newest_weak_first = sorted(
        (review_ids[paper_id] for paper_id in weak_paper_ids),
        key=lambda review_id: app.connection.execute(
            "SELECT completed_at FROM reviews WHERE review_id = ?", (review_id,)
        ).fetchone()[0],
        reverse=True,
    )
    assert offered_review_ids[0] == review_ids[strong_paper_id], "the best score comes first, though it is oldest"
    assert sorted(offered_review_ids[1:]) == sorted(newest_weak_first)
    app.close()
