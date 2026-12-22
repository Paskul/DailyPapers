"""The main result and the limitation each ranked paper of a daily report shows, and its single citation of each."""

from __future__ import annotations

import json

from test_collection import test_clock  # noqa: F401  (pytest fixture)
from test_daily_report import (
    FIRST_REPORT_DATE,
    HOURS_TO_PASS_THE_FIRST_CUTOFF,
    add_reviewed_papers,
    app,  # noqa: F401
    publish,
)

from paperwatch.pipeline.reporting.reading_highlights import limitation, main_result


def test_the_first_result_and_limitation_of_a_reading_are_its_highlights():
    content = {
        "results": [
            {"claim": "A", "conditions": " on set X ", "passage_id": "P2", "number_passage_ids": ["P3", "P2"]},
            {"claim": "B", "conditions": "", "passage_id": "P4"},
        ],
        "limitations": [{"statement": "Small sample.", "stated_by": "reviewer", "supporting_passage_ids": ["P5"]}],
    }
    result, found = main_result(content), limitation(content)
    assert result is not None and found is not None
    assert (result.claim, result.conditions, result.passage_ids) == ("A", "on set X", ("P2", "P3"))
    assert (found.statement, found.inferred_by_reviewer, found.passage_ids) == ("Small sample.", True, ("P5",))
    assert main_result({"results": []}) is None and limitation({}) is None


def set_reading(app, paper_id: str, **changes) -> None:  # noqa: F811
    [review_json] = app.connection.execute("SELECT review_json FROM reviews WHERE paper_id = ?", (paper_id,)).fetchone()
    app.connection.execute(
        "UPDATE reviews SET review_json = ? WHERE paper_id = ?",
        (json.dumps({**json.loads(review_json), **changes}), paper_id),
    )


def entry_of(report_text: str, title: str) -> str:
    ranked = report_text.split("## Ranked papers")[1].split("\n## ")[0]
    return next(part for part in ranked.split("\n### ") if title in part)


def test_each_ranked_paper_shows_its_main_result_and_limitation_cited_once(app, test_clock):  # noqa: F811
    first, second, third = add_reviewed_papers(app, 3, strong=True)
    result = {"claim": "Monitors <b>stop</b> 9 of 10 runs", "conditions": "one robot", "passage_id": "A1"}
    stated = {"statement": "Only one robot.", "supporting_passage_ids": ["A1"]}
    set_reading(app, first, results=[result], limitations=[{**stated, "stated_by": "authors"}])
    set_reading(app, second, results=[result], limitations=[{**stated, "stated_by": "reviewer"}])
    set_reading(app, third, results=[], limitations=[])
    test_clock.advance(hours=HOURS_TO_PASS_THE_FIRST_CUTOFF)
    report_text = publish(app, FIRST_REPORT_DATE)

    entry = entry_of(report_text, "study 01")
    assert "**Main result.** Monitors \\<b\\>stop" in entry or "**Main result.** Monitors &lt;b&gt;stop" in entry
    assert "<b>" not in entry
    assert "Conditions: one robot — [#" in entry and "**Limitation.** Only one robot. — [#" in entry
    assert entry.index("**Summary.**") < entry.index("**Main result.**") < entry.index("**Why read it.**")
    assert "Cited:" not in report_text
    assert "**Limitation** (inferred by the reviewer, not stated by the authors). Only one robot." in entry_of(
        report_text, "study 02"
    )
    bare = entry_of(report_text, "study 03")
    assert "Main result" not in bare and "Limitation" not in bare
