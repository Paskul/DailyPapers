"""A paper that writes about reasoning tags ("<think>", "</think>") is read end to end by the local model client: the
tags the answer quotes are part of the answer, never mistaken for the model's own reasoning.

The worker runs in this process with the REAL llama.cpp client against a fake llama.cpp HTTP server, once for each
way the server may return reasoning: apart from the answer, not at all, or inline as a block before the answer.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import build_in_process_app, topic_id_by_key
from fake_llama_server import FakeLlamaServer

from paperwatch.app.worker.work_cycle import WorkCycleOutcome, run_single_work_cycle
from paperwatch.providers.fixture_source import RecordedFixtureSource
from paperwatch.security.egress_guard import build_local_model_policy, temporarily_armed_egress_policy
from paperwatch.storage.catalog import record_collected_paper
from paperwatch.storage.promotions import promote_paper_directly_and_queue_review

PAIRED_TAGS_SENTENCE = (
    "Reasoning models write their chain of thought between <think> and </think> tags before answering."
)
LONE_TAG_SENTENCE = "In 40 sampled responses, 37 began with a lone <think> tag."
PAPER_RECORD = {
    "provider": "fixture",
    "provider_paper_id": "synthetic-reasoning-tags-0001",
    "title": "How Robot Planners Expose Their Reasoning Tags (synthetic fixture)",
    "authors": ["A. Example"],
    "abstract": f"SYNTHETIC TEST RECORD, not a real paper. {PAIRED_TAGS_SENTENCE} {LONE_TAG_SENTENCE}",
    "first_published_date": "2026-11-18",
    "source_version": "v1",
}
INSUFFICIENT = {"statement": "insufficient evidence", "evidence_status": "insufficient_evidence"}
REVIEWER_ANSWER = json.dumps(
    {
        "one_sentence_summary": "Most sampled responses open with a <think> tag.",
        "research_question": {
            "statement": "How often do responses open with a <think> tag?",
            "evidence_status": "supported",
            "supporting_passage_ids": ["A2"],
        },
        "method": {**INSUFFICIENT, "supporting_passage_ids": []},
        "evaluation_setting": {**INSUFFICIENT, "supporting_passage_ids": []},
        "assumptions": [],
        "results": [
            {
                "claim": "Models reason between <think> and </think> tags.",
                "conditions": "reasoning models",
                "passage_id": "A2",
                "excerpt": "between <think> and </think> tags before answering",
            },
            {
                "claim": "37 of 40 sampled responses began with a lone <think> tag.",
                "conditions": "40 sampled responses",
                "passage_id": "A3",
                "excerpt": "37 began with a lone <think> tag",
            },
        ],
        "limitations": [],
        "reviewer_inferences": [],
        "ambiguous_passages": [],
        "parser_problems": [],
        "insufficient_evidence": False,
    }
)


def assessor_answer(topic_id: str) -> str:
    return json.dumps(
        {
            "topic_assessments": [
                {
                    "topic_id": topic_id,
                    "rationale": "Related.",
                    "ratings": {
                        name: {"rating": 2, "explanation": "e"}
                        for name in ("question_fit", "method_fit", "evidence_strength")
                    },
                    "matched_seed_ids": [],
                    "compared_review_ids": [],
                }
            ]
        }
    )


@pytest.mark.parametrize(
    ("server_reasoning_content", "inline_reasoning_prefix"),
    [
        ("(reasoning returned apart)", ""),
        (None, ""),
        (None, "<think>The answer must quote the tags exactly.</think>\n"),
    ],
    ids=["reasoning-apart", "no-reasoning", "inline-reasoning-block"],
)
def test_a_paper_about_reasoning_tags_is_read_end_to_end_with_its_quotations_intact(
    tmp_path: Path, server_reasoning_content: str | None, inline_reasoning_prefix: str
) -> None:
    topic_ids: list[str] = []
    reviewer_requests: list[str] = []

    def answer(chat_payload: dict) -> str:
        role_schema_name = chat_payload["response_format"]["json_schema"]["name"]
        if role_schema_name == "topic_assessor_output":
            return inline_reasoning_prefix + assessor_answer(topic_ids[0])
        reviewer_requests.append(chat_payload["messages"][1]["content"])
        return inline_reasoning_prefix + REVIEWER_ANSWER

    fixture_path = tmp_path / "reasoning_tags_paper.json"
    fixture_path.write_text(json.dumps([PAPER_RECORD]))
    with FakeLlamaServer(answer, reasoning_content=server_reasoning_content) as fake_server:
        app = build_in_process_app(
            tmp_path / "home",
            use_configured_model_backend=True,
            config_replacements={
                '"http://127.0.0.1:8080/v1"': f'"{fake_server.base_url}"',
                "retry_delay_seconds = 600": "retry_delay_seconds = 0",
            },
        )
        topic_ids.append(topic_id_by_key(app.connection, "team-safety"))
        (collected_record,) = RecordedFixtureSource(fixture_path).fetch_records()
        paper_id = record_collected_paper(app.connection, collected_record).paper_id
        promote_paper_directly_and_queue_review(app.connection, paper_id, max_attempts=3)
        with temporarily_armed_egress_policy(build_local_model_policy(fake_server.base_url, "work")):
            outcomes = []
            while (
                outcome := run_single_work_cycle(app, probe_paused_model_now=False).outcome
            ) != WorkCycleOutcome.NO_JOB_DUE:
                outcomes.append(outcome)

    assert WorkCycleOutcome.JOB_COMPLETED in outcomes
    assert len(reviewer_requests) == 1  # accepted at once: no repair call
    paper_status = app.connection.execute("SELECT status FROM papers WHERE paper_id = ?", (paper_id,)).fetchone()
    assert paper_status["status"] == "complete"
    review_json = app.connection.execute("SELECT review_json FROM reviews WHERE paper_id = ?", (paper_id,)).fetchone()
    stored_review = json.loads(review_json["review_json"])
    assert [result["excerpt"] for result in stored_review["results"]] == [
        "between <think> and </think> tags before answering",
        "37 began with a lone <think> tag",
    ]
    assert stored_review["one_sentence_summary"] == "Most sampled responses open with a <think> tag."
