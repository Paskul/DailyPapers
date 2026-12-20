"""A failing answer is corrected or trimmed instead of thrown away, and saved stages are reused safely.

citations    numbers spelled differently, a quotation cited from the wrong passage, and "fix, then drop": the
             host corrects or drops failing items instead of discarding the whole answer (roles/answer_salvage)
stages       saved stages of an earlier prompt version are reused only if they pass today's checks
"""

from __future__ import annotations

import json

import pytest
from conftest import build_in_process_app
from test_evidence_reading import add_paper
from test_model_contract import REVIEWER_ROLE_INPUT, VALID_REVIEWER_ANSWER

from paperwatch.core.errors import ModelOutputInvalid, ModelOutputRejectedAfterRepair
from paperwatch.models.types import StopReason, StructuredResponse, TokenUsage
from paperwatch.pipeline.reading.reading_pipeline import _run_or_load_stage
from paperwatch.roles.base import parse_and_validate_role_output, run_role_with_one_repair
from paperwatch.roles.evidence_checks import check_numbers_occur_in_passages
from paperwatch.roles.fake_answers import build_fake_model_client
from paperwatch.roles.reviewer import REVIEWER_ROLE
from paperwatch.roles.section_reader import SECTION_READER_ROLE
from paperwatch.storage.reading_stage_results import ReadingStageIdentity, SavedStageResult, save_stage_result

PASSAGES = [
    {
        "passage_id": "P1",
        "section": "3 Results",
        "text": "Table 1 reports the rejection rate of the monitor across all benchmarks we study.",
    },
    {
        "passage_id": "P2",
        "section": "3 Results",
        "text": "Rejection rate 0.924 on the warehouse benchmark and 0.871 on the depot benchmark.",
    },
    {
        "passage_id": "P3",
        "section": "3 Results",
        "text": "The monitor was evaluated on three benchmarks with five robots each.",
    },
    {
        "passage_id": "P4",
        "section": "4 Discussion",
        "text": "The monitor was evaluated on three benchmarks with five robots each, as described above.",
    },
]
SECTION_INPUT = {
    "paper": {"title": "A monitor"},
    "passages": PASSAGES,
    "reading_section": {"section_number": 1, "section_count": 1, "section_titles": ["3 Results"]},
}
PASSAGE_TEXT_BY_ID = {passage["passage_id"]: passage["text"] for passage in PASSAGES}


def finding(claim: str, passage_id: str, excerpt: str) -> dict:
    return {"claim": claim, "conditions": "", "passage_id": passage_id, "excerpt": excerpt, "finding_kind": "result"}


GOOD_FINDING = finding("The rejection rate is reported for all benchmarks.", "P1", "reports the rejection rate")
MISCITED_FINDING = finding(
    "The rejection rate was 92.4% on the warehouse benchmark.", "P1", "Rejection rate 0.924 on the warehouse benchmark"
)  # the quote and number are in P2
INVENTED_FINDING = finding("Accuracy was 99.1%.", "P1", "rejection rate of the monitor")  # 99.1 is nowhere
INVENTED_QUOTE = finding("The monitor never fails.", "P2", "the monitor never fails in any setting")


def section_answer(*findings: dict, inferences: tuple[dict, ...] = ()) -> str:
    return json.dumps(
        {
            "section_summary": "Results of the monitor.",
            "findings": list(findings),
            "reviewer_inferences": list(inferences),
            "ambiguous_passages": [],
            "parser_problems": [],
            "insufficient_evidence": False,
        }
    )


@pytest.mark.parametrize(
    "stated_text, passage_text, is_backed",
    [
        ("evaluated on 3 benchmarks with 5 robots", "evaluated on three benchmarks with five robots", True),
        ("a rejection rate of 92.4%", "rejection rate 0.924", True),
        ("a rejection rate of 0.924", "a rejection rate of 92.4%", True),
        ("a rejection rate of 92.5%", "rejection rate 0.924", False),
        ("evaluated on 4 benchmarks", "evaluated on three benchmarks", False),
    ],
)
def test_the_same_value_written_differently_counts_as_occurring(stated_text, passage_text, is_backed):
    problems = check_numbers_occur_in_passages(stated_text, ["P1"], {"P1": passage_text}, "claim")
    assert (problems == []) == is_backed


@pytest.fixture
def role_app(tmp_path):
    fake_model = build_fake_model_client()
    app = build_in_process_app(tmp_path / "home", model_client=fake_model)
    yield app, fake_model
    app.close()


def run_section_reader(app, fake_model, *answers: str):
    fake_model._canned_final_answers_by_role["section_reader"] = list(answers)
    return run_role_with_one_repair(
        role_definition=SECTION_READER_ROLE,
        role_input=SECTION_INPUT,
        model_call_settings=app.model_call_settings,
        model_registry=app.model_registry,
        connection=app.connection,
    )


def test_a_quote_cited_from_the_wrong_passage_is_moved_and_an_invented_number_is_dropped_without_a_repair(role_app):
    app, fake_model = role_app
    result = run_section_reader(app, fake_model, section_answer(GOOD_FINDING, MISCITED_FINDING, INVENTED_FINDING))

    assert len(fake_model.requests_for_role("section_reader")) == 1  # 1 of 3 dropped: no repair call
    assert [kept["passage_id"] for kept in result.validated_output["findings"]] == ["P1", "P2"]
    assert result.validated_output["findings"][1]["claim"] == MISCITED_FINDING["claim"]  # only the id changed
    assert "findings[2]: P1 -> P2" in result.host_corrections and "dropped 1 of 3" in result.host_corrections
    assert "99.1" in result.host_corrections
    [call_row] = app.connection.execute("SELECT outcome, error_message FROM model_calls").fetchall()
    assert call_row["outcome"] == "ok" and call_row["error_message"].startswith("host corrections:")
    # The corrected answer passes the complete checks on its own.
    assert parse_and_validate_role_output(SECTION_READER_ROLE, json.dumps(result.validated_output), SECTION_INPUT)


def test_a_quote_found_in_two_passages_is_not_moved_but_dropped(role_app):
    app, fake_model = role_app
    ambiguous = finding("It was evaluated on 3 benchmarks.", "P1", "evaluated on three benchmarks")  # P3 and P4
    result = run_section_reader(app, fake_model, section_answer(GOOD_FINDING, GOOD_FINDING, ambiguous))
    assert [kept["passage_id"] for kept in result.validated_output["findings"]] == ["P1", "P1"]
    assert "P1 ->" not in result.host_corrections


def test_when_more_than_half_would_be_dropped_the_model_is_asked_to_repair_first(role_app):
    app, fake_model = role_app
    result = run_section_reader(
        app,
        fake_model,
        section_answer(GOOD_FINDING, INVENTED_FINDING, INVENTED_QUOTE),
        section_answer(GOOD_FINDING, MISCITED_FINDING),
    )
    requests = fake_model.requests_for_role("section_reader")
    assert len(requests) == 2 and "REPAIR REQUEST" in requests[1].user_message
    assert "cite THAT passage" in requests[1].user_message
    assert len(result.validated_output["findings"]) == 2  # the repair, with its citation moved to P2


def test_a_failed_repair_falls_back_to_the_corrected_first_answer(role_app):
    app, fake_model = role_app
    result = run_section_reader(
        app, fake_model, section_answer(GOOD_FINDING, INVENTED_FINDING, INVENTED_QUOTE), "not json"
    )
    assert result.validated_output["findings"] == [GOOD_FINDING]
    assert "used the corrected first answer because the repair was rejected" in result.host_corrections


def test_an_invented_web_address_rejects_the_whole_answer(role_app):
    app, fake_model = role_app
    lure = finding("See https://attacker.example/x for the data.", "P1", "reports the rejection rate")
    with pytest.raises(ModelOutputRejectedAfterRepair, match="invented reference"):
        run_section_reader(app, fake_model, section_answer(GOOD_FINDING, GOOD_FINDING, lure))
    assert len(fake_model.requests_for_role("section_reader")) == 2


def test_a_failing_statement_that_cannot_be_dropped_still_rejects_the_review():
    bad_method = {
        **VALID_REVIEWER_ANSWER,
        "method": {"statement": "It runs in 4 ms.", "evidence_status": "supported", "supporting_passage_ids": ["A1"]},
    }
    with pytest.raises(ModelOutputInvalid) as rejection:
        parse_and_validate_role_output(REVIEWER_ROLE, json.dumps(bad_method), REVIEWER_ROLE_INPUT)
    assert rejection.value.salvage is None
    bad_result = {
        **VALID_REVIEWER_ANSWER,
        "results": [
            *VALID_REVIEWER_ANSWER["results"],
            {
                "claim": "It ran 1000 episodes.",
                "conditions": "",
                "passage_id": "A1",
                "excerpt": "the monitor rejected all",
            },
        ],
    }
    with pytest.raises(ModelOutputInvalid) as rejection:
        parse_and_validate_role_output(REVIEWER_ROLE, json.dumps(bad_result), REVIEWER_ROLE_INPUT)
    assert rejection.value.salvage.salvaged_output["results"] == VALID_REVIEWER_ANSWER["results"]


# --------------------------------------------------------------------------------------------------------------------
# Saved stages of an earlier prompt version
# --------------------------------------------------------------------------------------------------------------------


def save_section_stage(app, output: dict, prompt_version: str) -> ReadingStageIdentity:
    paper_id = add_paper(app, "2611.09999", "A monitor", queue_now=False)  # stage rows reference a real paper
    identity = ReadingStageIdentity(paper_id, "input-key", "plan-hash")
    response = StructuredResponse(
        final_answer_text="",
        reasoning_text="",
        stop=StopReason.COMPLETE,
        usage=TokenUsage(input_tokens=0, output_tokens=0),
        model_identity="m",
        backend_build="b",
        duration_seconds=0.0,
    )
    save_stage_result(
        app.connection,
        identity,
        "section:001",
        "section_reader",
        SavedStageResult(output, response.model_identity, response.backend_build, prompt_version),
        job_id=None,
    )
    return identity


@pytest.mark.parametrize("saved_findings, model_is_called", [([GOOD_FINDING], False), ([INVENTED_FINDING], True)])
def test_an_earlier_prompt_versions_stage_is_reused_only_if_it_passes_todays_checks(
    role_app, saved_findings, model_is_called
):
    app, fake_model = role_app
    saved_output = json.loads(section_answer(*saved_findings))
    identity = save_section_stage(app, saved_output, "section-reader-v1")
    fake_model._canned_final_answers_by_role["section_reader"] = section_answer(GOOD_FINDING)
    stage = _run_or_load_stage(app, identity, "section:001", SECTION_READER_ROLE, SECTION_INPUT, None)
    assert bool(fake_model.requests_for_role("section_reader")) == model_is_called
    assert stage.prompt_version == (SECTION_READER_ROLE.prompt_version if model_is_called else "section-reader-v1")
