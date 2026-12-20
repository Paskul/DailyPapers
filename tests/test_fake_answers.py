"""The offline fake model's answers are made of the paper's own words and pass the host's evidence checks."""

from __future__ import annotations

import pytest

from paperwatch.config.sections.display import MAXIMUM_BANNER_CHARACTERS, DisplaySettings, validate_display_settings
from paperwatch.core.errors import ConfigurationError
from paperwatch.core.graded_corpus import load_graded_corpus
from paperwatch.pipeline.fulltext.passages import build_abstract_passages
from paperwatch.rendering.notes import render_banner_lines
from paperwatch.roles.evidence_checks import check_numbers_occur_in_passages
from paperwatch.roles.evidence_fields import MAXIMUM_SINGLE_STATEMENT_CHARACTERS, check_finding_list, check_statement
from paperwatch.roles.fake_answers import build_fake_review, build_fake_topic_assessments

CORPUS = load_graded_corpus()


def review_input_of(corpus_paper):
    passages = [
        passage.as_model_input() for passage in build_abstract_passages(corpus_paper.title, corpus_paper.abstract)
    ]
    return {"reading_mode": "passages", "passages": passages}, {
        passage["passage_id"]: passage["text"] for passage in passages
    }


@pytest.mark.parametrize("corpus_paper", CORPUS.papers, ids=lambda corpus_paper: corpus_paper.paper_id)
def test_a_fake_review_of_every_corpus_abstract_passes_the_hosts_evidence_checks(corpus_paper):
    role_input, passage_text_by_id = review_input_of(corpus_paper)
    review = build_fake_review(role_input)
    problems = []
    for field_name in ("research_question", "method", "evaluation_setting"):
        problems += check_statement(
            review[field_name], passage_text_by_id, field_name, MAXIMUM_SINGLE_STATEMENT_CHARACTERS
        )
    problems += check_finding_list(review["results"], passage_text_by_id, "results")
    problems += check_numbers_occur_in_passages(
        review["one_sentence_summary"], ["A1", "A2", "A3"], passage_text_by_id, "one_sentence_summary"
    )
    assert problems == []


def test_a_fake_review_files_the_abstracts_own_sentences_where_they_belong():
    paper = next(corpus_paper for corpus_paper in CORPUS.papers if corpus_paper.paper_id == "demo-0041")
    role_input, passage_text_by_id = review_input_of(paper)
    review = build_fake_review(role_input)
    assert review["research_question"]["supporting_passage_ids"] == ["A1"]
    assert review["method"]["statement"] == passage_text_by_id["A2"]
    assert review["one_sentence_summary"] == passage_text_by_id["A2"]
    assert review["results"][0]["passage_id"] == "A3"  # the sentence that states the numbers
    assert review["limitations"][0]["supporting_passage_ids"] == ["A4"]  # "Accuracy degraded ..."
    assert paper.title not in review["one_sentence_summary"]  # the summary quotes; it does not invent


def test_a_fake_review_of_a_title_only_record_says_the_evidence_is_insufficient():
    role_input = {"reading_mode": "passages", "passages": [{"passage_id": "T1", "section": "Title", "text": "Short"}]}
    review = build_fake_review(role_input)
    assert review["insufficient_evidence"] is True and review["results"] == []


def test_a_fake_assessment_rates_a_paper_that_shares_the_topics_words_above_one_that_does_not():
    topic = CORPUS.topics[2]  # battery health
    related = next(paper for paper in CORPUS.papers if paper.grade_for(topic.topic_key) == 4 and not paper.is_seed)
    unrelated = next(paper for paper in CORPUS.papers if not paper.relevant_to)
    seed_anchors = [
        {"seed_id": f"example:{seed.paper_id}", "title": seed.title, "abstract": seed.abstract}
        for seed in (CORPUS.paper(seed_id) for seed_id in topic.seed_paper_ids)
    ]

    def question_fit_of(corpus_paper):
        review = build_fake_review(review_input_of(corpus_paper)[0])
        role_input = {
            "paper": {"title": corpus_paper.title},
            "reading": {
                "summary": review["one_sentence_summary"],
                "research_question": review["research_question"]["statement"],
                "method": review["method"]["statement"],
                "evaluation_setting": review["evaluation_setting"]["statement"],
                "results": review["results"],
            },
            "topics": [
                {
                    "topic_id": "tpc_1",
                    "question": topic.question,
                    "comparison_available": False,
                    "seed_anchors": seed_anchors,
                    "review_anchors": [],
                }
            ],
        }
        [assessment] = build_fake_topic_assessments(role_input)["topic_assessments"]
        return assessment["ratings"]["question_fit"]["rating"], assessment

    related_fit, related_assessment = question_fit_of(related)
    unrelated_fit, _ = question_fit_of(unrelated)
    assert related_fit >= 3 > unrelated_fit
    assert not any(
        character.isdigit() for character in related_assessment["rationale"]
    )  # nothing to back with evidence


def test_the_display_banner_is_one_short_line_and_is_escaped_in_markdown():
    validate_display_settings(DisplaySettings(banner="Example data"))
    with pytest.raises(ConfigurationError, match="single line"):
        validate_display_settings(DisplaySettings(banner="two\nlines"))
    with pytest.raises(ConfigurationError, match="longer than"):
        validate_display_settings(DisplaySettings(banner="x" * (MAXIMUM_BANNER_CHARACTERS + 1)))
    assert render_banner_lines("") == []
    [rendered_line, blank_line] = render_banner_lines("*bold* [link](http://x)")
    assert "\\*bold\\*" in rendered_line and blank_line == ""
