"""Valid, deterministic answers for the evidence-reading roles, built from the role input (offline fake backend).

The fake model has no weights, so it cannot read. These builders produce answers that pass every host check and are
made only of the paper's own words: a review of an abstract quotes the abstract's sentences in the places they belong
(what the paper asks, what it does, what it found, what it concedes), and a topic assessment rates how much of a
paper's vocabulary it shares with the topic's question and example papers. That is enough for the offline vertical
slice, the tests and `paperwatch demo` to drive the real pipeline (packets, evidence checks, stage results, scoring,
notes, report) end to end and produce text that reads like a rough outline, never like an invented claim. Text that
is not a quotation avoids digits, so the number check always passes.
Keyed by role name; a role without a builder gets the schema's minimal instance (paperwatch.models.fake_client).
`build_fake_model_client` gives the fake backend these builders.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from paperwatch.models.fake_client import FAKE_CAPABILITIES, AnswerBuilder, FakeModelClient, ScriptedAnswer
from paperwatch.models.types import ModelCapabilities, TokenUsage

FAKE_EXCERPT_WORDS = 8
MAXIMUM_FAKE_QUOTED_WORDS = 40  # well under the host's limit for one excerpt
# A sentence of an abstract that concedes something: the fake files it under limitations.
LIMITATION_CUE_PATTERN = re.compile(
    r"\b(degrad\w*|however|limit\w*|fail\w*|sensitive|struggl\w*|worse|unable|caveat\w*|vanish\w*|but)\b", re.IGNORECASE
)
VOCABULARY_WORD_PATTERN = re.compile(r"[a-z]{4,}")
VOCABULARY_PREFIX_LENGTH = 5  # a crude stem: "evaluate", "evaluation" and "evaluating" share it
VOCABULARY_STOP_WORDS = frozenset(
    [
        "should",
        "when",
        "their",
        "which",
        "from",
        "that",
        "this",
        "with",
        "have",
        "been",
        "into",
        "than",
        "does",
        "what",
        "where",
        "while",
        "about",
        "using",
        "used",
        "only",
        "both",
        "such",
        "these",
        "those",
        "each",
        "more",
        "most",
        "also",
        "over",
        "under",
        "between",
        "among",
        "could",
        "would",
        "there",
        "then",
        "them",
        "they",
        "very",
        "will",
        "being",
        "were",
        "your",
        "across",
    ]
)
# Shares of a paper's vocabulary (overlap with the topic's question plus overlap with its example papers) that
# earn a rating of 1, 2, 3 and 4. Chosen on the bundled demo corpus, where the relevant papers sit above 0.5.
FIT_RATING_THRESHOLDS = (0.2, 0.3, 0.42, 0.55)
# Shares of a topic's wording (question and example titles) that a candidate's title and abstract use, for the abstract
# triage ratings 1, 2, 3 and 4. Chosen on the bundled demo corpus: its relevant papers mostly reach 3 or 4.
FAKE_TRIAGE_RATING_THRESHOLDS = (0.1, 0.2, 0.3, 0.4)


def _excerpt_of(passage_text: str) -> str | None:
    words = passage_text.split()
    return " ".join(words[:FAKE_EXCERPT_WORDS]) if len(words) >= 3 else None


def _first_quotable_passage(passages: list[Mapping[str, Any]]) -> tuple[str, str] | None:
    for passage in passages:
        excerpt = _excerpt_of(passage["text"])
        if excerpt:
            return passage["passage_id"], excerpt
    return None


def _insufficient(statement: str = "insufficient evidence (offline fake model)") -> dict[str, Any]:
    return {"statement": statement, "evidence_status": "insufficient_evidence", "supporting_passage_ids": []}


def build_fake_section_notes(role_input: Mapping[str, Any]) -> dict[str, Any]:
    quotable = _first_quotable_passage(role_input["passages"])
    findings = (
        []
        if quotable is None
        else [
            {
                "claim": quotable[1],
                "conditions": "",
                "passage_id": quotable[0],
                "excerpt": quotable[1],
                "finding_kind": "other",
            }
        ]
    )
    return {
        "section_summary": "Offline fake notes of this section.",
        "findings": findings,
        "reviewer_inferences": [],
        "ambiguous_passages": [],
        "parser_problems": [],
        "insufficient_evidence": quotable is None,
    }


def _quoted_words(passage_text: str) -> str:
    """The passage, or its first words when it is long: always a contiguous quotation."""
    words = passage_text.split()
    return " ".join(words[:MAXIMUM_FAKE_QUOTED_WORDS])


def _statement(passage: Mapping[str, Any] | None) -> dict[str, Any]:
    if passage is None:
        return _insufficient()
    return {
        "statement": _quoted_words(passage["text"]),
        "evidence_status": "supported",
        "supporting_passage_ids": [passage["passage_id"]],
    }


def _finding_of(passage: Mapping[str, Any]) -> dict[str, Any]:
    quotation = _quoted_words(passage["text"])
    return {"claim": quotation, "conditions": "", "passage_id": passage["passage_id"], "excerpt": quotation}


def _results_passage(passages: list[Mapping[str, Any]]) -> Mapping[str, Any]:
    """Where a paper states what it found: the first passage from the third on that states a number, else the first
    that does, else the third (or the only one)."""
    for candidates in (passages[2:], passages):
        for passage in candidates:
            if any(character.isdigit() for character in passage["text"]):
                return passage
    return passages[2] if len(passages) > 2 else passages[0]


def build_fake_review(role_input: Mapping[str, Any]) -> dict[str, Any]:
    """A review that files the paper's own sentences where they belong: the first passage as the research question,
    the second as the method, the third as the evaluation setting, the one that states a number as the result, and the first other one
    after the second that sounds like a concession as the limitation. A text of fewer than three usable passages leaves the rest out."""
    if role_input["reading_mode"] == "passages":
        passages = [passage for passage in role_input["passages"] if len(passage["text"].split()) >= 3]
        quotable = _first_quotable_passage(passages)
    else:
        passages = []
        quoted_findings = [finding for entry in role_input["section_notes"] for finding in entry["notes"]["findings"]]
        quotable = (quoted_findings[0]["passage_id"], quoted_findings[0]["excerpt"]) if quoted_findings else None
    review = {
        "one_sentence_summary": "Offline fake review: the fake model quotes the opening words of the text.",
        "research_question": _insufficient(),
        "method": _insufficient(),
        "evaluation_setting": _insufficient(),
        "assumptions": [],
        "results": [],
        "limitations": [],
        "reviewer_inferences": [],
        "ambiguous_passages": [],
        "parser_problems": [],
        "insufficient_evidence": quotable is None,
    }
    if passages:
        by_position = {position: passage for position, passage in enumerate(passages)}
        results_passage = _results_passage(passages)
        concession = next(
            (
                passage
                for passage in passages[2:]
                if passage is not results_passage and LIMITATION_CUE_PATTERN.search(passage["text"])
            ),
            None,
        )
        review["one_sentence_summary"] = _quoted_words(by_position.get(1, by_position[0])["text"])
        review["research_question"] = _statement(by_position[0])
        review["method"] = _statement(by_position.get(1))
        review["evaluation_setting"] = _statement(by_position.get(2))
        review["results"] = [_finding_of(results_passage)]
        if concession is not None:
            review["limitations"] = [
                {
                    "statement": _quoted_words(concession["text"]),
                    "stated_by": "authors",
                    "supporting_passage_ids": [concession["passage_id"]],
                }
            ]
    elif quotable is not None:
        passage_id, excerpt = quotable
        review["research_question"] = {
            "statement": "The opening passage states what the paper is about.",
            "evidence_status": "supported",
            "supporting_passage_ids": [passage_id],
        }
        review["results"] = [{"claim": excerpt, "conditions": "", "passage_id": passage_id, "excerpt": excerpt}]
    return review


def _vocabulary_of(text: str) -> set[str]:
    return {
        word[:VOCABULARY_PREFIX_LENGTH]
        for word in VOCABULARY_WORD_PATTERN.findall(text.lower())
        if word not in VOCABULARY_STOP_WORDS
    }


def _rating_from_share(share: float) -> int:
    return sum(1 for threshold in FIT_RATING_THRESHOLDS if share >= threshold)


def _reading_text_of(role_input: Mapping[str, Any]) -> str:
    reading = role_input["reading"]
    findings = " ".join(finding["claim"] for finding in reading["results"])
    return " ".join(
        [
            role_input["paper"]["title"],
            reading["summary"],
            reading["research_question"],
            reading["method"],
            reading["evaluation_setting"],
            findings,
        ]
    )


def _shared_vocabulary_share(paper_vocabulary: set[str], other_vocabulary: set[str], *, of_other: bool) -> float:
    shared = len(paper_vocabulary & other_vocabulary)
    denominator = len(other_vocabulary) if of_other else len(paper_vocabulary)
    return shared / denominator if denominator else 0.0


def build_fake_topic_assessments(role_input: Mapping[str, Any]) -> dict[str, Any]:
    """Rate each topic by the words the paper shares with the topic's question and example papers (see the module
    docstring). The ratings, explanations and rationale state that, in words and without numbers."""
    paper_vocabulary = _vocabulary_of(_reading_text_of(role_input))
    reading_has_results = bool(role_input["reading"]["results"])
    assessments = []
    for topic in role_input["topics"]:
        question_share = _shared_vocabulary_share(paper_vocabulary, _vocabulary_of(topic["question"]), of_other=True)
        seed_shares = {
            anchor["seed_id"]: _shared_vocabulary_share(
                paper_vocabulary, _vocabulary_of(f"{anchor['title']} {anchor['abstract']}"), of_other=False
            )
            for anchor in topic["seed_anchors"]
        }
        seed_share = max(seed_shares.values(), default=0.0)
        question_fit = _rating_from_share(question_share + seed_share)
        ratings = {
            "question_fit": (
                question_fit,
                "Offline stand-in rating from the words the paper shares with the topic's question and example papers.",
            ),
            "method_fit": (
                _rating_from_share(seed_share + 0.1),
                "Offline stand-in rating from how much of the paper's wording the example papers share.",
            ),
            "evidence_strength": (
                3 if reading_has_results else 1,
                "Offline stand-in rating: the review quotes a result, and an abstract alone caps this rating.",
            ),
        }
        if topic["comparison_available"]:
            ratings["relative_value"] = (
                max(0, question_fit - 1),
                "Offline stand-in rating: a close fit adds more than a loose one.",
            )
        closest_seed_ids = [
            seed_id for seed_id, share in sorted(seed_shares.items(), key=lambda item: -item[1]) if share >= 0.25
        ][:1]
        assessments.append(
            {
                "topic_id": topic["topic_id"],
                "ratings": {name: {"rating": rating, "explanation": why} for name, (rating, why) in ratings.items()},
                "rationale": _rationale_for(question_fit),
                "matched_seed_ids": closest_seed_ids,
                "compared_review_ids": [anchor["review_id"] for anchor in topic["review_anchors"][:1]],
            }
        )
    return {"topic_assessments": assessments}


def _rationale_for(question_fit: int) -> str:
    descriptions: Sequence[str] = (
        "Shares almost no wording with this topic.",
        "Shares a little wording with this topic.",
        "Shares some wording with this topic's question and example papers.",
        "Shares much of its wording with this topic's question and example papers.",
        "Shares most of its wording with this topic's question and example papers.",
    )
    return f"{descriptions[question_fit]} (Offline stand-in: it compares words, it does not read.)"


def build_fake_abstract_triage(role_input: Mapping[str, Any]) -> dict[str, Any]:
    """Rate each candidate 0-4 by the share of the topic's wording (question and example titles) that its title and
    abstract use, at most 2 without an abstract. Stable for the same texts; the reason says it compares words."""
    topic = role_input["topic"]
    topic_vocabulary = _vocabulary_of(" ".join([topic["question"], *topic["example_paper_titles"]]))
    ratings = []
    for candidate in role_input["candidates"]:
        paper_vocabulary = _vocabulary_of(f"{candidate['title']} {candidate['abstract'] or ''}")
        share = _shared_vocabulary_share(paper_vocabulary, topic_vocabulary, of_other=True)
        rating = sum(1 for threshold in FAKE_TRIAGE_RATING_THRESHOLDS if share >= threshold)
        if candidate["abstract"] is None:
            rating = min(rating, 2)
        ratings.append(
            {
                "candidate_id": candidate["candidate_id"],
                "rating": rating,
                "reason": f"{_rationale_for(rating)}",
            }
        )
    return {"ratings": ratings}


def build_fake_reference_selection(role_input: Mapping[str, Any]) -> dict[str, Any]:
    """Research role: choose the first candidate as a method source (citing its first context), no gap."""
    selections = []
    for candidate in role_input["candidates"][:1]:
        selections.append(
            {
                "candidate_id": candidate["candidate_id"],
                "role_in_parent": "method",
                "importance": 3,
                "explanation": "Offline fake choice: the first candidate offered.",
                "context_passage_ids": [context["passage_id"] for context in candidate["citation_contexts"][:1]],
            }
        )
    return {"selected_references": selections[: role_input["maximum_selections"]], "search_gap": []}


def _plain_title(title: str) -> str:
    """A title as the fake may say it: statements may not state numbers that no passage backs, so a title with a digit
    is not repeated."""
    return f"\u201c{title}\u201d" if not any(character.isdigit() for character in title) else "a paper"


def build_fake_comparison(role_input: Mapping[str, Any]) -> dict[str, Any]:
    """Comparison role: quote the first passage of each review; conditions only partially comparable, so it
    names a condition difference and ranks nothing."""
    evidence = []
    for review in role_input["reviews"]:
        quotable = _first_quotable_passage(review["passages"])
        if quotable is not None:
            evidence.append({"review_id": review["review_id"], "passage_id": quotable[0], "excerpt": quotable[1]})
    both_cited = len(evidence) == len(role_input["reviews"])
    titles = " and ".join(_plain_title(review.get("title", "")) for review in role_input["reviews"])
    return {
        "conditions_comparability": "partially_comparable",
        "condition_differences": [
            {
                "dimension": "evaluation_setting",
                "statement": f"Offline stand-in: {titles} do not describe the same evaluation setting.",
                "evidence": evidence[:1],
            }
        ]
        if evidence
        else [],
        "agreements": [{"statement": f"Offline stand-in: {titles} address the same question.", "evidence": evidence}]
        if both_cited
        else [],
        "differences": [],
        "result_ranking": [],
        "reader_conclusion": {
            "statement": "Offline stand-in conclusion: read both with their conditions in mind.",
            "evidence": evidence if both_cited else [],
        },
        "insufficient_evidence": not both_cited,
    }


def build_fake_report_synthesis(role_input: Mapping[str, Any]) -> dict[str, Any]:
    """Report writer: name the papers in report order, connect the first two that answer the same topic, and give each
    paper's own abstract sentence as the reason to read it (quoted, and cited at its first words)."""
    papers = role_input["papers"]
    evidence_by_review_id: dict[str, list[dict[str, str]]] = {}
    for paper in papers:
        quotable = _first_quotable_passage(paper["passages"])
        evidence_by_review_id[paper["review_id"]] = (
            []
            if quotable is None
            else [{"review_id": paper["review_id"], "passage_id": quotable[0], "excerpt": quotable[1]}]
        )
    all_evidence = [item for items in evidence_by_review_id.values() for item in items]
    first_paper = papers[0]
    same_topic_papers = [paper for paper in papers if paper["best_topic_id"] == first_paper["best_topic_id"]][:2]
    connected_evidence = [item for paper in same_topic_papers for item in evidence_by_review_id[paper["review_id"]]]
    listed_titles = ", ".join(_plain_title(paper["title"]) for paper in papers[:3])
    return {
        "overview": {
            "statement": f"Offline stand-in overview. The reading list for today starts with {listed_titles}.",
            "evidence": all_evidence[:2],
        },
        "connected_findings": [
            {
                "statement": "Offline stand-in finding: "
                f"{' and '.join(_plain_title(paper['title']) for paper in same_topic_papers)} "
                "answer the same research question, so read their abstracts side by side.",
                "evidence": connected_evidence,
                "comparison_ids": [comparison["comparison_id"] for comparison in role_input["comparisons"][:1]],
            }
        ]
        if len(same_topic_papers) == 2 and len(connected_evidence) == 2
        else [],
        "read_first": {
            "review_id": first_paper["review_id"],
            "explanation": "Offline stand-in: it has the highest reading priority of the papers selected today.",
            "evidence": evidence_by_review_id[first_paper["review_id"]],
        },
        "paper_reasons": [
            {
                "review_id": paper["review_id"],
                "reason_to_read": _reason_to_read(paper),
                "evidence": evidence_by_review_id[paper["review_id"]],
            }
            for paper in papers
        ],
    }


def _reason_to_read(paper: Mapping[str, Any]) -> str:
    quotable = _first_quotable_passage(paper["passages"])
    if quotable is None:
        return "Offline stand-in: no passage of this review could be quoted."
    passage_text = next(passage["text"] for passage in paper["passages"] if passage["passage_id"] == quotable[0])
    return f"Offline stand-in: its own abstract says: {_quoted_words(passage_text)}"


def build_fake_phrase_suggestions(role_input: Mapping[str, Any]) -> dict[str, Any]:
    """One phrase from the first paper's first three title words, unless the topic has it already."""
    known = {" ".join(phrase.casefold().split()) for phrase in role_input["topic"]["phrases"]}
    suggestions = []
    for paper in role_input["papers"][:1]:
        phrase = " ".join(paper["title"].split()[:3])
        if phrase and phrase.casefold() not in known:
            suggestions.append({"phrase": phrase, "reason": "Offline fake suggestion.", "paper_id": paper["paper_id"]})
    return {"suggestions": suggestions}


FAKE_ANSWER_BUILDERS_BY_ROLE: dict[str, AnswerBuilder] = {
    "section_reader": build_fake_section_notes,
    "reviewer": build_fake_review,
    "topic_assessor": build_fake_topic_assessments,
    "research": build_fake_reference_selection,
    "comparison": build_fake_comparison,
    "writer": build_fake_report_synthesis,
    "phrase_suggester": build_fake_phrase_suggestions,
    "abstract_triage": build_fake_abstract_triage,
}


def build_fake_model_client(
    canned_final_answers_by_role: dict[str, ScriptedAnswer] | None = None,
    *,
    response_delay_seconds: float = 0.0,
    capabilities: ModelCapabilities = FAKE_CAPABILITIES,
    usage_per_call: TokenUsage | None = None,
) -> FakeModelClient:
    """The offline fake backend, answering the evidence-reading roles with FAKE_ANSWER_BUILDERS_BY_ROLE."""
    return FakeModelClient(
        canned_final_answers_by_role,
        answer_builders_by_role=FAKE_ANSWER_BUILDERS_BY_ROLE,
        response_delay_seconds=response_delay_seconds,
        capabilities=capabilities,
        usage_per_call=usage_per_call or TokenUsage(input_tokens=0, output_tokens=0),
    )
