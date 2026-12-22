"""A person's yes/no grades (a filled-in label sheet) as ground truth for the ranking and for the model's abstract
ratings.

The grades only measure. Nothing here writes one to the database or gives one to the learned fusion, whose labels are
what they always are: assessed readings, example papers, abstract ratings and the verdicts of the Relevant / Not
relevant buttons (`paperwatch feedback`). A graded paper that also has such a verdict for the topic, or is an example
paper, is left out and counted: the ranking was told the answer, so ranking it right would prove nothing.

    build_operator_grade_cases   matches the rows to the topics and papers of this database: what was found, left out
                                 or unknown, and one benchmark case per topic with both answers
    format_operator_grades       the same as text: the answers per topic beside the model's abstract ratings
"""

from __future__ import annotations

import math
import sqlite3
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from paperwatch.config import ScreeningSettings
from paperwatch.core.abstract_triage import MAXIMUM_TRIAGE_RATING, MINIMUM_TRIAGE_RATING
from paperwatch.core.clock import utc_now
from paperwatch.core.identifiers import PAPER_ID_PREFIX, is_internal_id
from paperwatch.core.plurals import count_noun
from paperwatch.core.topic_records import ActiveTopic
from paperwatch.pipeline.evaluation.label_sheet import LabelSheet, SheetGrade, name_rows
from paperwatch.pipeline.evaluation.ranking_benchmark import RankingCase
from paperwatch.pipeline.evaluation.ranking_cases import CaseSet
from paperwatch.pipeline.evaluation.ranking_report import format_table
from paperwatch.pipeline.evaluation.ranking_scoring_adapter import stored_signal_pools
from paperwatch.storage.abstract_triage_store import load_current_ratings
from paperwatch.storage.evaluation_queries import load_topic_paper_ids_by_raw_score
from paperwatch.storage.paper_feedback import load_effective_feedback
from paperwatch.topics.research_profile import load_active_seed_library_paper_ids
from paperwatch.topics.topic_validation import TOPIC_KEY_PATTERN

RATINGS_BEST_FIRST = tuple(range(MAXIMUM_TRIAGE_RATING, MINIMUM_TRIAGE_RATING - 1, -1))


@dataclass(frozen=True)
class GradedTopic:
    """The measured papers of one topic by answer, each as the model's current abstract rating (None: not rated)."""

    topic_key: str
    yes_ratings: tuple[int | None, ...]
    no_ratings: tuple[int | None, ...]


@dataclass(frozen=True)
class OperatorGrades:
    """What became of the rows of a label sheet."""

    row_count: int
    graded_count: int
    left_out_count: int  # graded papers the ranking has learned from: a verdict for the topic, or an example paper
    not_found: tuple[str, ...]  # one line per graded row whose topic or paper this database does not rank
    topics: tuple[GradedTopic, ...]

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "rows": self.row_count,
            "graded": self.graded_count,
            "left_out": self.left_out_count,
            "not_found": list(self.not_found),
            "topics": [
                {
                    "topic": topic.topic_key,
                    "yes": len(topic.yes_ratings),
                    "no": len(topic.no_ratings),
                    "abstract_ratings": {
                        "yes": _count_ratings(topic.yes_ratings),
                        "no": _count_ratings(topic.no_ratings),
                    },
                }
                for topic in self.topics
            ],
        }


def build_operator_grade_cases(
    connection: sqlite3.Connection,
    topics: tuple[ActiveTopic, ...],
    screening_settings: ScreeningSettings,
    label_sheet: LabelSheet,
    *,
    with_triage_labels: bool,
) -> tuple[OperatorGrades, CaseSet]:
    """What the sheet holds for this database, and one case per topic with at least one yes and one no. The pool of a
    case is every paper screened for the topic, from the stored signals, so a graded paper stands where the ranking
    puts it; only the graded papers are measured. Reads `connection`, never writes. `with_triage_labels`: as promotion
    passes it (abstract triage on)."""
    topic_by_key = {topic.topic_key: topic for topic in topics}
    example_paper_ids = load_active_seed_library_paper_ids(connection, topics)
    graded_topic_ids = {
        topic_by_key[grade.topic_key].topic_id for grade in label_sheet.grades if grade.topic_key in topic_by_key
    }
    papers_with_verdict = {
        (feedback.topic_id, feedback.paper_id)
        for feedback in load_effective_feedback(connection, tuple(sorted(graded_topic_ids)))
    }
    ranked_paper_ids = {
        topic_id: set(load_topic_paper_ids_by_raw_score(connection, topic_id)) - example_paper_ids
        for topic_id in graded_topic_ids
    }
    left_out_count = 0
    not_found: list[str] = []
    answers_by_topic_id: dict[str, dict[str, bool]] = {}
    for grade in label_sheet.grades:
        topic = topic_by_key.get(grade.topic_key)
        if topic is None:
            not_found.append(_describe_unknown_topic(grade))
        elif grade.paper_id in example_paper_ids or (topic.topic_id, grade.paper_id) in papers_with_verdict:
            left_out_count += 1
        elif grade.paper_id not in ranked_paper_ids[topic.topic_id]:
            not_found.append(_describe_unknown_paper(grade))
        else:
            answers_by_topic_id.setdefault(topic.topic_id, {})[grade.paper_id] = grade.would_read

    ratings = load_current_ratings(connection, {topic.topic_id: topic.relevance_sha256 for topic in topics})
    measurable = {
        topic_id: ranked_paper_ids[topic_id]
        for topic_id, answers in answers_by_topic_id.items()
        if len(set(answers.values())) == 2
    }
    pools = (
        stored_signal_pools(
            connection,
            screening_settings,
            topics,
            measurable,
            moment=utc_now(),
            with_labels=True,
            with_triage_labels=with_triage_labels,
        )
        if measurable
        else {}
    )
    graded_topics: list[GradedTopic] = []
    cases: list[RankingCase] = []
    skipped: list[tuple[str, str]] = []
    for topic in topics:
        answers = answers_by_topic_id.get(topic.topic_id, {})
        if not answers:
            continue
        rating_by_answer: dict[bool, list[int | None]] = {True: [], False: []}
        for paper_id, would_read in answers.items():
            rating_by_answer[would_read].append(ratings.get(paper_id, {}).get(topic.topic_id))
        graded_topics.append(
            GradedTopic(topic.topic_key, tuple(rating_by_answer[True]), tuple(rating_by_answer[False]))
        )
        pool = pools.get(topic.topic_id)
        if pool is None:
            skipped.append(
                (
                    topic.topic_key,
                    "the topic has no relevance input"
                    if topic.topic_id in measurable
                    else "it takes a paper you would read and one you would not",
                )
            )
            continue
        cases.append(
            RankingCase(
                topic_key=topic.topic_key,
                case_label="graded papers",
                pool=pool,
                grades={paper_id: float(would_read) for paper_id, would_read in answers.items()},
                stable_names={paper_id: paper_id for paper_id in pool.paper_ids},
                only_graded_papers=True,
            )
        )
    grades = OperatorGrades(
        row_count=label_sheet.row_count,
        graded_count=len(label_sheet.grades),
        left_out_count=left_out_count,
        not_found=tuple(not_found),
        topics=tuple(graded_topics),
    )
    return grades, CaseSet(tuple(cases), tuple(skipped), _notes_for_the_reader(cases) if cases else ())


def _describe_unknown_topic(grade: SheetGrade) -> str:
    """The key is repeated only when it has the form of one: the cell may hold anything."""
    known_form = TOPIC_KEY_PATTERN.match(grade.topic_key) is not None
    return f"row {grade.row_number}: " + (
        f"{grade.topic_key} is not an active topic" if known_form else "the topic column holds no topic key"
    )


def _describe_unknown_paper(grade: SheetGrade) -> str:
    if not is_internal_id(grade.paper_id, PAPER_ID_PREFIX):
        return f"row {grade.row_number}: the paper column holds no paper id"
    return f"row {grade.row_number}: {grade.paper_id} was not screened for {grade.topic_key} in this database"


def _notes_for_the_reader(cases: Sequence[RankingCase]) -> tuple[str, ...]:
    return (
        (
            "Pairs in order: of every paper you would read and every paper you would not, in the same topic, how often "
            f"the first stands above the second. {_describe_chance(cases)}"
        ),
        (
            "The sheet samples three bands of each topic (promoted, just below, and the rest), so the numbers say how "
            "well the order separates your yes from your no. They do not say what share of the promoted papers you "
            "would read, nor how many good papers stand far down or were never collected."
        ),
        (
            "Your grades only measure: they are not stored and never train the ranking. The Relevant / Not relevant "
            "verdicts do."
        ),
    )


def _describe_chance(cases: Sequence[RankingCase]) -> str:
    """How many pairs a random order would get right, with the range of two standard deviations (the variance of the
    Mann-Whitney statistic, added over the topics)."""
    pair_count, variance = 0, 0.0
    for case in cases:
        yes_count = sum(grade > 0 for grade in case.grades.values())
        no_count = len(case.grades) - yes_count
        pair_count += yes_count * no_count
        variance += yes_count * no_count * (yes_count + no_count + 1) / 12
    margin = 2 * math.sqrt(variance)
    lowest, highest = max(0, math.floor(pair_count / 2 - margin)), min(pair_count, math.ceil(pair_count / 2 + margin))
    return (
        f"Of these {count_noun(pair_count, 'pair')}, an order by chance gets half right and usually lands between "
        f"{lowest} and {highest}; two rows a few pairs apart are equally good as far as this sheet can tell."
    )


def _count_ratings(ratings: Sequence[int | None]) -> dict[str, int]:
    """{rating, or "none": papers}, best rating first."""
    counts = Counter(ratings)
    return {**{str(rating): counts[rating] for rating in RATINGS_BEST_FIRST}, "none": counts[None]}


def _describe_rated_pairs(topics: Sequence[GradedTopic]) -> tuple[str, str]:
    """Of the pairs of two rated papers with different answers: "41 of 60" in the right order, and how many tie."""
    in_order = tied = compared = 0
    for topic in topics:
        for yes_rating in topic.yes_ratings:
            for no_rating in topic.no_ratings:
                if yes_rating is not None and no_rating is not None:
                    compared += 1
                    in_order += yes_rating > no_rating
                    tied += yes_rating == no_rating
    return (f"{in_order} of {compared}", str(tied)) if compared else ("-", "-")


def format_operator_grades(grades: OperatorGrades) -> list[str]:
    """The sheet's counts, then per topic (and over all) the model's abstract ratings of the papers of each answer.
    Names topics by key and unknown papers by id: no question, title or file name."""
    measured_count = sum(len(topic.yes_ratings) + len(topic.no_ratings) for topic in grades.topics)
    lines = [
        (
            f"Your grades: {grades.graded_count} of {count_noun(grades.row_count, 'row')} graded, "
            f"{measured_count} of them measured"
        )
    ]
    if grades.left_out_count:
        lines.append(
            f"Left out: {count_noun(grades.left_out_count, 'graded paper')} with a Relevant / Not relevant verdict or "
            "named as an example paper: the ranking has learned from those"
        )
    if grades.not_found:
        lines.append(f"Not found: {count_noun(len(grades.not_found), 'graded row')}")
        lines += [f"  {row_message}" for row_message in name_rows(grades.not_found)]
    if not grades.topics:
        return lines
    groups: list[tuple[str, tuple[GradedTopic, ...]]] = [(topic.topic_key, (topic,)) for topic in grades.topics]
    if len(groups) > 1:
        groups.append(("all topics", grades.topics))
    rows = []
    for group_name, topics in groups:
        yes_ratings = [rating for topic in topics for rating in topic.yes_ratings]
        no_ratings = [rating for topic in topics for rating in topic.no_ratings]
        yes_counts, no_counts = _count_ratings(yes_ratings), _count_ratings(no_ratings)
        rows.append(
            [f"{group_name}: {len(yes_ratings)} yes", *map(str, yes_counts.values()), *_describe_rated_pairs(topics)]
        )
        rows.append([f"{group_name}: {len(no_ratings)} no", *map(str, no_counts.values()), "", ""])
    lines += ["", "The model's abstract rating of the same papers (4 = on the question, 0 = unrelated):"]
    lines += format_table(
        ["your grade", *map(str, RATINGS_BEST_FIRST), "not rated", "pairs in order", "same rating"], rows
    )
    return lines
