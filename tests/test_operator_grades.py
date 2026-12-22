"""`paperwatch evaluate ranking --labels`: a person's yes/no grades, read from a sheet any spreadsheet program may have
saved, measured against the stored ranking and the model's abstract ratings, and never used to train."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import PaperwatchHome, open_existing_test_database, open_test_database

from paperwatch.app.corpus_loading import load_corpus_into_database
from paperwatch.app.ranking_evaluation import (
    LABEL_SOURCE_OPERATOR_GRADES,
    RankingEvaluationOptions,
    evaluate_operator_grades,
)
from paperwatch.config import ScreeningSettings
from paperwatch.core.clock import utc_now_timestamp
from paperwatch.core.errors import SourceInputError
from paperwatch.core.graded_corpus import load_graded_corpus
from paperwatch.core.topic_records import ActiveTopic
from paperwatch.models.text_embedders import HashingTestEmbedder
from paperwatch.pipeline.evaluation.label_sample import LABEL_COLUMNS, draw_label_sample, write_label_sheet
from paperwatch.pipeline.evaluation.label_sheet import (
    ANSWER_COLUMN,
    PAPER_COLUMN,
    TOPIC_COLUMN,
    LabelSheet,
    SheetGrade,
    read_label_sheet,
)
from paperwatch.pipeline.evaluation.operator_grades import build_operator_grade_cases, format_operator_grades
from paperwatch.pipeline.evaluation.ranking_metrics import (
    PairCounts,
    average_ranking_metrics,
    compute_ranking_metrics,
)
from paperwatch.pipeline.evaluation.ranking_report import format_ranking_report
from paperwatch.pipeline.screening.candidate_screening import screen_candidates
from paperwatch.pipeline.screening.topic_screening_profiles import build_topic_screening_profiles
from paperwatch.storage.abstract_triage_store import TriageRatingRecord, record_triage_answers
from paperwatch.storage.database import write_transaction
from paperwatch.storage.paper_feedback import FeedbackVerdict, insert_feedback
from paperwatch.storage.read_only_database import open_read_only_database
from paperwatch.topics.active_topics import load_active_topics
from paperwatch.topics.research_profile import load_active_seed_library_paper_ids

HASHING_SETTINGS = replace(ScreeningSettings(), embedding_backend="hashing")
TOPIC_KEY = "rag-evaluation"
OTHER_TOPIC_KEY = "battery-health"
PAPER = "p_0123456789abcdef"


# --------------------------------------------------------------------------------------------------------------------
# Reading the sheet
# --------------------------------------------------------------------------------------------------------------------


def _write_sheet(path: Path, sheet_text: str, *, encoding: str = "utf-8") -> Path:
    path.write_bytes(sheet_text.encode(encoding))
    return path


def _answers(sheet: LabelSheet) -> list[bool]:
    return [grade.would_read for grade in sheet.grades]


@pytest.mark.parametrize(
    ("answer", "would_read"),
    [("yes", True), ("Y", True), ("1", True), ("TRUE", True), (" Yes ", True)]
    + [("no", False), ("N", False), ("0", False), ("False", False), ("NO", False)],
)
def test_every_way_to_write_yes_and_no_is_understood(tmp_path: Path, answer: str, would_read: bool) -> None:
    sheet = read_label_sheet(
        _write_sheet(tmp_path / "labels.csv", f"topic_key,paper_id,would_read\n{TOPIC_KEY},{PAPER},{answer}\n")
    )
    assert sheet.grades == (SheetGrade(2, TOPIC_KEY, PAPER, would_read),)


@pytest.mark.parametrize("separator", [",", ";", "\t"])
@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252"])
def test_a_sheet_saved_by_another_program_reads_the_same(tmp_path: Path, separator: str, encoding: str) -> None:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, delimiter=separator, lineterminator="\r\n")
    writer.writerow(["My notes", "Would_Read", "title", "PAPER_ID", "topic_key"])  # extra, reordered, other case
    writer.writerow(["", "yes", "M\u00fcller, A.; a title\nover two lines", PAPER, TOPIC_KEY])
    writer.writerow(["", "", "", "", ""])
    writer.writerow(["later", "", "not graded", "p_1111111111111111", TOPIC_KEY])
    writer.writerow(["", "NO", "third", "p_2222222222222222", TOPIC_KEY])
    sheet = read_label_sheet(_write_sheet(tmp_path / "labels.csv", buffer.getvalue(), encoding=encoding))
    assert sheet.row_count == 3, "the empty row is not a row"
    assert [(grade.row_number, grade.paper_id, grade.would_read) for grade in sheet.grades] == [
        (2, PAPER, True),
        (5, "p_2222222222222222", False),
    ], "rows are numbered as a spreadsheet numbers them, whatever a cell or a line break holds"


def test_every_wrong_answer_is_named_by_its_row_and_a_long_one_is_not_repeated(tmp_path: Path) -> None:
    private_text = "my private question about a very specific thing"
    rows = [f"{TOPIC_KEY},{PAPER},maybe", f"{TOPIC_KEY},{PAPER},{private_text}", f"{TOPIC_KEY},{PAPER},yes"]
    with pytest.raises(SourceInputError) as refused:
        read_label_sheet(_write_sheet(tmp_path / "labels.csv", "\n".join(["topic_key,paper_id,would_read", *rows])))
    assert "2 rows cannot be read" in str(refused.value)
    assert refused.value.detail_lines == (
        "row 2: would_read holds 'maybe', not yes or no",
        f"row 3: would_read holds a text of {len(private_text)} characters, not yes or no",
    )
    many_wrong = "topic_key,paper_id,would_read\n" + f"{TOPIC_KEY},{PAPER},x\n" * 13
    with pytest.raises(SourceInputError) as refused:
        read_label_sheet(_write_sheet(tmp_path / "labels.csv", many_wrong))
    assert len(refused.value.detail_lines) == 11 and refused.value.detail_lines[-1] == "and 3 more"


def test_a_repeated_row_counts_once_and_two_different_answers_for_one_paper_are_refused(tmp_path: Path) -> None:
    header, row = "topic_key,paper_id,would_read\n", f"{TOPIC_KEY},{PAPER},"
    assert _answers(read_label_sheet(_write_sheet(tmp_path / "a.csv", f"{header}{row}yes\n{row}Y\n"))) == [True]
    with pytest.raises(SourceInputError) as refused:
        read_label_sheet(_write_sheet(tmp_path / "b.csv", f"{header}{row}yes\n{row}no\n"))
    assert refused.value.detail_lines == ("row 3: the answer differs from row 2, the same paper",)


def test_a_file_that_is_no_label_sheet_says_what_is_missing(tmp_path: Path) -> None:
    with pytest.raises(SourceInputError, match="topic_key, paper_id, would_read"):
        read_label_sheet(_write_sheet(tmp_path / "other.csv", "name,value\na,1\n"))
    with pytest.raises(SourceInputError, match="topic_key, paper_id, would_read"):
        read_label_sheet(_write_sheet(tmp_path / "empty.csv", ""))
    with pytest.raises(SourceInputError, match="cannot read label sheet"):
        read_label_sheet(tmp_path / "nothing.csv")


# --------------------------------------------------------------------------------------------------------------------
# Pairs in the right order
# --------------------------------------------------------------------------------------------------------------------


def test_pairs_in_order_are_counted_and_added_up_over_topics() -> None:
    first = compute_ranking_metrics(["a", "x", "b", "y"], {"a": 1.0, "b": 1.0, "x": 0.0, "y": 0.0}, count_pairs=True)
    assert first.pairs == PairCounts(in_order=3, compared=4)  # only x stands above a yes it should not
    second = compute_ranking_metrics(["x", "a"], {"a": 1.0, "x": 0.0}, cutoffs=(1,), count_pairs=True)
    mean = average_ranking_metrics([first, second])
    assert mean.pairs == PairCounts(in_order=3, compared=5)
    assert mean.recall == {1: 0.0, 10: 1.0, 30: 1.0}, "a cutoff is averaged over the topics measured at it"
    assert compute_ranking_metrics(["a", "x"], {"a": 1.0}).pairs is None, "an ungraded item is no 'no'"


# --------------------------------------------------------------------------------------------------------------------
# The grades against this database's ranking
# --------------------------------------------------------------------------------------------------------------------


def _load_screened_corpus(connection: sqlite3.Connection) -> None:
    """The invented corpus with every candidate screened, as `collect` leaves it."""
    load_corpus_into_database(connection, load_graded_corpus())
    topics = load_active_topics(connection)
    screen_candidates(
        connection,
        HASHING_SETTINGS,
        build_topic_screening_profiles(connection, topics, HASHING_SETTINGS, "hashing-test-v1:256"),
        active_seed_paper_ids=load_active_seed_library_paper_ids(connection, topics),
        build_embedder=HashingTestEmbedder,
    )


@pytest.fixture
def corpus_connection(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    connection = open_test_database(tmp_path / "state" / "paperwatch.sqlite3")
    _load_screened_corpus(connection)
    yield connection
    connection.close()


def _topic(connection: sqlite3.Connection, topic_key: str) -> ActiveTopic:
    return next(topic for topic in load_active_topics(connection) if topic.topic_key == topic_key)


def _papers_by_intended_grade(connection: sqlite3.Connection, topic_key: str) -> dict[str, int]:
    """{paper id: the corpus's 0-4 grade} of every candidate of the topic."""
    grade_by_title = {paper.title: paper.grade_for(topic_key) for paper in load_graded_corpus().papers}
    rows = connection.execute(
        """SELECT paper.paper_id, paper.title FROM candidate_topic_scores AS score
           JOIN papers AS paper ON paper.paper_id = score.paper_id WHERE score.topic_id = ? ORDER BY paper.title""",
        (_topic(connection, topic_key).topic_id,),
    )
    return {row["paper_id"]: grade_by_title[row["title"]] for row in rows}


def _sheet_of(answers: dict[tuple[str, str], bool], *, ungraded_rows: int = 0) -> LabelSheet:
    grades = tuple(
        SheetGrade(row_number, topic_key, paper_id, would_read)
        for row_number, ((topic_key, paper_id), would_read) in enumerate(answers.items(), start=2)
    )
    return LabelSheet(len(grades) + ungraded_rows, grades)


def _graded_topic(connection: sqlite3.Connection, topic_key: str, *, count: int) -> dict[tuple[str, str], bool]:
    """Grades for `count` candidates of the topic, about half yes (the corpus's better half) and half no."""
    by_grade = sorted(_papers_by_intended_grade(connection, topic_key).items(), key=lambda item: (-item[1], item[0]))
    chosen = by_grade[: count // 2] + by_grade[-(count - count // 2) :]
    return {(topic_key, paper_id): grade >= 2 for paper_id, grade in chosen}


def _evaluate(connection: sqlite3.Connection, sheet: LabelSheet, **options):
    return evaluate_operator_grades(connection, HASHING_SETTINGS, sheet, RankingEvaluationOptions(**options))


def test_the_graded_papers_are_measured_where_the_whole_ranking_puts_them(corpus_connection) -> None:
    answers = _graded_topic(corpus_connection, TOPIC_KEY, count=16)
    grades, result = _evaluate(corpus_connection, _sheet_of(answers, ungraded_rows=3), cutoffs=(5, 10, 30))
    assert result is not None and result.label_source == LABEL_SOURCE_OPERATOR_GRADES
    assert (grades.row_count, grades.graded_count, grades.left_out_count, grades.not_found) == (19, 16, 0, ())
    by_name = {row.configuration.name: row.mean for row in result.configurations}
    yes_count = sum(answers.values())
    configured, meaningless = by_name["configured"].pairs, by_name["only:citation_prior"].pairs
    assert configured is not None and meaningless is not None
    assert configured.compared == yes_count * (16 - yes_count) > 0
    assert configured.in_order > 0.8 * configured.compared, "the corpus's relevant papers rank high"
    assert meaningless.in_order < configured.in_order, "a signal nobody has cannot tell yes from no"
    assert set(by_name["configured"].recall) == {5, 10}, "@30 says nothing about 16 graded papers"
    report = "\n".join(format_ranking_report(result))
    assert f"{configured.in_order} of {configured.compared}" in report
    assert "recall@10" in report and "recall@30" not in report
    assert "Not measured: the top 30: no topic has more than 30 graded papers" in report


def test_few_grades_are_reported_as_counts_alone(corpus_connection) -> None:
    _grades, result = _evaluate(corpus_connection, _sheet_of(_graded_topic(corpus_connection, TOPIC_KEY, count=6)))
    assert result is not None
    report = "\n".join(format_ranking_report(result))
    assert "pairs in order" in report and "of 9" in report
    for metric in ("recall@", "MRR", "nDCG@10 "):
        assert metric not in report
    assert "0." not in report.split("Change:")[0], "no share or decimal of six papers"
    assert "by chance gets half right and usually lands between 0 and 9" in report


def test_the_grades_do_not_influence_the_order_they_are_compared_with(corpus_connection, tmp_path: Path) -> None:
    """If a grade trained anything, turning every answer round would change the order. The connection cannot write."""
    answers = {
        **_graded_topic(corpus_connection, TOPIC_KEY, count=16),
        **_graded_topic(corpus_connection, OTHER_TOPIC_KEY, count=12),
    }
    read_only_connection = open_read_only_database(tmp_path / "state" / "paperwatch.sqlite3")
    _grades, result = _evaluate(read_only_connection, _sheet_of(answers))
    _grades, turned_result = _evaluate(
        read_only_connection, _sheet_of({pair: not would_read for pair, would_read in answers.items()})
    )
    read_only_connection.close()
    assert result is not None and turned_result is not None
    assert len(result.configurations) > 15 and result.topics_evaluated == (TOPIC_KEY, OTHER_TOPIC_KEY)
    for row, turned_row in zip(result.configurations, turned_result.configurations, strict=True):
        assert row.mean.pairs is not None and turned_row.mean.pairs is not None
        assert row.mean.pairs.in_order + turned_row.mean.pairs.in_order == row.mean.pairs.compared


def test_the_learned_fusion_gets_its_usual_labels_and_none_of_the_grades(corpus_connection) -> None:
    topic = _topic(corpus_connection, TOPIC_KEY)
    (_key, with_verdict), *graded = _graded_topic(corpus_connection, TOPIC_KEY, count=12)
    with write_transaction(corpus_connection):
        insert_feedback(
            corpus_connection,
            paper_id=with_verdict,
            topic_id=topic.topic_id,
            verdict=FeedbackVerdict.NOT_RELEVANT,
            note=None,
            given_by="cli",
            given_at=utc_now_timestamp(),
        )
    _grades, case_set = build_operator_grade_cases(
        corpus_connection,
        load_active_topics(corpus_connection),
        HASHING_SETTINGS,
        _sheet_of(_graded_topic(corpus_connection, TOPIC_KEY, count=12)),
        with_triage_labels=True,
    )
    (case,) = case_set.cases
    labels = case.pool.inputs.topics[topic.topic_id].labels
    assert labels[with_verdict][0] is False, "a verdict trains the learned fusion here as it does in promotion"
    assert set(case.grades) == {paper_id for _key, paper_id in graded}
    assert not labels.keys() & case.grades.keys()


def test_papers_the_ranking_learned_from_are_left_out_and_counted(corpus_connection) -> None:
    answers = _graded_topic(corpus_connection, TOPIC_KEY, count=12)
    with_verdict, for_every_topic, *_rest = [paper_id for _topic_key, paper_id in answers]
    topics = load_active_topics(corpus_connection)
    example_paper = min(load_active_seed_library_paper_ids(corpus_connection, topics))
    with write_transaction(corpus_connection):
        for paper_id, topic_id in (
            (with_verdict, _topic(corpus_connection, TOPIC_KEY).topic_id),
            (for_every_topic, None),
        ):
            insert_feedback(
                corpus_connection,
                paper_id=paper_id,
                topic_id=topic_id,
                verdict=FeedbackVerdict.RELEVANT,
                note=None,
                given_by="cli",
                given_at=utc_now_timestamp(),
            )
    grades, result = _evaluate(corpus_connection, _sheet_of({**answers, (TOPIC_KEY, example_paper): True}))
    assert grades.left_out_count == 3 and grades.not_found == ()
    assert result is not None and result.configurations[0].mean.pairs is not None
    assert result.configurations[0].mean.pairs.compared == 4 * 6, "two of the six yes papers carry a verdict"
    assert "Left out: 3 graded papers with a Relevant / Not relevant verdict" in "\n".join(
        format_operator_grades(grades)
    )
    # A verdict for another topic teaches this topic's ranking nothing about the paper.
    grades, _result = _evaluate(corpus_connection, _sheet_of({(OTHER_TOPIC_KEY, with_verdict): False}))
    assert grades.left_out_count == 0


def test_unknown_topics_and_papers_are_counted_and_named_without_repeating_other_text(corpus_connection) -> None:
    answers = {
        **_graded_topic(corpus_connection, TOPIC_KEY, count=8),
        ("old-topic", PAPER): True,
        (TOPIC_KEY, PAPER): True,
        ("my private question, moved one column", PAPER): True,
        (TOPIC_KEY, "a title in the wrong column"): False,
    }
    grades, result = _evaluate(corpus_connection, _sheet_of(answers))
    assert result is not None, "the rest is still measured"
    assert grades.not_found == (
        "row 10: old-topic is not an active topic",
        f"row 11: {PAPER} was not screened for {TOPIC_KEY} in this database",
        "row 12: the topic column holds no topic key",
        "row 13: the paper column holds no paper id",
    )
    assert "Not found: 4 graded rows" in "\n".join(format_operator_grades(grades))


def test_a_topic_without_both_answers_is_named_and_a_sheet_without_any_measures_nothing(corpus_connection) -> None:
    all_no = {
        (OTHER_TOPIC_KEY, paper_id): False
        for paper_id in list(_papers_by_intended_grade(corpus_connection, OTHER_TOPIC_KEY))[:5]
    }
    grades, result = _evaluate(corpus_connection, _sheet_of(all_no))
    assert result is None
    assert f"{OTHER_TOPIC_KEY}: 0 yes" in "\n".join(format_operator_grades(grades))
    assert "0 of 7 rows graded" in "\n".join(format_operator_grades(_evaluate(corpus_connection, LabelSheet(7, ()))[0]))
    _grades, result = _evaluate(
        corpus_connection, _sheet_of({**_graded_topic(corpus_connection, TOPIC_KEY, count=8), **all_no})
    )
    assert result is not None and result.topics_evaluated == (TOPIC_KEY,)
    assert result.topics_skipped == ((OTHER_TOPIC_KEY, "it takes a paper you would read and one you would not"),)


def test_the_models_abstract_ratings_stand_beside_the_answers_and_only_current_ones_count(corpus_connection) -> None:
    topic = _topic(corpus_connection, TOPIC_KEY)
    answers = _graded_topic(corpus_connection, TOPIC_KEY, count=8)
    yes_papers = [paper_id for (_key, paper_id), would_read in answers.items() if would_read]
    no_papers = [paper_id for (_key, paper_id), would_read in answers.items() if not would_read]
    assert (len(yes_papers), len(no_papers)) == (4, 4)

    def rate(ratings: dict[str, int], relevance_sha256: str) -> None:
        with write_transaction(corpus_connection):
            record_triage_answers(
                corpus_connection,
                topic_id=topic.topic_id,
                relevance_sha256=relevance_sha256,
                ratings=[TriageRatingRecord(paper_id, rating, "why") for paper_id, rating in ratings.items()],
                unanswered_paper_ids=(),
                model_name="fake",
                model_identity="fake",
                job_id=None,
                moment=utc_now_timestamp(),
            )

    rate(
        {yes_papers[0]: 4, yes_papers[1]: 3, yes_papers[2]: 1, no_papers[0]: 3, no_papers[1]: 0},
        topic.relevance_sha256,
    )
    rate({yes_papers[3]: 4}, "the hash of an earlier question")
    grades, _result = _evaluate(corpus_connection, _sheet_of(answers))
    lines = format_operator_grades(grades)
    header = next(line for line in lines if line.startswith("your grade"))
    yes_line = next(line for line in lines if line.startswith(f"{TOPIC_KEY}: 4 yes"))
    no_line = next(line for line in lines if line.startswith(f"{TOPIC_KEY}: 4 no"))
    assert header.split("grade")[1].split() == [
        "4",
        "3",
        "2",
        "1",
        "0",
        "not",
        "rated",
        "pairs",
        "in",
        "order",
        "same",
        "rating",
    ]
    # 4 beats 3 and 0; 3 ties with 3 and beats 0; 1 loses to 3 and beats 0.
    assert yes_line.split("yes")[1].split() == ["1", "1", "0", "1", "0", "1", "4", "of", "6", "1"]
    assert no_line.split("no")[1].split() == ["0", "1", "0", "0", "1", "2"]
    (topic_json,) = grades.to_json_dict()["topics"]
    assert topic_json["abstract_ratings"]["yes"] == {"4": 1, "3": 1, "2": 0, "1": 1, "0": 0, "none": 1}


# --------------------------------------------------------------------------------------------------------------------
# The command
# --------------------------------------------------------------------------------------------------------------------


@pytest.fixture
def screened_home(initialized_home: PaperwatchHome) -> PaperwatchHome:
    initialized_home.use_hashing_test_embedder()
    connection = open_existing_test_database(initialized_home.home_dir / "state" / "paperwatch.sqlite3")
    _load_screened_corpus(connection)
    connection.close()
    return initialized_home


def _fill_in(sheet_path: Path) -> None:
    """Answer every row as the corpus intends and save it with semicolons, as many spreadsheet programs do."""
    corpus_paper_by_title = {paper.title: paper for paper in load_graded_corpus().papers}
    with sheet_path.open(encoding="utf-8", newline="") as sheet_file:
        rows = list(csv.DictReader(sheet_file))
    for row in rows:
        row["would_read"] = "TRUE" if corpus_paper_by_title[row["title"]].grade_for(row["topic_key"]) >= 2 else "FALSE"
    with sheet_path.open("w", encoding="utf-8-sig", newline="") as sheet_file:
        writer = csv.DictWriter(sheet_file, fieldnames=LABEL_COLUMNS, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def test_from_the_sample_to_the_measured_ranking_as_a_user_runs_it(screened_home: PaperwatchHome) -> None:
    home = screened_home
    assert {TOPIC_COLUMN, PAPER_COLUMN, ANSWER_COLUMN} <= set(LABEL_COLUMNS)
    sheet_path = home.home_dir / "my labels.csv"
    sampled = home.run_cli("label-sample", str(sheet_path))
    assert sampled.exit_code == 0, sampled.stderr
    assert sampled.stdout.splitlines()[-1].endswith(f"paperwatch evaluate ranking --labels '{sheet_path}'")

    empty = home.run_cli("evaluate", "ranking", "--labels", str(sheet_path))
    assert empty.exit_code == 0 and "Not measured" in empty.stdout
    assert home.query("SELECT COUNT(*) FROM ranking_evaluation_runs")[0][0] == 0

    _fill_in(sheet_path)
    first = home.run_cli("evaluate", "ranking", "--labels", str(sheet_path))
    assert first.exit_code == 0, first.stderr
    assert "your own grades" in first.stdout and "pairs in order" in first.stdout
    assert "never train the ranking" in first.stdout and "no earlier run" in first.stdout
    second = home.run_cli("evaluate", "ranking", "--labels", str(sheet_path))
    assert "Change since the run of" in second.stdout and "(same settings)" in second.stdout
    assert [tuple(row) for row in home.query("SELECT DISTINCT label_source FROM ranking_evaluation_runs")] == [
        ("operator_grades",)
    ]
    assert home.query("SELECT COUNT(*) FROM paper_feedback")[0][0] == 0, "a grade is not a verdict"

    stored = home.query("SELECT label_source_detail, result_json FROM ranking_evaluation_runs LIMIT 1")[0]
    for corpus_topic in load_graded_corpus().topics:
        for output in (first.stdout, stored["label_source_detail"], stored["result_json"]):
            assert corpus_topic.question not in output and "my labels" not in output


def test_json_output_has_the_grades_beside_the_result(screened_home: PaperwatchHome) -> None:
    sheet_path = screened_home.home_dir / "labels.csv"
    assert screened_home.run_cli("label-sample", str(sheet_path)).exit_code == 0
    _fill_in(sheet_path)
    result = screened_home.run_cli("evaluate", "ranking", "--labels", str(sheet_path), "--json", "--no-record")
    assert result.exit_code == 0, result.stderr
    document = json.loads(result.stdout)
    (run,) = document["results"]
    configured = run["configurations"][0]["mean"]
    pair_count = sum(topic["yes"] * topic["no"] for topic in document["grades"]["topics"])
    assert configured["pairs_compared"] == pair_count > configured["pairs_in_order"] > 0
    assert screened_home.query("SELECT COUNT(*) FROM ranking_evaluation_runs")[0][0] == 0


def test_a_wrong_answer_fails_with_its_row_and_the_source_exit_code(screened_home: PaperwatchHome) -> None:
    sheet_path = _write_sheet(
        screened_home.home_dir / "labels.csv", f"topic_key,paper_id,would_read\n{TOPIC_KEY},{PAPER},perhaps\n"
    )
    result = screened_home.run_cli("evaluate", "ranking", "--labels", str(sheet_path))
    assert result.exit_code == 7
    assert "FAILED [source]" in result.stderr and "row 2: would_read holds 'perhaps'" in result.stderr


def test_labels_exclude_the_other_sources_and_the_perfect_rater(screened_home: PaperwatchHome) -> None:
    sheet_path = str(screened_home.home_dir / "labels.csv")
    combined = screened_home.run_cli("evaluate", "ranking", "--labels", sheet_path, "--held-out-seeds")
    assert combined.exit_code == 2 and "not allowed with" in combined.stderr
    with_oracle = screened_home.run_cli("evaluate", "ranking", "--labels", sheet_path, "--oracle-triage")
    assert with_oracle.exit_code == 2 and "--oracle-triage cannot be used with --labels" in with_oracle.stderr


def test_the_written_sheet_reads_back_ungraded(corpus_connection, tmp_path: Path) -> None:
    topics = load_active_topics(corpus_connection)
    sample = draw_label_sample(corpus_connection, topics, sample_size=40, seed=3)
    write_label_sheet(corpus_connection, topics, sample, tmp_path / "labels.csv")
    assert read_label_sheet(tmp_path / "labels.csv") == LabelSheet(len(sample), ())
