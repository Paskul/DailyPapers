"""A benchmark case on the graded corpus where relevant papers have no abstract, as from a publisher that releases
none: they surface as notes, and they displace no readable paper from the promoted set."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from conftest import open_test_database

from paperwatch.app.corpus_loading import load_corpus_into_database
from paperwatch.config import ScreeningSettings
from paperwatch.core.graded_corpus import load_graded_corpus
from paperwatch.models.text_embedders import HashingTestEmbedder
from paperwatch.pipeline.admission_filter import ADMIT_EVERYTHING, AdmissionFilter
from paperwatch.pipeline.evaluation.filler_corpus import with_filler_papers
from paperwatch.pipeline.screening.screening_stage import run_screening_and_promotion
from paperwatch.pipeline.screening.signal_normalization import MINIMUM_TEXT_CLASS_SIZE
from paperwatch.storage.database import initialize_database, write_transaction
from paperwatch.topics.active_topics import load_active_topics
from paperwatch.topics.research_profile import load_active_seed_library_paper_ids

TODAY = date(2026, 12, 10)
MOMENT = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
SETTINGS = replace(
    ScreeningSettings(),
    embedding_backend="hashing",
    daily_promotion_limit=18,
    near_cutoff_promotions=0,
    minimum_unnormalized_score=0.0,
)
TITLE_ONLY_WORK_TYPE = "title-only-stand-in"  # marks the same papers in the baseline, where they are kept out


def corpus_home(tmp_path: Path, name: str):
    """The bundled corpus with filler papers; the abstracts of every other relevant non-seed paper and of enough
    filler papers to give the title-only class its own reference are removed."""
    corpus = with_filler_papers(load_graded_corpus(), 200)
    relevant = [
        paper.paper_id
        for paper in corpus.papers
        if not paper.is_seed and max(paper.relevant_to.values(), default=0) >= 3
    ]
    filler = [paper.paper_id for paper in corpus.papers if not paper.relevant_to and not paper.is_seed]
    title_only_corpus_ids = set(relevant[::2]) | set(filler[: MINIMUM_TEXT_CLASS_SIZE + 10])
    database_path = tmp_path / name / "catalog.sqlite3"
    database_path.parent.mkdir()
    initialize_database(database_path)
    connection = open_test_database(database_path)
    loaded = load_corpus_into_database(connection, corpus, today=TODAY)
    title_only_ids = {loaded.paper_id_by_corpus_id[corpus_id] for corpus_id in title_only_corpus_ids}
    relevant_title_only_ids = {loaded.paper_id_by_corpus_id[corpus_id] for corpus_id in relevant[::2]}
    with write_transaction(connection):
        for paper_id in title_only_ids:
            connection.execute("UPDATE papers SET abstract = NULL WHERE paper_id = ?", (paper_id,))
            connection.execute("UPDATE paper_editions SET abstract = NULL WHERE paper_id = ?", (paper_id,))
    return connection, title_only_ids, relevant_title_only_ids


def promote(connection, admission_filter: AdmissionFilter | None = None):
    topics = load_active_topics(connection)
    result = run_screening_and_promotion(
        connection,
        topics,
        SETTINGS,
        embedding_model_dir=Path("/nonexistent-model-dir"),
        max_attempts_per_job=3,
        active_seed_paper_ids=load_active_seed_library_paper_ids(connection, topics),
        report_timezone=ZoneInfo("UTC"),
        moment=MOMENT,
        build_embedder=HashingTestEmbedder,
        admission_filter=admission_filter or ADMIT_EVERYTHING,
    )
    promoted = {row[0] for row in connection.execute("SELECT paper_id FROM paper_promotions")}
    noted = {row[0] for row in connection.execute("SELECT paper_id FROM title_only_notes")}
    return result, promoted, noted


def titles_of(connection, paper_ids: set[str]) -> set[str]:
    rows = connection.execute("SELECT paper_id, title FROM papers").fetchall()
    return {row["title"] for row in rows if row["paper_id"] in paper_ids}


def test_relevant_papers_without_an_abstract_surface_as_notes_and_displace_no_readable_paper(tmp_path):
    connection, title_only_ids, relevant_title_only_ids = corpus_home(tmp_path, "with-title-only")
    _result, promoted, noted = promote(connection)

    assert len(promoted) == SETTINGS.daily_promotion_limit and not promoted & title_only_ids  # every slot is readable
    assert noted <= title_only_ids and noted & relevant_title_only_ids  # relevant title-only papers surface as notes
    notes_by_topic = connection.execute("SELECT topic_id, COUNT(*) FROM title_only_notes GROUP BY topic_id").fetchall()
    assert all(count <= 5 for _topic_id, count in notes_by_topic)
    assert (
        connection.execute(
            "SELECT COUNT(*) FROM jobs WHERE paper_id IN (SELECT paper_id FROM title_only_notes)"
        ).fetchone()[0]
        == 0
    )
    compared_within_class = connection.execute(
        "SELECT COUNT(*) FROM candidate_topic_scores WHERE title_only = 1"
    ).fetchone()[0]
    assert compared_within_class >= MINIMUM_TEXT_CLASS_SIZE  # the title-only papers had a reference of their own

    # The same corpus with the title-only papers kept out of the pools altogether promotes the same readable papers.
    baseline_connection, baseline_title_only_ids, _relevant = corpus_home(tmp_path, "readable-only")
    with write_transaction(baseline_connection):
        for paper_id in baseline_title_only_ids:
            baseline_connection.execute(
                "UPDATE papers SET work_type = ? WHERE paper_id = ?", (TITLE_ONLY_WORK_TYPE, paper_id)
            )
    _baseline_result, baseline_promoted, baseline_noted = promote(
        baseline_connection, AdmissionFilter(frozenset({TITLE_ONLY_WORK_TYPE}), frozenset())
    )
    assert not baseline_noted
    assert titles_of(connection, promoted) == titles_of(baseline_connection, baseline_promoted)  # ids differ per home
    connection.close()
    baseline_connection.close()


def test_the_notes_of_a_day_stay_out_of_the_next_days_pool(tmp_path):
    connection, _title_only_ids, _relevant = corpus_home(tmp_path, "two-days")
    _result, _promoted, noted = promote(connection)
    topics = load_active_topics(connection)
    run_screening_and_promotion(
        connection,
        topics,
        SETTINGS,
        embedding_model_dir=Path("/nonexistent-model-dir"),
        max_attempts_per_job=3,
        active_seed_paper_ids=load_active_seed_library_paper_ids(connection, topics),
        report_timezone=ZoneInfo("UTC"),
        moment=MOMENT + timedelta(days=1),
        build_embedder=HashingTestEmbedder,
    )
    second_day = connection.execute("SELECT COUNT(*) FROM title_only_notes WHERE noted_at >= '2026-12-11'").fetchone()[
        0
    ]
    first_day_ids_noted_again = connection.execute(
        f"SELECT COUNT(*) FROM title_only_notes WHERE noted_at >= '2026-12-11' AND paper_id IN ({','.join('?' * len(noted))})",  # noqa: S608
        tuple(noted),
    ).fetchone()[0]
    assert first_day_ids_noted_again == 0  # a note is written once; it would move to the second day otherwise
    assert second_day <= 5 * len(topics)
    connection.close()
