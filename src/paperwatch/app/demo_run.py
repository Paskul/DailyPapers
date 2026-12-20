"""The pipeline of `paperwatch demo`, run in one process on a demo home (paperwatch.app.demo_home).

    load      the bundled graded corpus goes into the database (paperwatch.app.corpus_loading), its few full texts
              into the local sources folder
    collect   `run_collection` without searches: it screens and ranks the loaded papers and queues the best readings
              (with abstract triage on: it marks each topic's short list and queues the triage jobs; the stand-in
              model rates the abstracts, and a second collect promotes the papers rated well)
    work      `run_single_work_cycle` until no job is due: the fake model reads every queued paper
    report    `publish_daily_report`, early, for today

Each stage is the function the matching command calls, so the demo shows the real pipeline and no stage knows it is
being demonstrated. Nothing here opens a network connection or needs a model server, a container or a download.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from paperwatch.app.collect_run import run_collection
from paperwatch.app.context import AppContext
from paperwatch.app.corpus_loading import LoadedCorpus, load_corpus_into_database, write_local_source_files
from paperwatch.app.ranking_evaluation import CORPUS_RELEVANCE_THRESHOLD
from paperwatch.app.report_run import publish_daily_report
from paperwatch.app.worker.work_cycle import WorkCycleOutcome, run_single_work_cycle
from paperwatch.config import AppConfig
from paperwatch.core.clock import utc_now
from paperwatch.core.errors import UnexpectedWorkerError
from paperwatch.core.graded_corpus import GradedCorpus, load_graded_corpus
from paperwatch.pipeline.evaluation.ranking_metrics import precision_at_k
from paperwatch.pipeline.reporting.report_schedule import ReportTiming, resolve_report_timing
from paperwatch.storage.evaluation_queries import load_topic_paper_ids_by_raw_score
from paperwatch.storage.schedule_history import count_jobs_due_at

SUMMARY_CUTOFF = 10  # "in the ranker's top ten"
MAXIMUM_WAITS_FOR_THE_NEXT_DAY = 30
SECONDS_BETWEEN_WAITS_FOR_THE_NEXT_DAY = 5.0
CONSECUTIVE_WORK_FAILURE_LIMIT = 3  # the demo's own papers never fail; this only stops a broken installation early


@dataclass(frozen=True)
class TopicRankingSummary:
    """How many of a topic's highly relevant papers (grade 3 or 4 of the corpus) the ranker put in its top ten."""

    topic_key: str
    relevant_paper_count: int
    found_in_top_ten_count: int


@dataclass(frozen=True)
class DemoOutcome:
    report_path: Path
    published_paper_count: int
    paper_note_count: int
    ranking_summaries: tuple[TopicRankingSummary, ...]


def run_demo_pipeline(
    app_config: AppConfig, say: Callable[[str], None], sleep: Callable[[float], None] = time.sleep
) -> DemoOutcome:
    """Load the corpus into the demo home, then collect, work and report. `say` receives one line of progress at a
    time; `sleep` is what waits out the last minute of the day (tests pass a stand-in). Raises the first PaperwatchError
    that a stage reports (nothing in a healthy installation does)."""
    corpus = load_graded_corpus()
    app = AppContext.load(app_config.home_dir)
    try:
        say(f"[1/4] Loading {len(corpus.papers)} example papers and {len(corpus.topics)} topics ...")
        loaded_corpus = load_corpus_into_database(app.connection, corpus)
        full_text_count = write_local_source_files(corpus, app.config.local_sources_dir)
        say(f"      {loaded_corpus.citation_edge_count} citations between them.")
        say(
            f"      {full_text_count} of them come with full text as a local file; reading a full text needs the "
            "PDF/XML extractor container, which the demo does not use, so every paper is read from its abstract."
        )

        say("[2/4] Collecting: screening every paper against each topic and queueing the best for reading ...")
        screening_failure = run_collection(
            app,
            fixture_paths=[],
            run_live_searches=False,  # the papers are already in the catalog; no provider is asked for more
            run_mode="skip_searches",
            report_line=lambda line: _say_collect_line(line, say),
        )
        if screening_failure is not None:
            raise screening_failure
        if app.config.triage.enabled:
            say("      Rating: the stand-in model rates each short-listed abstract against its topic ...")
            _work_until_no_job_is_due(app, say)
            screening_failure = run_collection(
                app,
                fixture_paths=[],
                run_live_searches=False,
                run_mode="skip_searches",
                report_line=lambda line: _say_collect_line(line, say),
            )
            if screening_failure is not None:
                raise screening_failure

        queued_reading_count = count_jobs_due_at(app.connection, utc_now())
        say(f"[3/4] Reading: the stand-in model works through {queued_reading_count} queued reading jobs ...")
        _work_until_no_job_is_due(app, say)

        say("[4/4] Reporting: writing today's report ...")
        timing = _timing_of_a_report_with_todays_reviews(app.config, say, sleep)
        report_result = publish_daily_report(app, timing)
        ranking_summaries = summarize_ranking(app, corpus, loaded_corpus)
        note_count = len(list(app.config.paper_notes_dir.glob("*/*.md")))
        return DemoOutcome(
            report_path=report_result.report_output_path,
            published_paper_count=report_result.published_paper_count,
            paper_note_count=note_count,
            ranking_summaries=ranking_summaries,
        )
    finally:
        app.close()


COLLECT_LINE_PREFIXES_SHOWN = (
    "Screening:",
    "Promotion:",
    "Abstract triage:",
)  # the rest of a collect report is about live providers


def _say_collect_line(line: str, say: Callable[[str], None]) -> None:
    if line.startswith(COLLECT_LINE_PREFIXES_SHOWN):
        say(f"      {line}")


def _timing_of_a_report_with_todays_reviews(
    app_config: AppConfig, say: Callable[[str], None], sleep: Callable[[float], None]
) -> ReportTiming:
    """Today's report, published early so that its cutoff is now and holds the reviews just written. A demo home's
    report is due at the last minute of the day; a run that reaches the report inside that minute waits for the next
    day instead of publishing a report that leaves every new review for tomorrow."""
    for _ in range(MAXIMUM_WAITS_FOR_THE_NEXT_DAY):
        timing = resolve_report_timing(app_config.report, utc_now(), None, publish_early=True)
        if timing.published_early:
            return timing
        say("      the day ends in a few seconds; waiting for the next one ...")
        sleep(SECONDS_BETWEEN_WAITS_FOR_THE_NEXT_DAY)
    return timing


def _work_until_no_job_is_due(app: AppContext, say: Callable[[str], None]) -> None:
    finished_job_count = 0
    consecutive_failure_count = 0
    while True:
        cycle_report = run_single_work_cycle(app, probe_paused_model_now=True)
        if cycle_report.outcome is WorkCycleOutcome.NO_JOB_DUE:
            return
        if cycle_report.failure is not None or cycle_report.outcome is not WorkCycleOutcome.JOB_COMPLETED:
            consecutive_failure_count += 1
            if consecutive_failure_count >= CONSECUTIVE_WORK_FAILURE_LIMIT:
                raise cycle_report.failure or UnexpectedWorkerError(
                    f"the worker stopped making progress: {cycle_report.message}"
                )
            continue
        consecutive_failure_count = 0
        finished_job_count += 1
        if finished_job_count % 10 == 0:
            say(f"      {finished_job_count} jobs done ...")


def summarize_ranking(
    app: AppContext, corpus: GradedCorpus, loaded_corpus: LoadedCorpus
) -> tuple[TopicRankingSummary, ...]:
    """Per topic: the ranker's own order (the raw screening scores `collect` stored) against the corpus's intended
    grades, counted with the same metric functions as `paperwatch evaluate ranking`. Seed papers are not candidates and
    do not count."""
    corpus_id_by_paper_id = loaded_corpus.corpus_id_by_paper_id()
    summaries = []
    for corpus_topic in corpus.topics:
        ranked_paper_ids = load_topic_paper_ids_by_raw_score(
            app.connection, loaded_corpus.topic_id_by_key[corpus_topic.topic_key]
        )
        grades = {
            paper_id: float(corpus.paper(corpus_id_by_paper_id[paper_id]).grade_for(corpus_topic.topic_key))
            for paper_id in ranked_paper_ids
        }
        relevant_paper_count = sum(1 for grade in grades.values() if grade >= CORPUS_RELEVANCE_THRESHOLD)
        found_share = (
            precision_at_k(ranked_paper_ids, grades, SUMMARY_CUTOFF, CORPUS_RELEVANCE_THRESHOLD)
            if relevant_paper_count
            else 0.0
        )
        summaries.append(
            TopicRankingSummary(
                topic_key=corpus_topic.topic_key,
                relevant_paper_count=relevant_paper_count,
                found_in_top_ten_count=round(found_share * SUMMARY_CUTOFF),
            )
        )
    return tuple(summaries)
