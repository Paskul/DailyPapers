"""GET /api/v1/quality (docs/DASHBOARD_API.md): ranking benchmark runs over time, and per topic the labels and the
ranker's fusion weights. A table this database does not have yields an empty part, not an error."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from paperwatch.core.topic_records import TopicStatus
from paperwatch.interfaces.dashboard.api_values import ApiRequest, encode_cursor, page_of, require_table_cursor
from paperwatch.storage.dashboard_quality_queries import (
    existing_table_names,
    load_evaluation_run_page,
    load_evaluation_scores,
)
from paperwatch.storage.dashboard_topic_queries import TopicFunnel, count_topic_funnels
from paperwatch.storage.ranking_store import load_fusion_fits
from paperwatch.storage.topic_store import load_topics

QUALITY_TABLES = ("ranking_evaluation_runs", "ranking_evaluation_scores", "topic_fusion_fits", "paper_feedback")
LABEL_SOURCES = ("graded_corpus", "held_out_seeds", "assessor_ratings", "operator_grades")


def build_quality(request: ApiRequest) -> dict[str, Any]:
    connection = request.connection
    tables = existing_table_names(connection, QUALITY_TABLES)
    limit = request.page_size()
    runs: list[dict[str, Any]] = []
    next_cursor = None
    if {"ranking_evaluation_runs", "ranking_evaluation_scores"} <= tables:
        cursor = require_table_cursor(request.cursor(), str, str)
        rows, has_more = page_of(
            load_evaluation_run_page(
                connection,
                label_source=request.choice("label_source", LABEL_SOURCES),
                before_run_at=cursor[0] if cursor else None,
                before_run_id=cursor[1] if cursor else None,
                limit=limit,
            ),
            limit,
        )
        scores_by_run: dict[str, list[dict[str, Any]]] = {}
        for score in load_evaluation_scores(connection, (run.run_id for run in rows)):
            scores_by_run.setdefault(score.run_id, []).append(
                {"configuration": score.configuration_name, "metric": score.metric_name, "value": score.metric_value}
            )
        runs = [{**asdict(run), "scores": scores_by_run.get(run.run_id, [])} for run in rows]
        next_cursor = encode_cursor([rows[-1].run_at, rows[-1].run_id]) if has_more else None
    topics = load_topics(connection, (TopicStatus.ACTIVE, TopicStatus.PAUSED))
    fits = (
        {fit.topic_id: fit for fit in load_fusion_fits(connection, tuple(topic.topic_id for topic in topics))}
        if "topic_fusion_fits" in tables
        else {}
    )
    funnels = count_topic_funnels(connection) if "paper_feedback" in tables else {}
    return {
        "runs": runs,
        "next_cursor": next_cursor,
        "limit": limit,
        "topics": [
            {
                "topic_id": topic.topic_id,
                "topic_key": topic.topic_key,
                "labels": {
                    "relevant": funnels.get(topic.topic_id, TopicFunnel()).relevant_verdicts,
                    "not_relevant": funnels.get(topic.topic_id, TopicFunnel()).not_relevant_verdicts,
                    "seed": funnels.get(topic.topic_id, TopicFunnel()).seed_verdicts,
                },
                "fusion_fit": asdict(fits[topic.topic_id]) if topic.topic_id in fits else None,
            }
            for topic in topics
        ],
    }
