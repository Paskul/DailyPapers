"""What the ranker reads besides the stored text signals, and what it writes when it ranks a pool (tables
`candidate_topic_scores`, `topic_fusion_fits`; read-only on `paper_discoveries`, `paper_citation_counts`,
`paper_promotions`, `reviews`, `review_topic_assessments`, `paper_editions`).

The ranking itself is `paperwatch.pipeline.screening.candidate_ranking`. Every query returns rows in a fixed order, so
the same database always gives the same ranking.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass

from paperwatch.storage.reading_queue import PREFERRED_EDITION_ORDER_SQL
from paperwatch.storage.screening_scores import CandidateEditionRecord

SQLITE_PARAMETERS_PER_QUERY = 500


@dataclass(frozen=True)
class RankedPairUpdate:
    """The pool-dependent values written for one (candidate, topic) pair when promotion ranks the pool."""

    paper_id: str
    lexical_relevance: float | None
    discovery_evidence: float | None
    citation_prior: float | None
    fused_score: float | None
    fusion: str


@dataclass(frozen=True)
class StoredFusionFit:
    """One topic's latest learned-fusion fit (`topic_fusion_fits`)."""

    topic_id: str
    labels_sha256: str
    decision: str
    decision_reason: str
    weights: dict[str, float]
    relevant_labels: int
    not_relevant_labels: int
    weak_negatives: int
    learned_quality: float | None
    default_quality: float | None
    fitted_at: str


@dataclass(frozen=True)
class StoredPairExplanation:
    """Everything stored about one (paper, topic) score, for `paperwatch explain`."""

    topic_id: str
    topic_key: str
    topic_status: str
    unnormalized_score: float
    signal_values: dict[str, float | None]
    fused_score: float | None
    fusion: str | None
    ranked_at: str | None
    scored_at: str
    closest_seed_ids: tuple[str, ...]
    matched_phrases: tuple[str, ...]
    title_only: bool
    # Candidates without an abstract in the topic's last ranked pool: whether a title-only paper was compared with
    # them alone depends on this count (paperwatch.pipeline.screening.signal_normalization).
    title_only_candidates_in_pool: int = 0


@dataclass(frozen=True)
class StoredPromotionExplanation:
    paper_id: str
    promotion_reason: str
    topic_key: str | None
    best_topic_key: str | None
    screening_score: float | None
    unnormalized_score: float | None
    normalization_pool_size: int | None
    priority_class: int
    promoted_at: str
    fusion: str | None
    explanation: dict[str, object]


def _chunks(values: Iterable[str]) -> Iterable[list[str]]:
    ordered = sorted(set(values))
    for start in range(0, len(ordered), SQLITE_PARAMETERS_PER_QUERY):
        yield ordered[start : start + SQLITE_PARAMETERS_PER_QUERY]


def load_discovery_sightings(
    connection: sqlite3.Connection, paper_ids: Iterable[str]
) -> dict[str, list[tuple[str, int | None]]]:
    """{paper id: [(route, reported rank or None), ...]} ordered by route, for the given papers."""
    sightings: dict[str, list[tuple[str, int | None]]] = {}
    for chunk in _chunks(paper_ids):
        placeholders = ", ".join("?" * len(chunk))
        for row in connection.execute(
            f"""SELECT paper_id, route, reported_rank FROM paper_discoveries WHERE paper_id IN ({placeholders})
                ORDER BY paper_id, route""",  # noqa: S608  # only ? placeholders are interpolated
            chunk,
        ):
            sightings.setdefault(row["paper_id"], []).append((row["route"], row["reported_rank"]))
    return sightings


def load_highest_citation_counts(connection: sqlite3.Connection, paper_ids: Iterable[str]) -> dict[str, int]:
    """{paper id: the largest citation count any provider reported} for the given papers that have one."""
    counts: dict[str, int] = {}
    for chunk in _chunks(paper_ids):
        placeholders = ", ".join("?" * len(chunk))
        for row in connection.execute(
            f"""SELECT paper_id, MAX(citation_count) AS citation_count FROM paper_citation_counts
                WHERE paper_id IN ({placeholders}) GROUP BY paper_id""",  # noqa: S608  # only ? placeholders are interpolated
            chunk,
        ):
            counts[row["paper_id"]] = int(row["citation_count"])
    return counts


def load_preferred_editions(connection: sqlite3.Connection, paper_ids: Iterable[str]) -> list[CandidateEditionRecord]:
    """The given papers with the edition a reading would use, in paper id order (missing papers are left out)."""
    records: list[CandidateEditionRecord] = []
    for chunk in _chunks(paper_ids):
        placeholders = ", ".join("?" * len(chunk))
        records.extend(
            CandidateEditionRecord(
                paper_id=row["paper_id"],
                first_published_date=row["first_published_date"],
                edition_id=row["edition_id"],
                title=row["title"],
                abstract=row["abstract"],
            )
            for row in connection.execute(
                f"""WITH preferred_editions AS (
                        SELECT edition_id, paper_id, title, abstract,
                               ROW_NUMBER() OVER (PARTITION BY paper_id ORDER BY {PREFERRED_EDITION_ORDER_SQL})
                                   AS preference_rank
                        FROM paper_editions WHERE paper_id IN ({placeholders}))
                    SELECT paper.paper_id, paper.first_published_date, edition.edition_id, edition.title,
                           edition.abstract
                    FROM papers AS paper
                    JOIN preferred_editions AS edition
                         ON edition.paper_id = paper.paper_id AND edition.preference_rank = 1
                    ORDER BY paper.paper_id""",  # noqa: S608  # only ? placeholders and a module constant are interpolated
                chunk,
            )
        )
    return sorted(records, key=lambda record: record.paper_id)


def load_promoted_unread_paper_ids(connection: sqlite3.Connection) -> list[str]:
    """Papers chosen for a reading (by any route) that have no review yet, in paper id order."""
    return [
        row["paper_id"]
        for row in connection.execute(
            """SELECT paper_id FROM paper_promotions
               WHERE paper_id NOT IN (SELECT paper_id FROM reviews) ORDER BY paper_id"""
        )
    ]


def load_latest_assessment_scores(
    connection: sqlite3.Connection, topic_id: str, topic_relevance_sha256: str
) -> dict[str, int]:
    """{paper id: topic score 0-100} of the newest assessment of the paper's newest assessed reading, for this topic
    and only for its current definition (an assessment of an earlier definition does not label the current one)."""
    scores: dict[str, int] = {}
    for row in connection.execute(
        """SELECT review.paper_id, assessment.topic_score FROM review_topic_assessments AS assessment
           JOIN reviews AS review ON review.review_id = assessment.review_id
           WHERE assessment.topic_id = ? AND assessment.topic_relevance_sha256 = ?
           ORDER BY review.paper_id, assessment.assessed_at DESC, review.completed_at DESC, review.review_id DESC""",
        (topic_id, topic_relevance_sha256),
    ):
        scores.setdefault(row["paper_id"], int(row["topic_score"]))
    return scores


def clear_and_store_pool_ranking(
    connection: sqlite3.Connection, topic_id: str, updates: list[RankedPairUpdate], ranked_at: str
) -> None:
    """Write one topic's ranking of its pool: the pool-dependent signals and the fused score of every pool pair, and
    no fused score for the topic's other unpromoted candidates (they were not ranked this time). Scores of promoted
    or read papers keep what they were promoted with. Call inside a write transaction."""
    connection.execute(
        """UPDATE candidate_topic_scores SET fused_score = NULL, fusion = NULL, ranked_at = NULL
           WHERE topic_id = ? AND fused_score IS NOT NULL
             AND paper_id NOT IN (SELECT paper_id FROM paper_promotions)
             AND paper_id NOT IN (SELECT paper_id FROM jobs WHERE paper_id IS NOT NULL)""",
        (topic_id,),
    )
    connection.executemany(
        """UPDATE candidate_topic_scores SET lexical_relevance = ?, discovery_evidence = ?, citation_prior = ?,
               fused_score = ?, fusion = ?, ranked_at = ?
           WHERE paper_id = ? AND topic_id = ?""",
        [
            (
                update.lexical_relevance,
                update.discovery_evidence,
                update.citation_prior,
                update.fused_score,
                update.fusion,
                ranked_at,
                update.paper_id,
                topic_id,
            )
            for update in updates
        ],
    )


def load_fusion_fit(connection: sqlite3.Connection, topic_id: str) -> StoredFusionFit | None:
    row = connection.execute("SELECT * FROM topic_fusion_fits WHERE topic_id = ?", (topic_id,)).fetchone()
    return None if row is None else _fusion_fit_from_row(row)


def load_fusion_fits(connection: sqlite3.Connection, topic_ids: tuple[str, ...]) -> list[StoredFusionFit]:
    """The stored fits of the given topics, in the given order (topics without a fit are left out)."""
    fits = [load_fusion_fit(connection, topic_id) for topic_id in topic_ids]
    return [fit for fit in fits if fit is not None]


def _fusion_fit_from_row(row: sqlite3.Row) -> StoredFusionFit:
    return StoredFusionFit(
        topic_id=row["topic_id"],
        labels_sha256=row["labels_sha256"],
        decision=row["decision"],
        decision_reason=row["decision_reason"],
        weights={str(name): float(weight) for name, weight in json.loads(row["weights_json"]).items()},
        relevant_labels=row["relevant_labels"],
        not_relevant_labels=row["not_relevant_labels"],
        weak_negatives=row["weak_negatives"],
        learned_quality=row["learned_quality"],
        default_quality=row["default_quality"],
        fitted_at=row["fitted_at"],
    )


def store_fusion_fit(connection: sqlite3.Connection, fit: StoredFusionFit) -> None:
    """Replace the topic's fit. Call inside a write transaction."""
    connection.execute(
        """INSERT OR REPLACE INTO topic_fusion_fits (topic_id, labels_sha256, decision, decision_reason, weights_json,
               relevant_labels, not_relevant_labels, weak_negatives, learned_quality, default_quality, fitted_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            fit.topic_id,
            fit.labels_sha256,
            fit.decision,
            fit.decision_reason,
            json.dumps(fit.weights, sort_keys=True),
            fit.relevant_labels,
            fit.not_relevant_labels,
            fit.weak_negatives,
            fit.learned_quality,
            fit.default_quality,
            fit.fitted_at,
        ),
    )


SIGNAL_COLUMNS = (
    "question_similarity",
    "seed_similarity",
    "phrase_match_fraction",
    "lexical_relevance",
    "feedback_similarity",
    "discovery_evidence",
    "citation_prior",
)


def load_pair_explanations(connection: sqlite3.Connection, paper_id: str) -> list[StoredPairExplanation]:
    """Every stored (paper, topic) score of the paper, by topic key."""
    return [
        StoredPairExplanation(
            topic_id=row["topic_id"],
            topic_key=row["topic_key"],
            topic_status=row["status"],
            unnormalized_score=row["unnormalized_score"],
            signal_values={column: row[column] for column in SIGNAL_COLUMNS},
            fused_score=row["fused_score"],
            fusion=row["fusion"],
            ranked_at=row["ranked_at"],
            scored_at=row["scored_at"],
            closest_seed_ids=tuple(json.loads(row["closest_seed_ids_json"])),
            matched_phrases=tuple(json.loads(row["matched_phrases_json"])),
            title_only=bool(row["title_only"]),
            title_only_candidates_in_pool=int(row["title_only_candidates_in_pool"]),
        )
        for row in connection.execute(
            """SELECT score.*, topic.topic_key, topic.status,
                      (SELECT COUNT(*) FROM candidate_topic_scores AS other
                       WHERE other.topic_id = score.topic_id AND other.title_only = 1
                         AND other.fused_score IS NOT NULL
                         AND other.paper_id NOT IN (SELECT paper_id FROM paper_promotions))
                          AS title_only_candidates_in_pool
               FROM candidate_topic_scores AS score
               JOIN topics AS topic ON topic.topic_id = score.topic_id
               WHERE score.paper_id = ? ORDER BY topic.topic_key, score.topic_id""",
            (paper_id,),
        )
    ]


def load_promotion_explanation(connection: sqlite3.Connection, paper_id: str) -> StoredPromotionExplanation | None:
    row = connection.execute(
        """SELECT promotion.*, selecting.topic_key AS selecting_topic_key, best.topic_key AS best_topic_key
           FROM paper_promotions AS promotion
           LEFT JOIN topics AS selecting ON selecting.topic_id = promotion.topic_id
           LEFT JOIN topics AS best ON best.topic_id = promotion.best_topic_id
           WHERE promotion.paper_id = ?""",
        (paper_id,),
    ).fetchone()
    if row is None:
        return None
    return StoredPromotionExplanation(
        paper_id=row["paper_id"],
        promotion_reason=row["promotion_reason"],
        topic_key=row["selecting_topic_key"],
        best_topic_key=row["best_topic_key"],
        screening_score=row["screening_score"],
        unnormalized_score=row["unnormalized_score"],
        normalization_pool_size=row["normalization_pool_size"],
        priority_class=row["priority_class"],
        promoted_at=row["promoted_at"],
        fusion=row["fusion"],
        explanation=json.loads(row["explanation_json"] or "{}"),
    )
