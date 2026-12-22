"""Candidate retention: delete old candidates that never mattered, so a catalog that admits everything stays bounded.

A candidate is deleted when
  * it was first discovered more than `retention_days` ago,
  * it is not protected (`protected_candidate_condition`: never promoted, read, queued, reported, chosen as a
    reference, fetched, suggested from, given a verdict, part of a seed library, a topic's example paper, or found by
    the historical search of an active or paused topic, which is finite and is not repeated), and
  * it has a stored screening score for an active or paused topic, and every such score lies below the promotion
    range of its topic (`below_promotion_range_condition`).
A paper found again later is simply a new candidate. Deletion runs in batches, each in its own short transaction.

Every column of the schema that refers to `papers` or `paper_editions` is named in exactly one of the reference
lists below, and a test fails when a new one is not:
  * protecting references (`PROTECTING_PAPER_REFERENCES`, `PROTECTING_EDITION_REFERENCES`): a row there keeps the
    paper for good. A protecting table's edition column always names an edition of the paper in its own paper
    column, so the paper column alone decides.
  * references deleted with the paper (`DELETED_PAPER_REFERENCES`, `DELETED_EDITION_REFERENCES`): scores, abstract
    triage ratings and short-list entries, outgoing citation edges and the record that its reference list is
    stored, its place among a topic's core-reference parents, discoveries, aliases, editions, withdrawal notices,
    citation counts, possible matches, and the paper's own promotion exclusion. Each is derived from the
    paper and is made again if the paper is found again. Cached embeddings of the paper's texts go too.
  * references cleared (`CLEARED_PAPER_REFERENCES`): a row that belongs to a kept paper and merely points at the
    deleted one keeps its row with the pointer set to NULL (a citation edge becomes unresolved again, as before the
    cited work was catalogued; a confirmed bibliography identifier becomes unconfirmed; another paper's promotion
    exclusion loses the paper it may be a copy of until the next promotion lists it afresh).

The bound that holds: past `retention_days`, a candidate stays only if it is protected, if no active or paused topic
has scored it yet (screening scores every candidate for every active topic on each run with a working embedder), or
if an active or paused topic scored it at or above that topic's lowest screening promotion (any score, while the
topic has promoted nothing). An archived topic's scores never keep a candidate, so replacing a topic any number of
times leaves only what the live topics justify. A paused topic keeps protecting its backlog, but it scores and
promotes nothing while paused, so what it protects cannot grow.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta

from paperwatch.core.clock import format_utc_timestamp
from paperwatch.core.discovery_routes import HISTORICAL_SEARCH_ROUTE_PREFIX, SEED_DISCOVERY_ROUTE_PREFIXES
from paperwatch.core.plurals import count_noun
from paperwatch.core.text_normalization import build_screening_document_text
from paperwatch.storage.database import write_transaction
from paperwatch.storage.embedding_cache import hash_model_input_text

RETENTION_BATCH_SIZE = 500
MAXIMUM_DELETIONS_PER_RUN = 50_000  # bounds one collect run's time; the rest goes on the next run
DELETABLE_PAPER_STATUSES = ("waiting_input", "screened_out")
# The promotions that set a topic's floor. "new_release" is left out on purpose: that route is open only to papers
# published in the last days, and retention only ever considers candidates found long ago, which can no longer be
# promoted that way; counting it would only lower the floor to the depth the new-release share reaches.
SCREENING_PROMOTION_REASONS = ("topic_share", "spare_slot", "near_cutoff")


# Columns referring to `papers` or `paper_editions`, by what retention does with their rows (see the module docstring).
PROTECTING_PAPER_REFERENCES: tuple[tuple[str, str], ...] = (
    ("paper_promotions", "paper_id"),
    ("title_only_notes", "paper_id"),
    ("reviews", "paper_id"),
    ("review_stage_results", "paper_id"),
    ("jobs", "paper_id"),
    ("report_items", "paper_id"),
    ("reference_selections", "cited_paper_id"),
    ("reference_selections", "parent_paper_id"),
    ("reference_selection_runs", "parent_paper_id"),
    ("reference_fetches", "citing_paper_id"),
    ("bibliography_identifiers", "citing_paper_id"),
    ("edition_source_texts", "paper_id"),
    ("paper_feedback", "paper_id"),
    ("paper_seed_memberships", "paper_id"),
    ("seed_items", "paper_id"),
    ("topic_queries", "suggested_from_paper_id"),
)
PROTECTING_EDITION_REFERENCES: tuple[tuple[str, str], ...] = (
    ("reviews", "edition_id"),
    ("edition_source_texts", "edition_id"),
)
CLEARED_PAPER_REFERENCES: tuple[tuple[str, str], ...] = (
    ("citation_edges", "cited_paper_id"),
    ("bibliography_identifiers", "confirmed_paper_id"),
    ("paper_promotion_exclusions", "related_paper_id"),
)
DELETED_EDITION_REFERENCES: tuple[tuple[str, str], ...] = (("candidate_topic_scores", "edition_id"),)
# In deletion order: `paper_editions` last, because the edition references above point into it.
DELETED_PAPER_REFERENCES: tuple[tuple[str, str], ...] = (
    ("candidate_topic_scores", "paper_id"),
    ("citation_edges", "citing_paper_id"),
    ("paper_possible_matches", "first_paper_id"),
    ("paper_possible_matches", "second_paper_id"),
    ("paper_promotion_exclusions", "paper_id"),
    ("paper_withdrawals", "paper_id"),
    ("paper_citation_counts", "paper_id"),
    ("paper_discoveries", "paper_id"),
    ("paper_aliases", "paper_id"),
    ("abstract_triage_ratings", "paper_id"),
    ("abstract_triage_shortlist", "paper_id"),
    ("reference_list_fetches", "paper_id"),
    ("core_reference_parents", "paper_id"),
    ("paper_editions", "paper_id"),
)


def protected_candidate_condition() -> str:
    """SQL condition over the row alias `paper` that is true when the paper must never be deleted by retention.

    This is the one place that defines what protects a candidate: anything the user or the pipeline acted on (a paper
    the user gave any verdict on in `paper_feedback`, for any topic or for all, is kept for good: the verdict trains the
    ranker), every seed and example paper, the finds of a live topic's historical search (its budget counts them, so
    it would not fetch them again), and every paper a row of `PROTECTING_PAPER_REFERENCES` points to."""
    seed_route_patterns = " OR ".join(f"discovery.route LIKE '{prefix}%'" for prefix in SEED_DISCOVERY_ROUTE_PREFIXES)
    deletable_statuses = ", ".join(f"'{status}'" for status in DELETABLE_PAPER_STATUSES)
    referenced = "".join(
        f"\n        OR EXISTS (SELECT 1 FROM {table_name} WHERE {table_name}.{column_name} = paper.paper_id)"  # noqa: S608
        for table_name, column_name in PROTECTING_PAPER_REFERENCES
    )
    return f"""(
        paper.status NOT IN ({deletable_statuses}){referenced}
        OR EXISTS (SELECT 1 FROM paper_discoveries AS discovery
                   WHERE discovery.paper_id = paper.paper_id AND ({seed_route_patterns}))
        OR EXISTS (SELECT 1 FROM topic_seed_papers JOIN paper_aliases AS alias
                       ON topic_seed_papers.identifier = alias.provider || ':' || alias.provider_paper_id
                   WHERE alias.paper_id = paper.paper_id)
        OR EXISTS (SELECT 1 FROM paper_discoveries AS discovery
                   JOIN topics AS search_topic ON search_topic.status != 'archived'
                       AND instr(discovery.route, '{HISTORICAL_SEARCH_ROUTE_PREFIX}' || search_topic.topic_id || ':') = 1
                   WHERE discovery.paper_id = paper.paper_id)
    )"""  # noqa: S608  # built from module constants only; no value is interpolated


def below_promotion_range_condition() -> str:
    """SQL condition over the row alias `paper`: it has a stored score for an active or paused topic, and each such
    score is below the lowest raw score with which screening promoted a paper for that topic (the table
    `promotion_floors`, see `PROMOTION_FLOORS_CTE`). A live topic that never promoted anything has no range yet, so
    its scores protect. Scores of archived topics are ignored: they neither protect a candidate nor count as its
    screening.

    This reads only what screening stores today (candidate_topic_scores.unnormalized_score and the raw score kept
    with each promotion); when screening fuses its signals differently, this is the one place to change."""
    return """(
        EXISTS (
            SELECT 1 FROM candidate_topic_scores AS score
            JOIN topics AS score_topic ON score_topic.topic_id = score.topic_id AND score_topic.status != 'archived'
            WHERE score.paper_id = paper.paper_id
        )
        AND NOT EXISTS (
            SELECT 1 FROM candidate_topic_scores AS score
            JOIN topics AS score_topic ON score_topic.topic_id = score.topic_id AND score_topic.status != 'archived'
            LEFT JOIN promotion_floors ON promotion_floors.topic_id = score.topic_id
            WHERE score.paper_id = paper.paper_id
              AND (promotion_floors.floor_score IS NULL OR score.unnormalized_score >= promotion_floors.floor_score)
        )
    )"""


PROMOTION_FLOORS_CTE = f"""promotion_floors AS (
    SELECT topic_id, MIN(unnormalized_score) AS floor_score FROM paper_promotions
    WHERE topic_id IS NOT NULL AND unnormalized_score IS NOT NULL
      AND promotion_reason IN ({", ".join(f"'{reason}'" for reason in SCREENING_PROMOTION_REASONS)})
    GROUP BY topic_id
)"""  # noqa: S608  # built from module constants only


@dataclass(frozen=True)
class RetentionOutcome:
    papers_deleted: int = 0
    scores_deleted: int = 0
    embeddings_deleted: int = 0
    rows_deleted: int = 0  # every row removed, papers and scores included
    stopped_at_run_maximum: bool = False

    def describe(self, retention_days: int) -> str:
        if retention_days == 0:
            return "Retention: off (collection.candidate_retention_days = 0); no candidate is deleted"
        line = (
            f"Retention: {count_noun(self.papers_deleted, 'candidate')} older than {count_noun(retention_days, 'day')} deleted "
            f"({count_noun(self.scores_deleted, 'score')}, {count_noun(self.embeddings_deleted, 'cached embedding')}, {count_noun(self.rows_deleted, 'row')} "
            "in all)"
        )
        if self.stopped_at_run_maximum:
            line += f"; stopped at {MAXIMUM_DELETIONS_PER_RUN} for this run, the rest follows on the next run"
        return line


def find_expired_candidate_ids(
    connection: sqlite3.Connection, *, discovered_before: str, limit: int = RETENTION_BATCH_SIZE
) -> list[str]:
    """Candidates retention may delete now, oldest first (read-only)."""
    return [
        row["paper_id"]
        for row in connection.execute(
            f"""WITH {PROMOTION_FLOORS_CTE}
                SELECT paper.paper_id FROM papers AS paper
                WHERE paper.discovered_at < ?
                  AND NOT {protected_candidate_condition()}
                  AND {below_promotion_range_condition()}
                ORDER BY paper.discovered_at, paper.paper_id LIMIT ?""",  # noqa: S608  # fixed SQL; values are bound
            (discovered_before, limit),
        )
    ]


def delete_expired_candidates(
    connection: sqlite3.Connection, *, retention_days: int, moment: datetime
) -> RetentionOutcome:
    """Delete, in batches, every candidate discovered more than `retention_days` before `moment` that retention may
    delete. `retention_days = 0` keeps everything. Each batch is re-checked inside its own write transaction."""
    if retention_days == 0:
        return RetentionOutcome()
    discovered_before = format_utc_timestamp(moment - timedelta(days=retention_days))
    papers = scores = embeddings = rows = 0
    while papers < MAXIMUM_DELETIONS_PER_RUN:
        with write_transaction(connection):
            batch = find_expired_candidate_ids(
                connection,
                discovered_before=discovered_before,
                limit=min(RETENTION_BATCH_SIZE, MAXIMUM_DELETIONS_PER_RUN - papers),
            )
            if not batch:
                break
            batch_scores, batch_embeddings, batch_rows = _delete_papers_in_transaction(connection, batch)
        papers += len(batch)
        scores += batch_scores
        embeddings += batch_embeddings
        rows += batch_rows
    return RetentionOutcome(
        papers, scores, embeddings, rows, stopped_at_run_maximum=papers >= MAXIMUM_DELETIONS_PER_RUN
    )


def _delete_papers_in_transaction(connection: sqlite3.Connection, paper_ids: list[str]) -> tuple[int, int, int]:
    """(scores deleted, embeddings deleted, rows deleted in all). The ids were checked in the same transaction.

    Clears the `CLEARED_PAPER_REFERENCES`, then deletes the rows of `DELETED_EDITION_REFERENCES` and
    `DELETED_PAPER_REFERENCES` in order, then the papers, so no row is left pointing at a deleted paper or edition."""
    placeholders = ", ".join("?" * len(paper_ids))
    editions_of_papers = f"SELECT edition_id FROM paper_editions WHERE paper_id IN ({placeholders})"  # noqa: S608
    embedding_hashes = _embedding_hashes_of_papers(connection, paper_ids, placeholders)
    rows_deleted = scores_deleted = 0
    # Table and column names come from the module's constant lists only; every value is bound.
    for table_name, column_name in CLEARED_PAPER_REFERENCES:
        connection.execute(
            f"UPDATE {table_name} SET {column_name} = NULL WHERE {column_name} IN ({placeholders})",  # noqa: S608
            paper_ids,
        )
    deletions = [(table, column, editions_of_papers) for table, column in DELETED_EDITION_REFERENCES]
    deletions += [(table, column, placeholders) for table, column in DELETED_PAPER_REFERENCES]
    deletions.append(("papers", "paper_id", placeholders))
    for table_name, column_name, selection in deletions:
        changed = connection.execute(
            f"DELETE FROM {table_name} WHERE {column_name} IN ({selection})",  # noqa: S608
            paper_ids,
        ).rowcount
        rows_deleted += changed
        scores_deleted += changed if table_name == "candidate_topic_scores" else 0
    embeddings_deleted = 0
    if embedding_hashes:
        hash_placeholders = ", ".join("?" * len(embedding_hashes))
        embeddings_deleted = connection.execute(
            f"DELETE FROM text_embeddings WHERE text_sha256 IN ({hash_placeholders})",  # noqa: S608
            tuple(sorted(embedding_hashes)),
        ).rowcount
        rows_deleted += embeddings_deleted
    return scores_deleted, embeddings_deleted, rows_deleted


def _embedding_hashes_of_papers(connection: sqlite3.Connection, paper_ids: list[str], placeholders: str) -> set[str]:
    """The cache keys of the screening texts of these papers (the paper's text and each edition's). A vector shared
    with a kept paper of the same text is recomputed when that paper is screened again: it is only a cache."""
    texts = connection.execute(
        f"""SELECT title, abstract FROM papers WHERE paper_id IN ({placeholders})
            UNION SELECT title, abstract FROM paper_editions WHERE paper_id IN ({placeholders})""",  # noqa: S608
        tuple(paper_ids) * 2,
    ).fetchall()
    return {hash_model_input_text(build_screening_document_text(row["title"], row["abstract"])) for row in texts}
