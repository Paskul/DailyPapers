"""The vocabulary of topics shared by every layer: statuses, phrase states, and the record a stage receives.

A topic is stored in the database (paperwatch.storage.topic_store) and changed only through paperwatch.topics. Every
other package receives `ActiveTopic` records from `paperwatch.topics.active_topics.load_active_topics`.

Two names exist for a topic:
    topic_id    internal ('tpc_' + random hex), never reused, stored in every table that names a topic, safe in paths
    topic_key   the short name the user chose, for people: CLI arguments, reports, notes, the dashboard. It is
                untrusted text in Markdown and in the web page, and is never used as a path.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

TOPIC_ID_PREFIX = "tpc"
TOPIC_QUERY_ID_PREFIX = "tqp"


class TopicStatus(StrEnum):
    ACTIVE = "active"  # searched, screened, read, and reported
    PAUSED = "paused"  # keeps its data; skipped by discovery, screening, and reports
    ARCHIVED = "archived"  # history only; its key may be reused by a new topic


class PhraseOrigin(StrEnum):
    OPERATOR = "operator"  # typed by the user: approved at once
    SUGGESTED = "suggested"  # proposed by the program: waits for a decision


class PhraseStatus(StrEnum):
    PROPOSED = "proposed"
    APPROVED = "approved"  # the only state in which a phrase may be sent to a provider
    REJECTED = "rejected"
    RETIRED = "retired"  # was approved; its search has stopped


@dataclass(frozen=True)
class ApprovedPhrase:
    """One approved public search phrase of a topic (a `topic_queries` row)."""

    phrase_id: str
    phrase: str


@dataclass(frozen=True)
class ActiveTopic:
    """One active topic at its current revision, as every stage reads it.

    question             PRIVATE sentence the models read; never sent to a paper provider, and to a hosted model only if a
                         role is routed to one. Empty for a seeds-only topic.
    approved_phrases     the phrases the collector MAY send to providers; only approved ones are ever loaded here
    arxiv_categories     public subject categories the collector may watch
    zotero_collections   Zotero collection keys whose items are seed papers
    csl_json_files       CSL JSON exports whose items are seed papers
    example_paper_identifiers  PRIVATE: papers the user names as examples of this topic ('arxiv:...', 'doi:...'); each
                         is a seed of the topic once the catalog holds its text (topics.example_papers)
    priority             relative share of reading slots and search budget (> 0)
    relevance_sha256     changes exactly when what defines relevance for the model changes: the question (or, for a
                         topic without one, its approved phrases), its seed sources, and its example papers
    """

    topic_id: str
    topic_key: str
    revision: int
    question: str = ""
    approved_phrases: tuple[ApprovedPhrase, ...] = ()
    arxiv_categories: tuple[str, ...] = ()
    zotero_collections: tuple[str, ...] = ()
    csl_json_files: tuple[str, ...] = ()
    example_paper_identifiers: tuple[str, ...] = ()
    priority: float = 1.0
    relevance_sha256: str = ""

    @property
    def public_queries(self) -> tuple[str, ...]:
        """The approved phrases as text, in the order they were approved."""
        return tuple(approved_phrase.phrase for approved_phrase in self.approved_phrases)

    @property
    def has_written_question(self) -> bool:
        return bool(self.question.strip())

    @property
    def has_keyword_input(self) -> bool:
        """Keyword mode: the topic has a private question or approved public phrases to judge relevance against."""
        return self.has_written_question or bool(self.approved_phrases)

    @property
    def has_configured_seed_sources(self) -> bool:
        return bool(self.zotero_collections or self.csl_json_files or self.example_paper_identifiers)

    @property
    def question_for_models(self) -> str:
        """The question as given to a model (local or hosted). A seeds-only topic has none, so describe what defines it."""
        if self.has_written_question:
            return self.question
        if self.approved_phrases:
            return f"(no written question; the topic is defined by these terms: {'; '.join(self.public_queries)})"
        return "(no written question; the topic is defined by the seed papers in the user's library)"
