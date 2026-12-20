"""What each topic is screened against, built from the research profile (paperwatch.topics.research_profile).

Per topic:
    question text   the private question; for a keyword topic without one, its approved phrases joined; a seeds-only
                    topic has none (the question signal is omitted). Stays on this machine.
    seeds           the topic's active seeds, embedded from title + abstract (title only for a title-only seed)
    phrases         the topic's approved public phrases, for the phrase and lexical signals
    feedback        the papers the user marked relevant or not relevant for the topic (or for every topic), with
                    their text, for the feedback similarity signal
    fingerprint     a hash of everything above plus the scoring settings and the embedder identity. It is stored
                    with each score; a different fingerprint makes the score stale, so unpromoted candidates are
                    rescored locally whenever the profile or the feedback changes (vectors come from the cache).
A topic with no relevance input at all (input mode "no input") is not screened and gets no review slots.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass

from paperwatch.config import ScreeningSettings
from paperwatch.core.text_normalization import build_screening_document_text, collapse_whitespace
from paperwatch.core.topic_records import ActiveTopic
from paperwatch.storage.paper_feedback import EffectiveFeedback, FeedbackVerdict, load_effective_feedback
from paperwatch.storage.seed_store import StoredSeed
from paperwatch.topics.research_profile import TopicInputMode, TopicResearchProfile, build_research_profiles

SCREENING_FORMULA_VERSION = "screening-v2"  # bump when the formula or text preparation changes


@dataclass(frozen=True)
class ScreeningSeed:
    seed_id: str
    document_text: str
    title_only: bool
    title: str = ""
    paper_id: str = ""  # the seed's catalog paper


@dataclass(frozen=True)
class FeedbackExample:
    """A paper the user judged for this topic, with the text it is embedded from (untrusted)."""

    paper_id: str
    document_text: str


@dataclass(frozen=True)
class TopicScreeningProfile:
    topic_id: str
    question_text: str | None
    seeds: tuple[ScreeningSeed, ...]
    approved_phrases: tuple[str, ...]
    screening_fingerprint: str
    relevance_sha256: str  # the topic's relevance hash, stored with each score
    relevant_feedback: tuple[FeedbackExample, ...] = ()
    not_relevant_feedback: tuple[FeedbackExample, ...] = ()
    approved_query_ids: tuple[str, ...] = ()  # catalog query ids of the approved phrases (discovery routes)

    @property
    def seed_ids(self) -> tuple[str, ...]:
        return tuple(seed.seed_id for seed in self.seeds)

    @property
    def seed_paper_ids(self) -> frozenset[str]:
        return frozenset(seed.paper_id for seed in self.seeds if seed.paper_id)

    @property
    def lexical_query_texts(self) -> tuple[str, ...]:
        """The topic's own words for the lexical signal: question text, approved phrases, seed titles."""
        return (self.question_text or "", *self.approved_phrases, *(seed.title for seed in self.seeds))


def build_topic_screening_profiles(
    connection: sqlite3.Connection,
    topics: tuple[ActiveTopic, ...],
    screening_settings: ScreeningSettings,
    embedder_identity: str,
) -> tuple[TopicScreeningProfile, ...]:
    """One profile per topic that has any relevance input, in topic order."""
    feedback_by_topic_id: dict[str, list[EffectiveFeedback]] = {}
    for feedback in load_effective_feedback(connection, tuple(topic.topic_id for topic in topics)):
        feedback_by_topic_id.setdefault(feedback.topic_id, []).append(feedback)
    return tuple(
        _build_one_profile(
            research_profile,
            screening_settings,
            embedder_identity,
            feedback_by_topic_id.get(research_profile.topic_id, []),
        )
        for research_profile in build_research_profiles(connection, topics)
        if research_profile.input_mode != TopicInputMode.EMPTY
    )


def _feedback_examples(feedback: list[EffectiveFeedback], verdict: FeedbackVerdict) -> tuple[FeedbackExample, ...]:
    return tuple(
        FeedbackExample(item.paper_id, build_screening_document_text(item.title, item.abstract))
        for item in feedback
        if item.verdict == verdict
    )


def _build_one_profile(
    research_profile: TopicResearchProfile,
    screening_settings: ScreeningSettings,
    embedder_identity: str,
    feedback: list[EffectiveFeedback],
) -> TopicScreeningProfile:
    topic = research_profile.topic
    if topic.has_written_question:
        question_text = collapse_whitespace(topic.question)
    elif topic.public_queries:
        question_text = "; ".join(topic.public_queries)
    else:
        question_text = None
    seeds = tuple(_screening_seed(stored_seed) for stored_seed in research_profile.active_seeds)
    relevant_feedback = _feedback_examples(feedback, FeedbackVerdict.RELEVANT)
    not_relevant_feedback = _feedback_examples(feedback, FeedbackVerdict.NOT_RELEVANT)
    fingerprint_fields = {
        "formula": SCREENING_FORMULA_VERSION,
        "embedder": embedder_identity,
        "topic_profile_sha256": research_profile.compute_profile_sha256(),
        "question_text": question_text,
        "seed_texts": sorted((seed.seed_id, seed.document_text) for seed in seeds),
        "phrases": list(topic.public_queries),
        "weights": [
            screening_settings.question_similarity_weight,
            screening_settings.seed_similarity_weight,
            screening_settings.phrase_match_weight,
        ],
        "closest_seed_count": screening_settings.closest_seed_count,
        "relevant_feedback": [(example.paper_id, example.document_text) for example in relevant_feedback],
        "not_relevant_feedback": [(example.paper_id, example.document_text) for example in not_relevant_feedback],
    }
    fingerprint = hashlib.sha256(
        json.dumps(fingerprint_fields, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return TopicScreeningProfile(
        topic_id=topic.topic_id,
        question_text=question_text,
        seeds=seeds,
        approved_phrases=topic.public_queries,
        screening_fingerprint=fingerprint,
        relevance_sha256=topic.relevance_sha256,
        relevant_feedback=relevant_feedback,
        not_relevant_feedback=not_relevant_feedback,
        approved_query_ids=research_profile.approved_public_query_ids,
    )


def _screening_seed(stored_seed: StoredSeed) -> ScreeningSeed:
    return ScreeningSeed(
        seed_id=stored_seed.seed_id,
        document_text=build_screening_document_text(stored_seed.title, stored_seed.abstract),
        title_only=not (stored_seed.abstract and stored_seed.abstract.strip()),
        title=stored_seed.title,
        paper_id=stored_seed.paper_id,
    )


def compute_screening_input_sha256(document_text: str, screening_fingerprint: str) -> str:
    """What one stored score depends on: the paper's screened text and the topic's screening fingerprint."""
    return hashlib.sha256(f"{screening_fingerprint}\n{document_text}".encode()).hexdigest()
