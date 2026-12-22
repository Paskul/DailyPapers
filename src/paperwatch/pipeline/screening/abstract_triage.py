"""Abstract triage: the model rates each topic's short list from the abstracts before anything is read in full.

The flow of a candidate (settings: `[screening.triage]`, paperwatch.config.sections.triage):
  1. `collect` ranks every topic's pool (candidate_ranking.py) and promotes from the ratings that exist
     (review_promotion.py, rated_promotion_selection.py). Then it marks each topic's SHORT LIST among the papers that
     could still be promoted (triage_shortlist.py): the best `shortlist_multiple` x the topic's daily slots by fused
     score, the new releases within `new_release_window` short lists of the top, and a small exploration sample
     from just below the list. A paper rated below `minimum_rating` has no place on it, so the list moves down the
     pool, by a bounded number of papers a day. When the list holds a paper without a current rating, `collect` queues
     one `abstract_triage` job for the topic (`queue_abstract_triage_jobs`; never a second one while one is open).
  2. The worker runs the job (`run_abstract_triage`): it reads the topic's short-listed papers that still wait,
     plans the model calls (`plan_triage_calls`: as many abstracts per call as fit the model's context window and
     the role's output limit, at most `maximum_batch_size`; a paper an earlier call left unrated goes into ever
     smaller calls), and runs the role (roles/abstract_triage.py) once per call. Each call's ratings are committed
     at once, so a failure after some calls keeps them, and a second run rates only what is still unrated.
     A paper is not charged for another paper's failure. A call of several papers whose answer is rejected even
     after its repair, refused, or too long for the context is split in two halves, each sent again in the same
     job, until the paper that breaks the answer is offered alone; papers a usable answer of several left out are
     offered again together. Only a paper whose call held it alone counts an unanswered offer; after
     MAXIMUM_UNANSWERED_OFFERS it is no longer offered (paperwatch.core.abstract_triage). The extra calls are
     bounded per job (split_call_allowance: enough to isolate one failing paper in every planned call, about
     2 x log2(call size) each); when they run out, the papers of the remaining failed calls count an unanswered
     offer as before, so a model that fails on everything still empties the list. A model outage ends the job
     without using an attempt (the worker's rule); it is retried later.
  3. The next `collect` (at once under `paperwatch run`: the scheduler's follow-up rule) promotes from the ratings.

The model sees the topic's key, its private question and a few example paper titles, and per candidate a call-local
id, the title and the abstract cut to `abstract_characters`, in an order shuffled per call. Nothing else: not the
fused score, the rank, or the route.
"""

from __future__ import annotations

import hashlib
import math
import sqlite3
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from paperwatch.config import TriageSettings
from paperwatch.core.abstract_triage import ABSTRACT_TRIAGE_JOB_KIND, ABSTRACT_TRIAGE_ROLE_NAME
from paperwatch.core.clock import utc_now_timestamp
from paperwatch.core.errors import (
    ModelOutputRejectedAfterRepair,
    ModelPromptExceedsContextBudget,
    ModelRefusedRequest,
)
from paperwatch.core.plurals import count_noun
from paperwatch.core.topic_records import ActiveTopic
from paperwatch.pipeline.model_work_context import ModelWorkContext
from paperwatch.roles.abstract_triage import (
    ABSTRACT_TRIAGE_ROLE,
    KNOWN_FROM_TITLE_AND_ABSTRACT,
    KNOWN_FROM_TITLE_ONLY,
    candidate_id_for_position,
)
from paperwatch.roles.base import estimate_prompt_tokens, run_role_with_one_repair
from paperwatch.storage.abstract_triage_store import (
    TriageRatingRecord,
    WaitingTriageCandidate,
    load_waiting_shortlist,
    record_triage_answers,
    topic_has_open_triage_job,
)
from paperwatch.storage.database import write_transaction
from paperwatch.storage.dispatch_order import JobDispatchOrder, JobPriorityClass
from paperwatch.storage.jobs import enqueue_job_if_absent
from paperwatch.storage.ranking_store import load_preferred_editions
from paperwatch.storage.seed_store import StoredSeed
from paperwatch.topics.research_profile import build_research_profiles

# Claimed before every reading of a new release (their order value is a fused score, at most 1): one short call
# per batch decides which papers are read at all. Operator rereads (class 0) still go first.
TRIAGE_DISPATCH_ORDER = JobDispatchOrder(JobPriorityClass.NEW_RELEASE, within_class_order_primary=2.0)
EXAMPLE_TITLES_PER_TOPIC = 5
MAXIMUM_EXAMPLE_TITLE_CHARACTERS = 300
MAXIMUM_TITLE_CHARACTERS = 500
OUTPUT_TOKENS_PER_RATING = 100  # an id, a rating and one sentence of about 200 characters, with the JSON around them
REASONING_TOKEN_ALLOWANCE = 1024  # of the role's max_output_tokens, kept for reasoning before the answer


@dataclass(frozen=True)
class AbstractTriageJobInput:
    topic_id: str

    def to_payload(self) -> dict[str, Any]:
        return {"topic_id": self.topic_id}

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> AbstractTriageJobInput:
        return cls(topic_id=str(payload["topic_id"]))


def queue_abstract_triage_jobs(
    connection: sqlite3.Connection,
    topics_with_waiting_papers: Sequence[tuple[str, str]],
    *,
    max_attempts_per_job: int,
    moment: datetime,
) -> int:
    """Queue one triage job per given (topic id, relevance hash) that has none open. Inside a write transaction."""
    queued = 0
    for topic_id, relevance_sha256 in topics_with_waiting_papers:
        if topic_has_open_triage_job(connection, topic_id):
            continue
        queued += enqueue_job_if_absent(
            connection,
            # microseconds: two runs in one second (`run --once` collects twice) each get their job
            job_key=f"{ABSTRACT_TRIAGE_JOB_KIND}:{topic_id}:{moment.strftime('%Y-%m-%dT%H:%M:%S.%fZ')}",
            kind=ABSTRACT_TRIAGE_JOB_KIND,
            paper_id=None,
            input_version=relevance_sha256,
            input_payload=AbstractTriageJobInput(topic_id).to_payload(),
            dispatch_order=TRIAGE_DISPATCH_ORDER,
            max_attempts=max_attempts_per_job,
        )
    return queued


@dataclass(frozen=True)
class TriageCall:
    """One model call exactly as the job sends it: the role input, and which paper each call-local id stands for
    (the model never sees a paper id)."""

    role_input: dict[str, Any]
    paper_id_by_candidate_id: dict[str, str]

    @property
    def offered_paper_ids(self) -> tuple[str, ...]:
        return tuple(self.paper_id_by_candidate_id.values())


@dataclass(frozen=True)
class TriageCallLimits:
    """What bounds one call: the model's context window, the role's output limit, and the batch-size setting."""

    context_window_tokens: int
    max_output_tokens: int
    maximum_batch_size: int

    @property
    def most_ratings_in_the_output(self) -> int:
        return max(1, (self.max_output_tokens - REASONING_TOKEN_ALLOWANCE) // OUTPUT_TOKENS_PER_RATING)


def build_topic_block(topic: ActiveTopic, active_seeds: Sequence[StoredSeed]) -> dict[str, Any]:
    """What the model is told about the topic: its key, its question and a few example paper titles (the user's
    own example papers first)."""
    ordered_seeds = sorted(active_seeds, key=lambda seed: (not seed.seed_id.startswith("example:"), seed.seed_id))
    return {
        "topic_key": topic.topic_key,
        "question": topic.question_for_models,
        "example_paper_titles": [
            " ".join(seed.title.split())[:MAXIMUM_EXAMPLE_TITLE_CHARACTERS]
            for seed in ordered_seeds[:EXAMPLE_TITLES_PER_TOPIC]
        ],
    }


def shuffled_for_call(topic_id: str, paper_ids: Sequence[str]) -> list[str]:
    """A fixed order for one call that neither the ranker's order nor the paper ids' order decides."""
    call_key = topic_id + "|" + ",".join(sorted(paper_ids))
    return sorted(paper_ids, key=lambda paper_id: hashlib.sha256(f"{call_key}|{paper_id}".encode()).hexdigest())


def _candidate_block(title: str, abstract: str | None, abstract_characters: int) -> dict[str, Any]:
    """A candidate as the role sees it. A paper without an abstract says so in plain words (`known_from`), so the
    model rates it from its title knowing that nothing else exists, not as an abstract that failed to load."""
    abstract_text = (abstract or "").strip()
    return {
        "title": " ".join(title.split())[:MAXIMUM_TITLE_CHARACTERS],
        "known_from": KNOWN_FROM_TITLE_AND_ABSTRACT if abstract_text else KNOWN_FROM_TITLE_ONLY,
        "abstract": abstract_text[:abstract_characters] if abstract_text else None,
    }


def _build_call(topic_id: str, topic_block: dict[str, Any], blocks: dict[str, dict[str, Any]]) -> TriageCall:
    paper_id_by_candidate_id: dict[str, str] = {}
    candidates = []
    for position, paper_id in enumerate(shuffled_for_call(topic_id, list(blocks))):
        candidate_id = candidate_id_for_position(position)
        paper_id_by_candidate_id[candidate_id] = paper_id
        candidates.append({"candidate_id": candidate_id, **blocks[paper_id]})
    return TriageCall({"topic": topic_block, "candidates": candidates}, paper_id_by_candidate_id)


def _fits(call: TriageCall, limits: TriageCallLimits) -> bool:
    prompt_tokens = estimate_prompt_tokens(
        ABSTRACT_TRIAGE_ROLE.system_prompt, ABSTRACT_TRIAGE_ROLE.render_user_message(call.role_input)
    )
    return prompt_tokens + limits.max_output_tokens <= limits.context_window_tokens


def plan_triage_calls(
    connection: sqlite3.Connection,
    topic: ActiveTopic,
    topic_block: dict[str, Any],
    waiting: Sequence[WaitingTriageCandidate],
    triage_settings: TriageSettings,
    limits: TriageCallLimits,
) -> list[TriageCall]:
    """The calls that rate `waiting`, in the order the job sends them: papers never left unrated first, best fused
    rank first, as many per call as fit; a paper left unrated k times goes into calls of at most 1/2^k the size."""
    editions = {
        record.paper_id: record
        for record in load_preferred_editions(connection, [candidate.paper_id for candidate in waiting])
    }
    batch_size = max(1, min(triage_settings.maximum_batch_size, limits.most_ratings_in_the_output))
    calls: list[TriageCall] = []
    for offers in sorted({candidate.unanswered_offers for candidate in waiting}):
        size_for_this_level = max(1, batch_size >> offers)
        pending: dict[str, dict[str, Any]] = {}
        for candidate in waiting:
            edition = editions.get(candidate.paper_id)
            if candidate.unanswered_offers != offers or edition is None:
                continue
            block = _candidate_block(edition.title, edition.abstract, triage_settings.abstract_characters)
            if pending and (
                len(pending) >= size_for_this_level
                or not _fits(_build_call(topic.topic_id, topic_block, pending | {candidate.paper_id: block}), limits)
            ):
                calls.append(_build_call(topic.topic_id, topic_block, pending))
                pending = {}
            pending[candidate.paper_id] = block
        if pending:
            calls.append(_build_call(topic.topic_id, topic_block, pending))
    return calls


def plan_topic_triage(
    connection: sqlite3.Connection, topic: ActiveTopic, triage_settings: TriageSettings, limits: TriageCallLimits
) -> list[TriageCall]:
    """Every call the topic's triage job would send now (also what the evaluation export writes)."""
    waiting = load_waiting_shortlist(connection, topic.topic_id, topic.relevance_sha256)
    if not waiting:
        return []
    profile = build_research_profiles(connection, (topic,))[0]
    return plan_triage_calls(
        connection, topic, build_topic_block(topic, profile.active_seeds), waiting, triage_settings, limits
    )


def split_call(topic_id: str, call: TriageCall, paper_ids: Sequence[str] | None = None) -> list[TriageCall]:
    """The papers of `call` as two calls of halves (one call for a single paper), or, with `paper_ids`, those of
    its papers as one call. The topic block and every candidate block stay as they were; ids and order are drawn
    again per call."""
    block_by_paper_id = {
        call.paper_id_by_candidate_id[candidate["candidate_id"]]: {
            key: value for key, value in candidate.items() if key != "candidate_id"
        }
        for candidate in call.role_input["candidates"]
    }
    kept_paper_ids = [paper_id for paper_id in block_by_paper_id if paper_ids is None or paper_id in paper_ids]
    if paper_ids is not None or len(kept_paper_ids) <= 1:
        groups = [kept_paper_ids]
    else:
        middle = len(kept_paper_ids) // 2
        groups = [kept_paper_ids[:middle], kept_paper_ids[middle:]]
    return [
        _build_call(topic_id, call.role_input["topic"], {paper_id: block_by_paper_id[paper_id] for paper_id in group})
        for group in groups
        if group
    ]


def split_call_allowance(calls: Sequence[TriageCall]) -> int:
    """The extra calls one job may make to find the papers that break answers: per planned call of n papers,
    2 x ceil(log2 n) (enough to isolate one failing paper by halving) plus one to offer again what an answer left
    out. A job of P planned calls of n papers makes at most P x (2 + 2 x ceil(log2 n)) calls."""
    return sum(
        2 * math.ceil(math.log2(len(call.offered_paper_ids))) + 1 for call in calls if len(call.offered_paper_ids) > 1
    )


def triage_call_limits(context: ModelWorkContext, triage_settings: TriageSettings) -> TriageCallLimits:
    model = context.model_registry.model_for_role(ABSTRACT_TRIAGE_ROLE_NAME)
    return TriageCallLimits(
        context_window_tokens=model.backend.capabilities().context_window_tokens,
        max_output_tokens=context.model_call_settings.limits_for_role(ABSTRACT_TRIAGE_ROLE_NAME).max_output_tokens,
        maximum_batch_size=triage_settings.maximum_batch_size,
    )


@dataclass(frozen=True)
class CallAnswer:
    """What a checked answer of one call says, ready to store: the ratings, and the offered papers left unrated."""

    ratings: tuple[TriageRatingRecord, ...]
    unanswered_paper_ids: tuple[str, ...]


def answer_of_call(call: TriageCall, validated_output: dict[str, Any]) -> CallAnswer:
    """Map a CHECKED answer (every id offered, none twice) back to papers. Ids the answer left out are unanswered."""
    ratings = tuple(
        TriageRatingRecord(call.paper_id_by_candidate_id[item["candidate_id"]], item["rating"], item["reason"])
        for item in validated_output["ratings"]
        if item["candidate_id"] in call.paper_id_by_candidate_id
    )
    rated = {record.paper_id for record in ratings}
    return CallAnswer(ratings, tuple(paper_id for paper_id in call.offered_paper_ids if paper_id not in rated))


def store_call_answer(
    connection: sqlite3.Connection,
    topic: ActiveTopic,
    answer: CallAnswer,
    *,
    model_name: str | None,
    model_identity: str | None,
    job_id: str | None,
) -> None:
    with write_transaction(connection):
        record_triage_answers(
            connection,
            topic_id=topic.topic_id,
            relevance_sha256=topic.relevance_sha256,
            ratings=answer.ratings,
            unanswered_paper_ids=answer.unanswered_paper_ids,
            model_name=model_name,
            model_identity=model_identity,
            job_id=job_id,
            moment=utc_now_timestamp(),
        )


@dataclass
class TriageJobOutcome:
    topic_key: str
    calls: int = 0
    rated: int = 0
    left_unrated: int = 0
    rejected_calls: list[str] = field(default_factory=list)

    def describe(self) -> str:
        if self.calls == 0:
            return f"abstract triage of topic {self.topic_key}: nothing waits for a rating; no model call made"
        line = (
            f"abstract triage of topic {self.topic_key}: {count_noun(self.rated, 'abstract')} rated in {count_noun(self.calls, 'call')}, "
            f"{self.left_unrated} left unrated (offered again later)"
        )
        if self.rejected_calls:
            line += f"; {count_noun(len(self.rejected_calls), 'call')} without a usable answer ({self.rejected_calls[0][:200]})"
        return line


def run_abstract_triage(
    context: ModelWorkContext,
    topic: ActiveTopic,
    triage_settings: TriageSettings,
    *,
    job_id: str | None,
) -> TriageJobOutcome:
    """Rate the topic's waiting short-listed papers, committing each call's ratings at once. Model outages and
    timeouts propagate (the worker retries the job; the ratings of finished calls stay)."""
    outcome = TriageJobOutcome(topic.topic_key)
    planned_calls = plan_topic_triage(
        context.connection, topic, triage_settings, triage_call_limits(context, triage_settings)
    )
    calls = deque(planned_calls)
    extra_calls_left = split_call_allowance(planned_calls)
    model_name = context.model_registry.model_for_role(ABSTRACT_TRIAGE_ROLE_NAME).name
    while calls:
        call = calls.popleft()
        outcome.calls += 1
        is_shared = len(call.offered_paper_ids) > 1
        try:
            role_result = run_role_with_one_repair(
                role_definition=ABSTRACT_TRIAGE_ROLE,
                role_input=call.role_input,
                model_call_settings=context.model_call_settings,
                model_registry=context.model_registry,
                connection=context.connection,
                job_id=job_id,
            )
        except (ModelOutputRejectedAfterRepair, ModelRefusedRequest, ModelPromptExceedsContextBudget) as no_answer:
            outcome.rejected_calls.append(str(no_answer))
            if is_shared and extra_calls_left >= 2:
                # Nothing of this answer can be trusted, and any one paper may have broken it: ask again in halves.
                extra_calls_left -= 2
                calls.extendleft(reversed(split_call(topic.topic_id, call)))
                continue
            answer = CallAnswer((), call.offered_paper_ids)  # alone, or no extra call left: charged as before
            identity = None
        else:
            answer = answer_of_call(call, role_result.validated_output)
            identity = role_result.model_response.model_identity
            if is_shared and answer.unanswered_paper_ids and extra_calls_left >= 1:
                extra_calls_left -= 1
                calls.extendleft(split_call(topic.topic_id, call, answer.unanswered_paper_ids))
                answer = CallAnswer(answer.ratings, ())
        if answer.ratings or answer.unanswered_paper_ids:
            store_call_answer(
                context.connection, topic, answer, model_name=model_name, model_identity=identity, job_id=job_id
            )
        outcome.rated += len(answer.ratings)
        outcome.left_unrated += len(answer.unanswered_paper_ids)
    return outcome
