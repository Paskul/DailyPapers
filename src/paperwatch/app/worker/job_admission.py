"""Which jobs a concurrent worker may claim: no more running jobs on a model than the model has inference slots.

`[worker] concurrency` (or `work --concurrency N`) lets one worker run several jobs at once, one per thread. The
inference slots of a model (models/inference_gate.py) already bound how many requests run on it; claiming a job
that could only wait for a slot would hold it away from another worker and from the dispatch order. So before each
claim, a job thread asks the JobAdmission which job kinds still have a free slot on every model their roles use,
and claims the next due job among those, in the usual dispatch order. A local model has one slot: with every
worker role on local models the worker runs one job at a time whatever the setting says.

The bookkeeping is per process and kept under one lock together with the claim, so two job threads never both
take the last slot. Other processes are bounded by the slot files themselves.
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Callable, Mapping

from paperwatch.core.abstract_triage import ABSTRACT_TRIAGE_JOB_KIND, ABSTRACT_TRIAGE_ROLE_NAME
from paperwatch.models.registry import ModelRegistry
from paperwatch.pipeline.discovery.phrase_suggestions import SUGGEST_PHRASES_JOB_KIND
from paperwatch.pipeline.discovery.reference_selection import SELECT_REFERENCES_JOB_KIND
from paperwatch.roles.comparison import COMPARISON_ROLE
from paperwatch.roles.phrase_suggester import PHRASE_SUGGESTER_ROLE
from paperwatch.roles.research import RESEARCH_ROLE
from paperwatch.roles.reviewer import REVIEWER_ROLE
from paperwatch.roles.section_reader import SECTION_READER_ROLE
from paperwatch.roles.topic_assessor import TOPIC_ASSESSOR_ROLE
from paperwatch.storage.jobs import COMPARE_REVIEWS_JOB_KIND, REVIEW_PAPER_JOB_KIND, ClaimedJob
from paperwatch.storage.topic_reassessments import REASSESS_TOPIC_JOB_KIND

# The roles each job kind may call. A new job kind adds one entry; a kind missing here is admitted without a limit
# of its own (its calls still wait for the model's slots).
ROLE_NAMES_BY_JOB_KIND: dict[str, tuple[str, ...]] = {
    REVIEW_PAPER_JOB_KIND: (SECTION_READER_ROLE.role_name, REVIEWER_ROLE.role_name, TOPIC_ASSESSOR_ROLE.role_name),
    SELECT_REFERENCES_JOB_KIND: (RESEARCH_ROLE.role_name,),
    COMPARE_REVIEWS_JOB_KIND: (COMPARISON_ROLE.role_name,),
    REASSESS_TOPIC_JOB_KIND: (TOPIC_ASSESSOR_ROLE.role_name,),
    SUGGEST_PHRASES_JOB_KIND: (PHRASE_SUGGESTER_ROLE.role_name,),
    ABSTRACT_TRIAGE_JOB_KIND: (ABSTRACT_TRIAGE_ROLE_NAME,),
}

ClaimAmong = Callable[[frozenset[str]], ClaimedJob | None]


def model_names_by_job_kind(
    model_registry: ModelRegistry, role_names_by_job_kind: Mapping[str, tuple[str, ...]] | None = None
) -> dict[str, frozenset[str]]:
    """The configured models each job kind may call, from the routing of its roles."""
    role_names_by_kind = ROLE_NAMES_BY_JOB_KIND if role_names_by_job_kind is None else role_names_by_job_kind
    return {
        kind: frozenset(model_registry.model_for_role(role_name).name for role_name in role_names)
        for kind, role_names in role_names_by_kind.items()
    }


class JobAdmission:
    """Counts the running jobs of this process per model and admits a claim only where every model of the job's
    kind has a free slot. Thread-safe."""

    def __init__(
        self, model_registry: ModelRegistry, role_names_by_job_kind: Mapping[str, tuple[str, ...]] | None = None
    ) -> None:
        self._model_names_by_kind = model_names_by_job_kind(model_registry, role_names_by_job_kind)
        self._slot_count_by_model = {
            model.name: model.backend.capabilities().max_concurrent_requests for model in model_registry.models
        }
        self._running_jobs_by_model: Counter[str] = Counter()
        self._running_jobs_by_id: dict[str, ClaimedJob] = {}
        self._lock = threading.Lock()

    @property
    def useful_job_thread_count(self) -> int:
        """How many jobs could run at once at most: the slots of every model a job kind uses, added up."""
        used_models = set().union(*self._model_names_by_kind.values()) if self._model_names_by_kind else set()
        return max(1, sum(self._slot_count_by_model[model_name] for model_name in used_models))

    def claim(self, claim_among: ClaimAmong) -> ClaimedJob | None:
        """Call `claim_among(excluded_kinds)` under the admission lock and count the claimed job as running. The
        caller must call `finish` with the job once it is no longer running."""
        with self._lock:
            excluded_kinds = frozenset(
                kind
                for kind, model_names in self._model_names_by_kind.items()
                if any(
                    self._running_jobs_by_model[model_name] >= self._slot_count_by_model[model_name]
                    for model_name in model_names
                )
            )
            claimed_job = claim_among(excluded_kinds)
            if claimed_job is not None:
                self._running_jobs_by_model.update(self._model_names_by_kind.get(claimed_job.kind, frozenset()))
                self._running_jobs_by_id[claimed_job.job_id] = claimed_job
            return claimed_job

    def finish(self, claimed_job: ClaimedJob) -> None:
        with self._lock:
            self._running_jobs_by_model.subtract(self._model_names_by_kind.get(claimed_job.kind, frozenset()))
            self._running_jobs_by_id.pop(claimed_job.job_id, None)

    def running_jobs(self) -> list[ClaimedJob]:
        """The jobs this process claimed and has not finished, with their lease tokens (a stop releases them)."""
        with self._lock:
            return list(self._running_jobs_by_id.values())

    def running_job_count_on(self, model_name: str) -> int:
        with self._lock:
            return self._running_jobs_by_model[model_name]
