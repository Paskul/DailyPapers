"""[worker]: retries and leases of the job worker."""

from __future__ import annotations

from dataclasses import dataclass

from paperwatch.config.problems import NOT_NEGATIVE, POSITIVE, reject_out_of_range_settings
from paperwatch.core.errors import ConfigurationError


@dataclass(frozen=True)
class WorkerSettings:
    max_attempts_per_job: int = 3  # for paper-specific transient errors; outages never consume attempts
    retry_delay_seconds: int = 600  # multiplied by the attempt number
    idle_poll_seconds: int = 60  # upper bound on sleep when no job is due (zero inference calls while idle)
    lease_seconds: int = 300  # a claimed job is reclaimable this long after its worker stops renewing
    lease_renewal_interval_seconds: int = 60  # a live worker renews its lease this often during long calls
    # Jobs one worker runs at the same time, each in its own thread. A job still waits for a free inference slot of
    # its models, so a local model runs one request at a time whatever this says.
    concurrency: int = 1


MAXIMUM_WORKER_CONCURRENCY = 32  # each running job holds a thread and a database connection


WORKER_RANGES = {
    "idle_poll_seconds": POSITIVE,  # zero would make an idle worker poll in a tight loop
    "retry_delay_seconds": NOT_NEGATIVE,
}


def validate_worker_settings(worker_settings: WorkerSettings) -> None:
    reject_out_of_range_settings("worker", worker_settings, WORKER_RANGES)
    if worker_settings.max_attempts_per_job <= 0:
        raise ConfigurationError("worker.max_attempts_per_job must be positive")
    if not 1 <= worker_settings.concurrency <= MAXIMUM_WORKER_CONCURRENCY:
        raise ConfigurationError(f"worker.concurrency must be between 1 and {MAXIMUM_WORKER_CONCURRENCY}")
    if (
        worker_settings.lease_renewal_interval_seconds <= 0
        or worker_settings.lease_seconds < 2 * worker_settings.lease_renewal_interval_seconds
    ):
        raise ConfigurationError(
            "worker.lease_seconds must be at least twice worker.lease_renewal_interval_seconds (and both positive), "
            "so one missed renewal does not let another worker reclaim a live job"
        )
