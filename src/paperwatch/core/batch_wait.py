"""The signal that a job's model call waits for a hosted model's batch interface.

Raised by roles/base.py after the request was recorded (paperwatch.storage.batch_requests); the worker parks the job
(jobs.status = 'waiting_for_batch') and runs it again once every request has a result. It derives from BaseException,
like WorkerStopRequested, so generic `except Exception` and `except PaperwatchError` handlers between the role call
and the worker never mistake waiting for a failure.
"""

from __future__ import annotations

from collections.abc import Iterable

from paperwatch.core.plurals import count_noun


class JobWaitsForBatch(BaseException):
    def __init__(self, request_ids: Iterable[str], role_name: str) -> None:
        self.request_ids = tuple(request_ids)
        self.role_name = role_name
        super().__init__(f"role '{role_name}' waits for {count_noun(len(self.request_ids), 'batch request')}")

    @classmethod
    def combining(cls, waits: Iterable[JobWaitsForBatch]) -> JobWaitsForBatch:
        """One signal for several calls of one job that all wait (e.g. every section of a reading)."""
        wait_list = list(waits)
        return cls(
            (request_id for wait in wait_list for request_id in wait.request_ids),
            ", ".join(dict.fromkeys(wait.role_name for wait in wait_list)),
        )
