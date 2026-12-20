"""What a backend with a provider batch interface offers the batch route (`batch = true` on a hosted model).

The role layer asks the backend for the exact body of a request (`batch_request_body`), records it, and later turns a
stored result back into the StructuredResponse a direct call would have returned (`response_from_batch_result`).
The worker's batch steps submit, poll, fetch results and list the provider's batches through the same backend.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

from paperwatch.models.types import StructuredRequest, StructuredResponse

# Every batch request is billed at half the standard price, for all of its usage.
BATCH_PRICE_FACTOR = 0.5
# The provider's limits for one batch; a submission stays well inside them.
MAXIMUM_REQUESTS_PER_BATCH = 100_000
MAXIMUM_BATCH_BYTES = 256 * 1_000_000
BATCH_BYTES_SAFETY_MARGIN = 0.8  # of MAXIMUM_BATCH_BYTES, for the JSON around each request body

BATCH_PROCESSING_ENDED = "ended"


@dataclass(frozen=True)
class ProviderBatch:
    provider_batch_id: str
    processing_status: str  # "in_progress", "canceling" or "ended"
    created_at: datetime
    expires_at: datetime
    request_total: int


@dataclass(frozen=True)
class ProviderBatchResult:
    request_id: str  # the custom_id the request was submitted with
    status: str  # "succeeded", "errored", "canceled" or "expired"
    result_json: str | None  # the answered message, for a succeeded request; untrusted model output
    error_message: str | None
    cost_usd: float | None  # at the batch price; errored, canceled and expired requests are not billed


@runtime_checkable
class BatchCapableBackend(Protocol):
    def batch_request_body(self, request: StructuredRequest) -> dict[str, Any]:
        """The parameters the direct call would send, minus what the batch interface does not accept."""

    def response_from_batch_result(self, result_json: str) -> StructuredResponse:
        """A stored succeeded result as the response a direct call would have returned, priced at the batch price."""

    def submit_batch(self, requests: Sequence[tuple[str, dict[str, Any]]]) -> ProviderBatch:
        """Create one batch of (request id, request body) pairs."""

    def retrieve_batch(self, provider_batch_id: str) -> ProviderBatch: ...

    def fetch_batch_results(self, provider_batch_id: str) -> Iterator[ProviderBatchResult]:
        """The results of an ended batch, in any order."""

    def list_batches_created_since(self, moment: datetime) -> list[ProviderBatch]:
        """The provider's batches created at or after `moment`, to reconcile submissions a crash left unconfirmed."""


def batch_interface_of(backend: object) -> BatchCapableBackend | None:
    return backend if isinstance(backend, BatchCapableBackend) else None
