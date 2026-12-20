"""[batch]: the batch route of hosted models (`batch = true` in [model] or [models.<name>]).

A role call that can wait is recorded and sent with others as one batch at half the price; the job is parked until
the result arrives. Most batches end within an hour, all within 24 hours.
"""

from __future__ import annotations

from dataclasses import dataclass

from paperwatch.core.errors import ConfigurationError

MAXIMUM_TYPICAL_BATCH_MINUTES = 24 * 60  # the provider ends every batch within 24 hours
MINIMUM_POLL_INTERVAL_SECONDS = 10


@dataclass(frozen=True)
class BatchSettings:
    # How long a batch usually takes. A call waits for a batch only if this much time is left before the next report
    # cut-off; later calls are sent directly, so their papers make the report.
    typical_duration_minutes: int = 60
    poll_interval_seconds: int = 300  # how often the worker asks the provider about an unfinished batch
    # Pending requests are gathered this long (or until no job is due) before they are submitted as one batch.
    gather_seconds: int = 120


def validate_batch_settings(batch_settings: BatchSettings) -> None:
    if not 1 <= batch_settings.typical_duration_minutes <= MAXIMUM_TYPICAL_BATCH_MINUTES:
        raise ConfigurationError(
            f"batch.typical_duration_minutes must be between 1 and {MAXIMUM_TYPICAL_BATCH_MINUTES}"
        )
    if batch_settings.poll_interval_seconds < MINIMUM_POLL_INTERVAL_SECONDS:
        raise ConfigurationError(f"batch.poll_interval_seconds must be at least {MINIMUM_POLL_INTERVAL_SECONDS}")
    if batch_settings.gather_seconds < 0:
        raise ConfigurationError("batch.gather_seconds must not be negative")
