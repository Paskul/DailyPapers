"""How many requests may run on a model at once, across every paperwatch process.

A local model serves one request at a time on one GPU: its calls share one cross-process lock, and they yield to the
report writer's reservation of the next slot when the writer runs on the same model (inference_reservation.py). A
hosted model allows `max_concurrent_requests` at once, one slot file per request, and never waits for a reservation:
the writer's reservation concerns the local GPU only.
"""

from __future__ import annotations

from pathlib import Path

from paperwatch.config import DEFAULT_MODEL_NAME
from paperwatch.models.registry import RegisteredModel


def inference_slot_paths(model: RegisteredModel, default_lock_path: Path) -> tuple[Path, ...]:
    """The slot files of `model`. The default local model keeps `default_lock_path` (state/inference.lock), so
    every process of every version agrees on it; others get files next to it named after the model."""
    capabilities = model.backend.capabilities()
    lock_directory = default_lock_path.parent
    if not capabilities.hosted:
        if model.name == DEFAULT_MODEL_NAME:
            return (default_lock_path,)
        return (lock_directory / f"inference-{model.name}.lock",)
    return tuple(
        lock_directory / f"inference-{model.name}-{slot_number}.lock"
        for slot_number in range(1, capabilities.max_concurrent_requests + 1)
    )


def waits_for_report_reservation(model: RegisteredModel, writer_model: RegisteredModel) -> bool:
    """True if a call on `model` must yield to the report writer's reservation: both run on the same local model."""
    return not model.backend.capabilities().hosted and model.name == writer_model.name
