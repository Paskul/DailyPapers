"""[comparisons]: comparisons of two completed reviews that address the same question."""

from __future__ import annotations

from dataclasses import dataclass

from paperwatch.config.loading import reject_negative_integers
from paperwatch.core.errors import ConfigurationError


@dataclass(frozen=True)
class ComparisonSettings:
    """Comparisons of two completed reviews that address the same question."""

    daily_comparison_jobs: int = 5  # new comparison jobs per UTC day
    minimum_shared_evidence_dimensions: int = 1  # of assumptions / guarantees / evaluation setting
    sweep_reviews_completed_within_days: int = 14  # `collect` retries queueing for recent reviews the cap held back


def validate_comparison_settings(comparison_settings: ComparisonSettings) -> None:
    reject_negative_integers("comparisons", comparison_settings)
    if comparison_settings.minimum_shared_evidence_dimensions > 3:
        raise ConfigurationError(
            "comparisons.minimum_shared_evidence_dimensions counts assumptions, guarantees and "
            "evaluation setting, so it cannot exceed 3"
        )
