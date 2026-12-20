"""[extractor]: the sandboxed PDF/XML text extractor."""

from __future__ import annotations

import re
from dataclasses import dataclass

from paperwatch.config.problems import POSITIVE, reject_out_of_range_settings
from paperwatch.core.errors import ConfigurationError

# The extractor image must be pinned: "name@sha256:<64 hex>" or a full 64-hex image id (content-addressed, and stable
# across `podman save | podman load` into the collector account's storage).
PINNED_IMAGE_REFERENCE_PATTERN = re.compile(r"^([a-z0-9][a-z0-9._/:-]*@sha256:[0-9a-f]{64}|[0-9a-f]{64})$")


@dataclass(frozen=True)
class ExtractorSettings:
    """The PDF/XML text extractor runs in rootless Podman: no network, read-only root, one read-only input."""

    container_runtime: str = "podman"  # executable name or absolute path
    image: str = ""  # pinned image id printed by deploy/build_extractor_image.sh; empty = not set up yet
    timeout_seconds: float = 120.0
    max_input_megabytes: int = 60
    max_output_megabytes: int = 20
    memory_megabytes: int = 1024
    temporary_space_megabytes: int = 64
    cpu_limit: float = 1.0


EXTRACTOR_RANGES = {
    limit_name: POSITIVE
    for limit_name in (
        "timeout_seconds",
        "max_input_megabytes",
        "max_output_megabytes",
        "memory_megabytes",
        "temporary_space_megabytes",
        "cpu_limit",
    )
}


def validate_extractor_settings(extractor_settings: ExtractorSettings) -> None:
    if extractor_settings.image and not PINNED_IMAGE_REFERENCE_PATTERN.match(extractor_settings.image):
        raise ConfigurationError(
            f"extractor.image '{extractor_settings.image}' is not pinned (a tag such as ':latest' can change)",
            operator_hint="use the 64-hex image id printed by deploy/build_extractor_image.sh, or name@sha256:<digest>",
        )
    reject_out_of_range_settings("extractor", extractor_settings, EXTRACTOR_RANGES)
    if not extractor_settings.container_runtime.strip():
        raise ConfigurationError('extractor.container_runtime must name an executable, e.g. "podman"')
