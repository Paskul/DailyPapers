"""[display]: one line of text shown at the top of the reports, the paper notes and the dashboard."""

from __future__ import annotations

from dataclasses import dataclass

from paperwatch.core.errors import ConfigurationError

MAXIMUM_BANNER_CHARACTERS = 200


@dataclass(frozen=True)
class DisplaySettings:
    """What every page and file that paperwatch writes says about itself, besides its content."""

    banner: str = ""  # empty: no line; e.g. "Example data" marks everything the home writes as not real


def validate_display_settings(display_settings: DisplaySettings) -> None:
    banner = display_settings.banner
    if "\n" in banner or "\r" in banner:
        raise ConfigurationError("display.banner must be a single line")
    if len(banner) > MAXIMUM_BANNER_CHARACTERS:
        raise ConfigurationError(f"display.banner must not be longer than {MAXIMUM_BANNER_CHARACTERS} characters")
