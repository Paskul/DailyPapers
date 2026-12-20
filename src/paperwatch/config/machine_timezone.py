"""The time zone of this machine, as an IANA name, for `[report] timezone` when the settings leave it out.

systemd timers, the report's cut-off and the spend periods all need a zone name that `zoneinfo` knows. The machine's
own zone is found, in this order, from the TZ environment variable, the link /etc/localtime (Linux and macOS), and
the file /etc/timezone (Debian and Ubuntu).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from paperwatch.core.errors import ConfigurationError

LOCALTIME_LINK = Path("/etc/localtime")
TIMEZONE_NAME_FILE = Path("/etc/timezone")
# The IANA name follows the zoneinfo directory in the link target ("/usr/share/zoneinfo/Europe/Berlin",
# "/var/db/timezone/zoneinfo/America/Chicago", "../usr/share/zoneinfo.default/UTC").
_ZONEINFO_TARGET_PATTERN = re.compile(r"zoneinfo[^/]*/(.+)$")


def _known_zone_name(candidate_name: str) -> str | None:
    candidate_name = candidate_name.strip().lstrip(":")
    if not candidate_name:
        return None
    try:
        ZoneInfo(candidate_name)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        return None
    return candidate_name


def detect_machine_timezone_name() -> str:
    """The IANA name of this machine's time zone. Raises ConfigurationError when it cannot be determined."""
    candidate_names: list[str] = [os.environ.get("TZ", "")]
    try:
        link_target = os.readlink(LOCALTIME_LINK)
    except OSError:
        link_target = ""
    target_match = _ZONEINFO_TARGET_PATTERN.search(link_target)
    if target_match:
        candidate_names.append(target_match.group(1))
    try:
        candidate_names.append(TIMEZONE_NAME_FILE.read_text("utf-8"))
    except OSError:
        pass
    for candidate_name in candidate_names:
        known_name = _known_zone_name(candidate_name)
        if known_name is not None:
            return known_name
    raise ConfigurationError(
        "report.timezone is not set and this machine's time zone could not be determined",
        operator_hint='set it in the [report] table, e.g. timezone = "Europe/Berlin" (an IANA name; '
        '"UTC" is always valid)',
    )
