"""Print the end of a log file as GitHub annotations: `python3 annotate_log_end.py LOG TITLE`.

GitHub shows the log of a job only to people who are signed in, and annotations to everyone. The test run reports its
failed tests in the same way (tests/conftest.py).
"""

import re
import sys
from pathlib import Path

CHARACTERS_PER_ANNOTATION = 3500  # GitHub cuts a longer message
MAXIMUM_ANNOTATIONS = 3
TERMINAL_COLORS = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def main() -> None:
    log_path, title = sys.argv[1:]
    text = TERMINAL_COLORS.sub("", Path(log_path).read_text(encoding="utf-8", errors="replace"))
    lines = [line for line in text.splitlines() if line.strip() and not line.endswith(("Passed", "Skipped"))]
    # pre-commit ends the line of each check with its result.
    failed_checks = [line.replace("%", "%25") for line in lines if line.endswith("Failed")]
    if failed_checks:
        print(f"::error title={title}: failed checks::{'%0A'.join(failed_checks)}")
    end = "\n".join(lines)[-CHARACTERS_PER_ANNOTATION * MAXIMUM_ANNOTATIONS :]
    for start in range(0, len(end), CHARACTERS_PER_ANNOTATION):
        part = end[start : start + CHARACTERS_PER_ANNOTATION]
        escaped = part.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        print(f"::error title={title}::{escaped}")


if __name__ == "__main__":
    main()
