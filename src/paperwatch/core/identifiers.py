"""Internal identifiers. These, never titles or provider strings, are used in filenames and note paths."""

from __future__ import annotations

import re
import secrets

from paperwatch.core.errors import UnsafeOutputPath

PAPER_ID_PREFIX = "p"
JOB_ID_PREFIX = "j"
REVIEW_ID_PREFIX = "r"
MODEL_CALL_ID_PREFIX = "c"
EDITION_ID_PREFIX = "e"
READING_GENERATION_ID_PREFIX = "g"  # explicit operator rereads
COMPARISON_ID_PREFIX = "k"
RANKING_EVALUATION_RUN_ID_PREFIX = "q"


def new_internal_id(prefix: str) -> str:
    """Return e.g. 'p_3f9a1c0b7d2e4a51'. Only [a-z0-9_] characters, so it is always safe as a path component."""
    return f"{prefix}_{secrets.token_hex(8)}"


# The form new_internal_id produces. Matched whole (fullmatch), so a trailing newline or a path separator never passes.
INTERNAL_ID_PATTERN = re.compile(r"[a-z]_[0-9a-f]{16}")


def is_internal_id(value: object, prefix: str | None = None) -> bool:
    """True if `value` has the form of an internal id (with this `prefix`, when one is given)."""
    return (
        isinstance(value, str)
        and INTERNAL_ID_PATTERN.fullmatch(value) is not None
        and (prefix is None or value.startswith(prefix + "_"))
    )


def require_internal_id(value: object, prefix: str, what: str) -> str:
    """`value` if it is an internal id with `prefix`; raises UnsafeOutputPath otherwise. Call wherever an id read from
    the database becomes part of a file path or a link."""
    if not isinstance(value, str) or not is_internal_id(value, prefix):
        raise UnsafeOutputPath(f"{what} {str(value)[:80]!r} is not an internal id ({prefix}_ and 16 hex digits)")
    return value
