"""Settings that earlier versions had and this one does not, with what replaced each.

A settings file that still sets one is refused with this text instead of the generic unknown-key message, so the
reader knows whether to delete the line or move its value.
"""

from __future__ import annotations

_CANDIDATE_BOUND = (
    "`collection.candidate_safety_limit_per_run` replaced it: every record a provider returns now becomes a "
    "candidate, and that one per-run limit only bounds a runaway provider. Delete the line"
)

REMOVED_SETTINGS: dict[str, str] = {
    "collection.daily_new_candidate_budget": _CANDIDATE_BOUND,
    "collection.current_release_reserved_candidates": _CANDIDATE_BOUND,
    "collection.category_feed_candidate_limit": _CANDIDATE_BOUND,
    "collection.historical_reserved_candidates": (
        "nothing replaces it, because it is not needed any more: the historical search is bounded by "
        "`collection.historical_candidates_per_topic` and `collection.historical_pages_per_topic_per_run`, and no "
        "daily budget is shared with current releases. Delete the line"
    ),
    "model.required_context_tokens": (
        "it was renamed `model.context_window_tokens` (the per-slot context of the local server, which `doctor` "
        "checks). Rename the key"
    ),
}
