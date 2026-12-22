"""Settings that earlier versions had and this one does not.

A REMOVED setting is refused with the text below instead of the generic unknown-key message, so the reader knows
whether to delete the line or move its value. A RETIRED one stands in every settings file, because the example file of
earlier versions set it: the file keeps working, the line is passed over whatever its value, and `paperwatch init` and
`paperwatch doctor` say that it can go. Only a value that asks for the opposite of what paperwatch does now is refused
(`refusal_of_retired_setting`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from paperwatch.core.plurals import choose_by_count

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

# All of them steered the promotion without abstract ratings, which chose worse papers (docs/RANKING.md).
RETIRED_SETTINGS = (
    "screening.near_cutoff_promotions",
    "screening.diversity",
    "screening.new_release_minimum_score",
    "screening.new_release_rank_window",
    "screening.triage.enabled",
)


def refusal_of_retired_setting(setting: str, value: object) -> str | None:
    """Why `value` of a retired setting is refused, or None when the line is passed over."""
    if setting == "screening.triage.enabled" and value is False:
        return (
            "`screening.triage.enabled = false` is not possible any more: every paper is chosen by the model's rating "
            "of its abstract. When the model gives no rating for `screening.triage.max_wait_hours`, papers are still "
            "chosen by the ranking alone. Delete the line"
        )
    return None


def retired_settings_in(raw_config: Mapping[str, object]) -> tuple[str, ...]:
    """The retired settings that a parsed config.toml still sets."""
    found = []
    for setting in RETIRED_SETTINGS:
        value: object = raw_config
        for key in setting.split("."):
            value = value.get(key) if isinstance(value, Mapping) else None
        if value is not None:
            found.append(setting)
    return tuple(found)


def describe_retired_settings(settings: Sequence[str]) -> str:
    """One sentence for the operator about the retired settings a file still sets."""
    return (
        f"{', '.join(settings)} {choose_by_count(len(settings), 'has', 'have')} no effect any more (every paper is "
        "chosen by the model's rating of its abstract); you can delete "
        f"{choose_by_count(len(settings), 'this line', 'these lines')} from your settings file"
    )
