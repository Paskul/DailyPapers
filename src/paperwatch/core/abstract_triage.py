"""The vocabulary of abstract triage shared by every layer: the role's prompt version, the rating scale, the parts
of a short list, and the bounds on what a model answer may store.

The prompt version lives here, not only in the role (paperwatch.roles.abstract_triage), because storage decides
whether a stored rating is current: a rating made under another prompt version, or under another relevance hash of
its topic, is stale and the paper counts as unrated. Change the role's prompt or schema, change this version.
"""

from __future__ import annotations

from enum import StrEnum

ABSTRACT_TRIAGE_ROLE_NAME = "abstract_triage"
ABSTRACT_TRIAGE_PROMPT_VERSION = "abstract-triage-v2"
ABSTRACT_TRIAGE_JOB_KIND = "abstract_triage"

MINIMUM_TRIAGE_RATING = 0
MAXIMUM_TRIAGE_RATING = 4
MAXIMUM_TRIAGE_RATING_WITHOUT_ABSTRACT = 2  # a paper known only by its title is never rated above "background"
MAXIMUM_TRIAGE_REASON_CHARACTERS = 300  # the model's one sentence; stored and shown as untrusted text
# A paper offered this many times without a usable rating (the answer left it out, or every answer of its call was
# rejected) is not offered again under the same topic definition and prompt: it stays unrated, is not promoted by
# screening, and no longer counts as waiting (so it cannot hold the topic in the fallback).
MAXIMUM_UNANSWERED_OFFERS = 3


class ShortlistInclusion(StrEnum):
    """Why a paper is on its topic's short list."""

    TOP = "top"  # among the best `shortlist_multiple` x daily slots by fused score
    NEW_RELEASE = "new_release"  # a new release within the new-release window
    EXPLORATION = "exploration"  # the deterministic sample from just below the short list
