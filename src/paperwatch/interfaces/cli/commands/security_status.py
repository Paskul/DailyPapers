"""What `status` says about what may leave the machine on the user's behalf and what may have been paid unseen: the
seed lookup setting, and batches whose requests were sent again although the provider may have billed them."""

from __future__ import annotations

from datetime import timedelta

from paperwatch.app.context import AppContext
from paperwatch.core.clock import format_utc_timestamp, utc_now
from paperwatch.storage.batch_requests import BatchSubmissionStatus, list_possibly_paid_submissions

POSSIBLY_PAID_LOOKBACK = timedelta(days=30)
SHARED_KEY_RECOMMENDATION = (
    "  this happens when another program or installation creates batches with the same API key: use an API key used "
    "by this installation alone"
)

SEED_LOOKUPS_ALLOWED_LINE = (
    "Your own papers: collector.allow_lookup_by_seed_identifier = true; papers you named as examples or rated are "
    "looked up at providers by identifier, used as anchors for citing and related works, and as examples for "
    "recommendations"
)
SEED_LOOKUPS_REFUSED_LINE = (
    "Your own papers: collector.allow_lookup_by_seed_identifier = false; no provider request is built from a paper "
    "you named as an example or rated, nor chosen or labelled by your feedback (only papers paperwatch found through "
    "public routes and judged itself are used as starting points)"
)


def print_security_and_spend_safety(app: AppContext) -> None:
    for line in [*describe_seed_lookup_setting(app), *describe_possibly_paid_batches(app)]:
        print(line)


def describe_seed_lookup_setting(app: AppContext) -> list[str]:
    if app.config.collector.allow_lookup_by_seed_identifier:
        return [SEED_LOOKUPS_ALLOWED_LINE]
    return [SEED_LOOKUPS_REFUSED_LINE]


def describe_possibly_paid_batches(app: AppContext) -> list[str]:
    """One line per submission of the last 30 days that was counted as possibly paid, and the recommendation."""
    submissions = list_possibly_paid_submissions(app.connection, utc_now() - POSSIBLY_PAID_LOOKBACK)
    if not submissions:
        return []
    lines = []
    for submission in submissions:
        what = "was not ours" if submission.status == BatchSubmissionStatus.NOT_OURS else "could not be identified"
        lines.append(
            f"Batch submission {submission.submission_id} on model '{submission.model_name}' {what} "
            f"({format_utc_timestamp(submission.ended_at)}): {submission.note}; its requests were counted as "
            f"possibly paid (${submission.possibly_paid_usd:.2f}) and sent again"
        )
    lines.append(SHARED_KEY_RECOMMENDATION)
    return lines
