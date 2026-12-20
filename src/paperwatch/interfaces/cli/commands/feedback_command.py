"""`paperwatch feedback PAPER relevant|not-relevant|seed [--topic KEY] [--note TEXT]` and `paperwatch feedback list`.

Runs under the no-network egress policy: verdicts are local data. A verdict takes effect at the next `collect`: the
candidates are rescored against the new feedback (from cached vectors) and, for `seed`, against the topic's new seed.
Titles are untrusted text; control characters are removed before printing.
"""

from __future__ import annotations

import argparse

from paperwatch.app.context import AppContext
from paperwatch.core.errors import TopicChangeRejected
from paperwatch.interfaces.cli.commands.ranking_arguments import FEEDBACK_LIST_ACTION
from paperwatch.storage.paper_feedback import FeedbackVerdict, load_feedback_history
from paperwatch.topics.paper_feedback_operations import record_paper_feedback

GIVEN_BY_COMMAND_LINE = "cli"
TITLE_DISPLAY_CHARACTERS = 90


def printable_text(untrusted_text: str, maximum_characters: int) -> str:
    """One line of untrusted text for the terminal: control characters become spaces, then it is shortened."""
    one_line = "".join(character if character.isprintable() else " " for character in untrusted_text)
    return one_line if len(one_line) <= maximum_characters else one_line[: maximum_characters - 1] + "…"


def run_feedback_command(app: AppContext, arguments: argparse.Namespace) -> int:
    if arguments.paper_reference == FEEDBACK_LIST_ACTION and arguments.verdict_word is None:
        _print_feedback_list(app, arguments.limit)
        return 0
    if arguments.verdict_word is None:
        raise TopicChangeRejected(
            "a verdict is missing", operator_hint="paperwatch feedback PAPER relevant|not-relevant|seed"
        )
    recorded = record_paper_feedback(
        app.connection,
        arguments.paper_reference,
        FeedbackVerdict(arguments.verdict_word.replace("-", "_")),
        topic_key=arguments.topic_key,
        note=arguments.note,
        given_by=GIVEN_BY_COMMAND_LINE,
    )
    print(recorded.summary)
    print("It takes effect at the next `paperwatch collect`.")
    return 0


def _print_feedback_list(app: AppContext, limit: int) -> None:
    history = load_feedback_history(app.connection, max(1, limit))
    if not history:
        print("No feedback yet. Give some with: paperwatch feedback PAPER relevant|not-relevant|seed")
        return
    print(f"Feedback, newest first ({len(history)} shown):")
    for feedback in history:
        scope = printable_text(feedback.topic_key, 40) if feedback.topic_key else "every topic"
        note = f"  note: {printable_text(feedback.note, 80)}" if feedback.note else ""
        print(
            f"  {feedback.given_at}  {feedback.verdict.value:<12}  {scope:<20}  {feedback.paper_id}  "
            f"{printable_text(feedback.paper_title, TITLE_DISPLAY_CHARACTERS)}{note}"
        )
