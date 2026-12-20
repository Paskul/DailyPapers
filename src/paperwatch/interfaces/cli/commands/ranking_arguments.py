"""Arguments of `paperwatch feedback` and `paperwatch explain` (kept light: the parser imports this at start-up)."""

from __future__ import annotations

import argparse

from paperwatch.interfaces.cli.commands.numeric_options import positive_whole_number

FEEDBACK_LIST_ACTION = "list"
# The verdicts as typed (the stored values use an underscore: paperwatch.storage.paper_feedback.FeedbackVerdict).
FEEDBACK_VERDICT_WORDS = ("relevant", "not-relevant", "seed")


def add_feedback_arguments(feedback_parser: argparse.ArgumentParser) -> None:
    """`paperwatch feedback PAPER relevant|not-relevant|seed [--topic KEY] [--note TEXT]`, or `paperwatch feedback
    list` (paperwatch.interfaces.cli.commands.feedback_command)."""
    feedback_parser.add_argument(
        "paper_reference",
        metavar="PAPER",
        help="internal paper id, arxiv:<id> or doi:<doi> of a catalogued paper; or 'list' to show recent verdicts",
    )
    feedback_parser.add_argument(
        "verdict_word",
        metavar="VERDICT",
        nargs="?",
        choices=FEEDBACK_VERDICT_WORDS,
        help=" | ".join(FEEDBACK_VERDICT_WORDS),
    )
    feedback_parser.add_argument(
        "--topic", dest="topic_key", metavar="KEY", help="the topic it is for (default: every topic; a seed needs one)"
    )
    feedback_parser.add_argument("--note", metavar="TEXT", help="your own words, kept with the verdict")
    feedback_parser.add_argument(
        "--limit",
        type=positive_whole_number,
        default=50,
        help="with 'list': how many recent verdicts to show (default 50)",
    )


def add_explain_arguments(explain_parser: argparse.ArgumentParser) -> None:
    """`paperwatch explain PAPER [--topic KEY]` (paperwatch.interfaces.cli.commands.explain_command)."""
    explain_parser.add_argument("paper_reference", metavar="PAPER", help="internal paper id, arxiv:<id> or doi:<doi>")
    explain_parser.add_argument("--topic", dest="topic_key", metavar="KEY", help="only this topic's score")
