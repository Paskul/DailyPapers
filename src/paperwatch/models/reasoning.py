"""Separate the final answer from reasoning output.

llama.cpp started with `--reasoning on` returns reasoning in `message.reasoning_content` and the answer in
`message.content`. If the server is started with `--reasoning-format none`, the reasoning arrives inline instead, as
a <think>...</think> block that stands BEFORE the answer in `content` (or, when the chat template already opened the
block in the prompt, as text ending in </think> before the answer).

Only that leading block is reasoning. The answer itself may quote a paper that writes about such tags ("the model
reasons between <think> and </think> tags"), so text after the answer has begun is never altered, and when the server
already returned the reasoning apart, `content` is taken unchanged.
"""

from __future__ import annotations

import re

LEADING_THINK_BLOCK_PATTERN = re.compile(r"\A\s*<think>(.*?)</think>", re.DOTALL)
UNFINISHED_LEADING_THINK_PATTERN = re.compile(r"\A\s*<think>(.*)\Z", re.DOTALL)
THINK_CLOSE_TAG = "</think>"
# How an answer begins: a JSON object or array, or a fenced code block around one.
ANSWER_START_PATTERN = re.compile(r"\A\s*(?:\{|\[|```)")


def separate_reasoning_from_final_answer(
    message_content: str | None, message_reasoning_content: str | None
) -> tuple[str, str]:
    """Return (final_answer_text, reasoning_text). The answer is `message_content` without a reasoning block that
    stands before it; nothing inside the answer is changed."""
    content = message_content or ""
    if message_reasoning_content and message_reasoning_content.strip():
        return content.strip(), message_reasoning_content.strip()

    leading_block = LEADING_THINK_BLOCK_PATTERN.match(content)
    if leading_block is not None:
        return content[leading_block.end() :].strip(), leading_block.group(1).strip()
    # An opening tag that is never closed: the output stopped while still reasoning, so there is no final answer.
    unfinished_block = UNFINISHED_LEADING_THINK_PATTERN.match(content)
    if unfinished_block is not None:
        return "", unfinished_block.group(1).strip()
    # The chat template put the opening tag in the prompt, so the output starts with reasoning that ends in a closing
    # tag. A content that already begins as an answer has no such reasoning.
    if THINK_CLOSE_TAG in content and ANSWER_START_PATTERN.match(content) is None:
        leading_reasoning, _, answer_text = content.partition(THINK_CLOSE_TAG)
        return answer_text.strip(), leading_reasoning.strip()
    return content.strip(), ""
