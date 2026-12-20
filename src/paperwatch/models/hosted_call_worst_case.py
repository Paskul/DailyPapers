"""The most a hosted call can cost: what the [spend] limits reserve before its request is sent.

The prompt is counted at one token per UTF-8 byte of the system prompt, the user message and the output schema, plus
a fixed allowance for the chat template and the structured-output instructions. Byte-level tokenizers never make
more tokens than bytes, so this is an upper bound (the context check in roles/base.py uses a closer estimate). Each
prompt token is priced at the dearer of the input and the cache-write price, at the long-prompt price where the
bound passes the model's long-prompt threshold, and the role's whole output allowance at the output price. When the
provider's refusal fallback may answer the request, the same again is added at the price of the dearest model a
fallback can land on.
"""

from __future__ import annotations

import json

from paperwatch.models.types import ModelPrice, StructuredRequest

# The chat template, message framing and the provider's own instructions for structured output.
PROMPT_FRAMING_ALLOWANCE_TOKENS = 2_000


def prompt_token_bound(request: StructuredRequest) -> int:
    """At least as many prompt tokens as the request can have."""
    schema_text = json.dumps(request.output_schema, ensure_ascii=False, sort_keys=True)
    return PROMPT_FRAMING_ALLOWANCE_TOKENS + sum(
        len(text.encode("utf-8")) for text in (request.system_prompt, request.user_message, schema_text)
    )


def worst_case_attempt_cost_usd(price: ModelPrice, prompt_tokens: int, max_output_tokens: int) -> float:
    """One attempt with `prompt_tokens` prompt tokens and the whole output allowance, at the dearest applicable rate."""
    applicable_price = price
    if (
        price.long_prompt_threshold_tokens is not None
        and price.long_prompt_price is not None
        and prompt_tokens > price.long_prompt_threshold_tokens
    ):
        applicable_price = price.long_prompt_price
    prompt_rate = max(applicable_price.input_usd_per_mtok, applicable_price.cache_write_usd_per_mtok)
    return (prompt_tokens * prompt_rate + max_output_tokens * applicable_price.output_usd_per_mtok) / 1_000_000


def worst_case_call_cost_usd(
    request: StructuredRequest, price: ModelPrice | None, fallback_price: ModelPrice | None
) -> float:
    """The call's worst case: one attempt at `price`, plus one at `fallback_price` when a fallback may answer it.
    A model without a price (None) costs nothing."""
    if price is None:
        return 0.0
    prompt_tokens = prompt_token_bound(request)
    worst_case = worst_case_attempt_cost_usd(price, prompt_tokens, request.max_output_tokens)
    if fallback_price is not None:
        worst_case += worst_case_attempt_cost_usd(fallback_price, prompt_tokens, request.max_output_tokens)
    return worst_case
