"""Capabilities and prices of the Anthropic models paperwatch knows, and how settings override them.

Written from the Anthropic documentation on 2026-12-21. Prices change: a model that is missing here, or whose price
changed, is configured with `context_window_tokens`, `max_output_tokens` and the `*_usd_per_mtok` keys of its
`[models.<name>]` table. An unknown model without those overrides is a configuration error, so a hosted call always
has a price and counts toward the spend limits.
"""

from __future__ import annotations

from dataclasses import dataclass

from paperwatch.config import REFUSAL_FALLBACK_DEFAULT, ModelSettings
from paperwatch.core.errors import ConfigurationError
from paperwatch.models.types import ModelCapabilities, ModelPrice

PRICE_TABLE_DATE = "2026-12-21"
ANTHROPIC_REASONING_LEVELS = ("low", "medium", "high", "xhigh", "max")


@dataclass(frozen=True)
class KnownAnthropicModel:
    context_window_tokens: int
    max_output_tokens: int
    price: ModelPrice


# USD per million tokens: input, output, cache read (hits and refreshes), 5-minute cache write. Every model a request
# can run on: the configurable ones below, and the models the API's server-side fallback can answer with.
ANTHROPIC_PRICES: dict[str, ModelPrice] = {
    "claude-fable-5-2": ModelPrice(8.0, 40.0, 0.20, 10.0),
    "claude-fable-5-1": ModelPrice(10.0, 50.0, 0.25, 12.50),
    "claude-fable-5": ModelPrice(10.0, 50.0, 1.0, 12.50),
    "claude-opus-5-6": ModelPrice(4.0, 20.0, 0.20, 5.0),
    "claude-opus-5-5": ModelPrice(4.0, 20.0, 0.20, 5.0),
    "claude-opus-5": ModelPrice(5.0, 25.0, 0.50, 6.25),
    "claude-opus-4-8": ModelPrice(5.0, 25.0, 0.50, 6.25),
    "claude-opus-4-7": ModelPrice(5.0, 25.0, 0.50, 6.25),
    "claude-sonnet-5-6": ModelPrice(2.0, 10.0, 0.10, 2.50),
    "claude-sonnet-5-5": ModelPrice(2.0, 10.0, 0.10, 2.50),
    "claude-sonnet-5": ModelPrice(2.0, 10.0, 0.20, 2.50),
    "claude-sonnet-4-6": ModelPrice(3.0, 15.0, 0.30, 3.75),
    "claude-haiku-5-5": ModelPrice(
        0.10,
        0.50,
        0.01,
        0.125,
        long_prompt_threshold_tokens=100_000,
        long_prompt_price=ModelPrice(0.50, 2.50, 0.05, 0.625),
    ),
    "claude-haiku-4-5": ModelPrice(1.0, 5.0, 0.10, 1.25),
}

# The models a [models.<name>] table may name without overrides: their limits and prices.
KNOWN_ANTHROPIC_MODELS: dict[str, KnownAnthropicModel] = {
    model_id: KnownAnthropicModel(1_000_000, 128_000, ANTHROPIC_PRICES[model_id])
    for model_id in (
        "claude-opus-5-6",
        "claude-sonnet-5-6",
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
    )
}


# The known models later than Claude 5.5. Their structured answers can differ: an array may stop after its first item
# (models/anthropic_item_end.py), and the effort they default to is sent even when a role asks for the server's.
LATER_MODEL_DEFAULT_EFFORTS = {"claude-opus-5-6": "medium", "claude-sonnet-5-6": "medium"}


def may_cut_arrays_short(model_id: str) -> bool:
    """True for a model later than Claude 5.5, and for one the price table does not know (taken to be newer)."""
    return model_id in LATER_MODEL_DEFAULT_EFFORTS or model_id not in ANTHROPIC_PRICES


# Models the provider's refusal fallback does not run on: their refusals stand.
MODELS_WITHOUT_REFUSAL_FALLBACK = frozenset({"claude-haiku-5-5"})


def dearest_fallback_price() -> ModelPrice:
    """Each rate at its highest over every model a fallback can land on: no fallback attempt costs more."""
    prices = [*ANTHROPIC_PRICES.values()]
    prices += [price.long_prompt_price for price in prices if price.long_prompt_price is not None]
    return ModelPrice(
        input_usd_per_mtok=max(price.input_usd_per_mtok for price in prices),
        output_usd_per_mtok=max(price.output_usd_per_mtok for price in prices),
        cache_read_usd_per_mtok=max(price.cache_read_usd_per_mtok for price in prices),
        cache_write_usd_per_mtok=max(price.cache_write_usd_per_mtok for price in prices),
    )


def refusal_fallback_price_bound(model_settings: ModelSettings) -> ModelPrice | None:
    """The price that bounds a fallback attempt of a request on this model; None when no fallback can answer it."""
    if (
        model_settings.refusal_fallback != REFUSAL_FALLBACK_DEFAULT
        or model_settings.model in MODELS_WITHOUT_REFUSAL_FALLBACK
    ):
        return None
    return dearest_fallback_price()


def price_of_answering_model(
    model_id: str, configured_model_id: str, configured_price: ModelPrice
) -> tuple[ModelPrice, bool]:
    """The price of the model that ran one attempt, and whether it is assumed. The configured model keeps its
    configured price (settings may override it); a model missing from the table is priced as the configured one."""
    if model_id == configured_model_id:
        return configured_price, False
    if model_id in ANTHROPIC_PRICES:
        return ANTHROPIC_PRICES[model_id], False
    return configured_price, True


def anthropic_model_capabilities(model_settings: ModelSettings, model_label: str) -> ModelCapabilities:
    """The built-in values for `model_settings.model`, with every override from the settings applied."""
    known_model = KNOWN_ANTHROPIC_MODELS.get(model_settings.model)
    if known_model is None and not (
        model_settings.context_window_tokens and model_settings.max_output_tokens and model_settings.has_price_override
    ):
        raise ConfigurationError(
            f"{model_label}: paperwatch has no capabilities or prices for '{model_settings.model}' "
            f"(known: {', '.join(sorted(KNOWN_ANTHROPIC_MODELS))}; table of {PRICE_TABLE_DATE})",
            operator_hint=f"set context_window_tokens, max_output_tokens, input_usd_per_mtok and "
            f"output_usd_per_mtok in [{model_label}]",
        )
    price = known_model.price if known_model is not None else None
    if model_settings.has_price_override:
        price = ModelPrice(
            input_usd_per_mtok=model_settings.input_usd_per_mtok,
            output_usd_per_mtok=model_settings.output_usd_per_mtok,
            cache_read_usd_per_mtok=model_settings.cache_read_usd_per_mtok,
            cache_write_usd_per_mtok=model_settings.cache_write_usd_per_mtok,
        )
    if price is None:  # unreachable: an unknown model without a price was refused above
        raise ConfigurationError(f"[{model_label}] has no price")
    return ModelCapabilities(
        context_window_tokens=model_settings.context_window_tokens
        or (known_model.context_window_tokens if known_model else 0),
        max_output_tokens=model_settings.max_output_tokens or (known_model.max_output_tokens if known_model else 0),
        max_concurrent_requests=model_settings.max_concurrent_requests,
        reasoning_levels=ANTHROPIC_REASONING_LEVELS,
        hosted=True,
        price=price,
    )
