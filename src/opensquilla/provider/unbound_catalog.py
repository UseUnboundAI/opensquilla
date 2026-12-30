"""Unbound AI authenticated /v1/models declarations for the agent."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from .types import ModelInfo


def _rate(value: object) -> float | None:
    if not isinstance(value, (int, float, str)) or isinstance(value, bool):
        return None
    try:
        rate = float(value)
    except (ValueError, OverflowError):
        return None
    return rate if math.isfinite(rate) and rate >= 0 else None


def _prices(pricing: object) -> dict[str, float]:
    if (
        not isinstance(pricing, Mapping)
        or pricing.get("currency") != "USD"
        or pricing.get("unit") != "per_1m_tokens"
        or pricing.get("mode") == "quote"
    ):
        return {}
    incoming = _rate(pricing.get("input"))
    outgoing = _rate(pricing.get("output"))
    if incoming is None or outgoing is None:
        return {}
    prices = {"input_cost_per_mtok": incoming, "output_cost_per_mtok": outgoing}
    cached = _rate(pricing.get("cached_input"))
    if cached is not None:
        prices["cache_read_cost_per_mtok"] = cached
    return prices


def _limit(value: object) -> int:
    return value if type(value) is int and value > 0 else 0


def unbound_models(rows: Sequence[Mapping[str, Any]], *, api_key: str) -> list[ModelInfo]:
    """Keep only declared, streaming text chat models with native tool support."""
    models: dict[str, ModelInfo] = {}
    for row in rows:
        model_id = row.get("id")
        name = row.get("name") or model_id
        caps = row.get("capabilities")
        if (
            not isinstance(model_id, str)
            or not model_id
            or not model_id.isprintable()
            or any(ch.isspace() for ch in model_id)
            or not isinstance(name, str)
            or not name.isprintable()
            or (api_key and (api_key in model_id or api_key in name))
            or any(
                "spicy" in str(item).casefold() for item in (model_id, name, row.get("owned_by"))
            )
            or row.get("simulated")
            or row.get("type") != "text"
            or not isinstance(caps, Mapping)
            or caps.get("tools") is not True
            or caps.get("streaming") is not True
            or any(
                not isinstance(row.get(field), list) or required not in row[field]
                for field, required in (
                    ("operations", "chat"),
                    ("input_modalities", "text"),
                    ("output_modalities", "text"),
                )
            )
        ):
            continue
        prices = _prices(row.get("pricing"))
        models[model_id] = ModelInfo(
            provider="unbound",
            model_id=model_id,
            display_name=name,
            context_window=_limit(row.get("context_length")),
            max_output_tokens=_limit(row.get("max_output_tokens")),
            supports_tools=True,
            supports_streaming=True,
            supports_vision="image" in row["input_modalities"] and caps.get("vision", True) is True,
            supports_reasoning=caps.get("reasoning") is True,
            input_cost_per_1k=prices.get("input_cost_per_mtok", 0) / 1000,
            output_cost_per_1k=prices.get("output_cost_per_mtok", 0) / 1000,
            metadata={"prices": prices},
        )
    return list(models.values())


def unbound_entries(models: Sequence[ModelInfo]) -> dict[str, dict[str, Any]]:
    """Only the active connection installs normalized facts in the runtime catalog."""
    entries: dict[str, dict[str, Any]] = {}
    for model in models:
        fields = {
            "display_name": model.display_name,
            "supports_tools": model.supports_tools,
            "supports_vision": model.supports_vision,
            "supports_reasoning": model.supports_reasoning,
            **(model.metadata or {}).get("prices", {}),
        }
        if model.context_window:
            fields["context_window"] = model.context_window
        if model.max_output_tokens:
            fields["max_output_tokens"] = model.max_output_tokens
        entries[model.model_id] = fields
    return entries
