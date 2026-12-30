"""Offline Unbound AI catalog, selection, request and accounting contracts."""

from __future__ import annotations

import json

import httpx
import pytest

from opensquilla.engine.pricing import resolve_model_price
from opensquilla.engine.usage_accounting import normalize_provider_usage
from opensquilla.gateway.config import GatewayConfig
from opensquilla.gateway.model_catalog_refresh import (
    live_catalog_refresh_fingerprint,
    refresh_live_model_catalog,
    refresh_live_model_catalog_if_changed,
)
from opensquilla.onboarding.probe import discover_selectable_provider_models
from opensquilla.onboarding.provider_specs import provider_catalog_payload
from opensquilla.provider.model_catalog import ModelCatalog
from opensquilla.provider.openai import OpenAIProvider
from opensquilla.provider.selector import (
    ModelSelector,
    ProviderBuildError,
    ProviderConfig,
    SelectorConfig,
    build_provider,
)
from opensquilla.provider.types import (
    ChatConfig,
    ContentBlockImage,
    ContentBlockText,
    DoneEvent,
    ErrorEvent,
    Message,
    ToolDefinition,
    ToolUseEndEvent,
)
from opensquilla.provider.unbound_catalog import unbound_entries, unbound_models

BASE = "https://api.useunbound.ai/v1"
MODEL = "example/agent"
KEY = "mock-unbound-key"
ROW = {
    "id": MODEL, "type": "text", "name": "Example agent",
    "operations": ["chat"], "input_modalities": ["text", "image"],
    "output_modalities": ["text"], "context_length": 200000, "max_output_tokens": 131072,
    "capabilities": {"streaming": True, "tools": True},
    "pricing": {
        "currency": "USD", "unit": "per_1m_tokens",
        "input": "2", "output": "4", "cached_input": "0.5",
    },
}


def mock_api(monkeypatch, handler):
    async def client(self, *, timeout):
        return httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=timeout)

    monkeypatch.setattr(OpenAIProvider, "_build_http_client", client)


def test_setup_and_endpoint():
    entry = next(p for p in provider_catalog_payload() if p["providerId"] == "unbound")
    assert entry["label"] == "Unbound AI (experimental)"
    assert entry["envKey"] == "UNBOUND_API_KEY"
    assert entry["defaultBaseUrl"] == BASE
    assert entry["requiresApiKey"] and not entry["defaultDirectModel"]
    with pytest.raises(ProviderBuildError):
        build_provider("unbound", MODEL, KEY, base_url="https://example.invalid/v1")


async def test_picker_is_credential_scoped_and_only_lists_agent_models(monkeypatch):
    def handle(request):
        assert request.method == "GET" and str(request.url) == BASE + "/models"
        if request.headers["authorization"] != "Bearer " + KEY:
            return httpx.Response(401, json={"error": "bad key"})
        rejected = [
            {"id": "SpIcY/chat"}, {"name": "Spicy"}, {"owned_by": "Spicy"},
            {"type": "image"}, {"operations": ["video_generation"]},
            {"simulated": True}, {"input_modalities": ["audio"]},
            {"output_modalities": ["image"]}, {"capabilities": {"tools": True}},
            {"capabilities": {"streaming": True}}, {"name": KEY}, {"id": "bad\nid"},
        ]
        return httpx.Response(200, json={"data": [
            ROW, *[{**ROW, **fields} for fields in rejected],
            {**ROW, "id": "text-only", "input_modalities": ["text"], "pricing": None,
             "context_length": None, "max_output_tokens": None},
        ]})

    mock_api(monkeypatch, handle)
    monkeypatch.setenv("UNBOUND_API_KEY", KEY)
    result = await discover_selectable_provider_models(provider_id="unbound", persist_catalog=True)
    assert result.ok and result.source == "live"
    assert [row["id"] for row in result.models] == [MODEL, "text-only"]
    first, second = result.models
    assert first["capabilities"] == ["chat", "tools", "vision"]
    assert first["pricing"] == {"inputPer1k": 0.002, "outputPer1k": 0.004}
    assert (first["contextWindow"], first["maxOutputTokens"]) == (200000, 131072)
    assert second["pricing"] is None and second["capabilities"] == ["chat", "tools"]
    assert second["contextWindow"] == second["maxOutputTokens"] == 0
    monkeypatch.setenv("UNBOUND_API_KEY", "different-mock-key")
    failed = await discover_selectable_provider_models(provider_id="unbound", persist_catalog=True)
    assert not failed.ok and not failed.models
    assert "different-mock-key" not in repr(failed)


async def test_active_catalog_and_rotation(monkeypatch):
    catalog = ModelCatalog()
    config = GatewayConfig(llm={"provider": "unbound", "model": MODEL, "base_url": BASE})
    monkeypatch.setenv("UNBOUND_API_KEY", KEY)

    def handle(request):
        assert request.headers["authorization"] == "Bearer " + KEY
        return httpx.Response(200, json={"data": [ROW]})

    mock_api(monkeypatch, handle)
    assert await refresh_live_model_catalog(config, catalog=catalog) == {"unbound": 1}
    assert catalog.resolve_context_window(MODEL, "unbound") == 200000
    assert catalog.resolve_max_tokens(MODEL, provider="unbound") == 131072
    assert catalog.get_capabilities(MODEL, provider_name="unbound").supports_vision
    assert not catalog.get_capabilities(MODEL, provider_name="openai").supports_vision
    previous = live_catalog_refresh_fingerprint(config)
    monkeypatch.delenv("UNBOUND_API_KEY")
    await refresh_live_model_catalog_if_changed(previous, config, catalog=catalog)
    assert catalog.resolve_entry(MODEL, provider="unbound").input_cost_per_mtok is None


@pytest.mark.parametrize("change", [
    {"unit": "per_image"}, {"currency": "EUR"}, {"input": "NaN"},
    {"output": None}, {"input": "-1"}, {"mode": "quote"},
])
def test_incomplete_prices_never_inherit_foreign_rates(monkeypatch, change):
    catalog = ModelCatalog()
    monkeypatch.setattr("opensquilla.provider.model_catalog.shared_catalog", lambda: catalog)
    catalog._populate_from_data([{"id": MODEL, "pricing": {"prompt": "1", "completion": "2"}}])
    rows = [{**ROW, "pricing": {**ROW["pricing"], **change}}]
    catalog.set_live_provider_entries("unbound", unbound_entries(unbound_models(rows, api_key=KEY)))
    assert not resolve_model_price(MODEL, "unbound").has_accounting_price


async def test_unlisted_and_nonvision_models_fail_before_chat(monkeypatch):
    calls = []

    def handle(request):
        calls.append(request.method)
        return httpx.Response(200, json={"data": [{**ROW, "input_modalities": ["text"]}]})

    mock_api(monkeypatch, handle)
    message = Message(role="user", content=[ContentBlockImage(media_type="image/png", data="YQ==")])
    for model in ("spicy/hidden", "studio/image", MODEL):
        provider = build_provider("unbound", model, KEY)
        events = [event async for event in provider.chat([message])]
        assert isinstance(events[-1], ErrorEvent)
    assert calls == ["GET"] * 3


async def test_stream_tools_usage_and_long_routed_request(monkeypatch):
    catalog = ModelCatalog()
    monkeypatch.setattr("opensquilla.provider.model_catalog.shared_catalog", lambda: catalog)
    entries = unbound_entries(unbound_models([ROW], api_key=KEY))
    catalog.set_live_provider_entries("unbound", entries)
    sent = []

    def handle(request):
        assert request.headers["authorization"] == "Bearer " + KEY
        if request.method == "GET":
            return httpx.Response(200, json={"data": [ROW]})
        assert str(request.url) == BASE + "/chat/completions"
        assert request.headers["idempotency-key"]
        sent.append(json.loads(request.content))
        deltas = [
            {"content": "Checking"},
            {"tool_calls": [{"index": 0, "id": "call_a", "type": "function",
                             "function": {"name": "lookup", "arguments": '{"x":'}}]},
            {"tool_calls": [{"index": 0, "function": {"arguments": "1}"}}]},
        ]
        chunks = [{"choices": [{"index": 0, "delta": d, "finish_reason": None}]} for d in deltas]
        chunks.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})
        chunks.append({"choices": [], "usage": {
            "prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110,
            "prompt_tokens_details": {"cached_tokens": 20},
            "completion_tokens_details": {"reasoning_tokens": 3},
        }})
        body = "".join("data: " + json.dumps(c) + "\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    mock_api(monkeypatch, handle)
    selector = ModelSelector(SelectorConfig(
        primary=ProviderConfig("openai", "other", api_key="other-mock-key"),
        fallbacks=[ProviderConfig("unbound", MODEL, api_key=KEY)],
    ))
    provider = selector.next_fallback()
    assert provider is not None and provider.provider_id == "unbound"
    text = "long request " * 10000
    message = Message(role="user", content=[
        ContentBlockText(text=text), ContentBlockImage(media_type="image/png", data="YQ=="),
    ])
    tool = ToolDefinition(name="lookup", description="Find", input_schema={
        "type": "object", "properties": {"x": {"type": "integer"}},
    })
    for config in (ChatConfig(), ChatConfig(max_tokens=90000)):
        events = [event async for event in provider.chat([message], tools=[tool], config=config)]
        assert not [e for e in events if isinstance(e, ErrorEvent)]
        assert any(e.kind == "text_delta" and e.text == "Checking" for e in events)
        end = next(e for e in events if isinstance(e, ToolUseEndEvent))
        assert end.arguments == {"x": 1} and end.tool_name == "lookup"
        done = events[-1]
        assert isinstance(done, DoneEvent)
        usage = normalize_provider_usage(
            done, default_provider="unbound", default_model=MODEL, completed_at_ms=1,
        )
        assert (usage.input_tokens, usage.output_tokens) == (100, 10)
        assert (usage.cache_read_tokens, usage.reasoning_tokens) == (20, 3)
        assert usage.cost_source == "opensquilla_estimate"
        assert usage.estimated_cost_nanos == 210000 and not usage.billed_cost_nanos
    assert len(sent) == 2
    assert "max_tokens" not in sent[0] and "max_completion_tokens" not in sent[0]
    assert sent[1]["max_tokens"] == 90000
    for payload in sent:
        assert payload["model"] == MODEL and payload["stream_options"]["include_usage"]
        assert payload["tools"][0]["function"]["name"] == "lookup"
        parts = payload["messages"][0]["content"]
        assert parts[0]["text"] == text and parts[1]["type"] == "image_url"
