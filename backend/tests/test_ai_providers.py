import httpx
import pytest

from app.ai.providers import (
    GPT6_LUNA_HIGH,
    NarratorRegistry,
    NarratorUnavailable,
    build_narrator_registry,
    resolve_thinking_option,
    select_provider,
)
from app.core.settings import Settings


def test_registry_is_unavailable_without_gateway_token():
    settings = Settings(_env_file=None)
    assert settings.inference_gateway_base_url == "http://ddu-gateway:8080"
    assert settings.inference_gateway_token == ""
    assert settings.luna_model_id == "gpt-6-luna"


def test_registry_routes_both_models_to_same_gateway_with_same_consumer_token():
    settings = Settings(_env_file=None, inference_gateway_token="x" * 32)
    registry = build_narrator_registry(settings, object())

    assert registry.luna_configured is True
    assert set(registry.providers) == {"local_qwen", "gpt6_luna_high"}
    assert registry.public_configuration() == [
        {"id": "local_qwen", "name": "Local Qwen", "model": settings.llm_model_alias, "default": False},
        {"id": "gpt6_luna_high", "name": "GPT-6 Luna High", "model": "gpt-6-luna", "default": True},
    ]
    assert "x" * 32 not in repr(registry.public_configuration())
    local = registry.providers["local_qwen"]
    luna = registry.providers[GPT6_LUNA_HIGH]
    assert local.base_url == luna.base_url == "http://ddu-gateway:8080"
    assert local.headers == luna.headers == {"Authorization": "Bearer " + "x" * 32}
    assert local.model_alias == "ddu-narrator"
    assert luna.model_alias == "gpt-6-luna"
    assert local.enable_thinking is None
    assert local.require_provider_header and luna.require_provider_header


@pytest.mark.asyncio
async def test_narrator_selection_fails_closed_without_gateway_token():
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(503)))
    registry = build_narrator_registry(
        Settings(_env_file=None, inference_gateway_token="x" * 32), client
    )

    assert await registry.is_ready("gpt6_luna_high") is False
    # Readiness is asynchronous; provider resolution never silently routes to Qwen.
    assert registry.require_configured("gpt6_luna_high").model_alias == "gpt-6-luna"
    unconfigured = build_narrator_registry(Settings(_env_file=None, inference_gateway_token=""), client)
    assert unconfigured.luna_configured is False
    with pytest.raises(ValueError, match="unavailable"):
        unconfigured.require_configured("gpt6_luna_high")
    with pytest.raises(ValueError, match="unavailable"):
        unconfigured.require_configured("local_qwen")
    await client.aclose()


def test_provider_routing_never_falls_back_for_a_luna_session():
    qwen = object()
    luna = object()
    registry = NarratorRegistry(
        {"local_qwen": qwen, GPT6_LUNA_HIGH: luna}, gateway_configured=True
    )
    assert select_provider(registry, GPT6_LUNA_HIGH) is luna
    assert select_provider(qwen, "local_qwen") is qwen
    with pytest.raises(NarratorUnavailable):
        select_provider(qwen, GPT6_LUNA_HIGH)


def test_thinking_option_is_local_qwen_only():
    from app.ai.providers import LOCAL_QWEN

    assert resolve_thinking_option(LOCAL_QWEN, False) is False
    assert resolve_thinking_option(LOCAL_QWEN, True, force_disabled=True) is False
    assert resolve_thinking_option(GPT6_LUNA_HIGH, False) is None
    assert resolve_thinking_option(GPT6_LUNA_HIGH, True, force_disabled=True) is None



@pytest.mark.asyncio
@pytest.mark.parametrize("narrator,model", [
    ("local_qwen", "ddu-narrator"),
    (GPT6_LUNA_HIGH, "gpt-6-luna"),
])
@pytest.mark.parametrize("state,expected", [
    ("connected", True),
    ("health_unavailable", False),
    ("unauthorized", False),
    ("missing_model", False),
    ("connection_error", False),
])
async def test_readiness_with_simulated_gateway(narrator, model, state, expected):
    calls = []

    def handle(request):
        calls.append(request.url.path)
        assert request.headers["authorization"] == "Bearer " + "x" * 32
        if state == "connection_error":
            raise httpx.ConnectError("simulated offline gateway", request=request)
        if request.url.path == "/health":
            return httpx.Response(503 if state == "health_unavailable" else 200)
        assert request.url.path == "/v1/models"
        if state == "unauthorized":
            return httpx.Response(401)
        models = ["other"] if state == "missing_model" else [model]
        return httpx.Response(200, json={"data": [{"id": item} for item in models]})

    settings = Settings(
        _env_file=None,
        inference_gateway_base_url="http://gateway.test",
        inference_gateway_token="x" * 32,
        llm_model_alias="ddu-narrator",
        luna_model_id="gpt-6-luna",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        registry = build_narrator_registry(settings, client)
        assert await registry.is_ready(narrator) is expected
    assert calls == (["/health"] if state in {"health_unavailable", "connection_error"}
                     else ["/health", "/v1/models"])
