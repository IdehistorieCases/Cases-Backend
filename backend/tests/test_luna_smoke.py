"""The live smoke check uses only an in-memory transport in ordinary tests."""
import json

import httpx
import pytest

from app.core.settings import Settings
from scripts.smoke_luna import SmokeFailure, check_luna, main


@pytest.mark.asyncio
async def test_luna_smoke_checks_auth_and_validates_one_completion():
    calls = []

    def handle(request):
        calls.append(request.url.path)
        assert request.headers["authorization"] == "Bearer " + "x" * 32
        if request.url.path == "/health":
            return httpx.Response(200)
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "gpt-6-luna"}]})
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        assert body["model"] == "gpt-6-luna"
        assert body["response_format"]["type"] == "json_schema"
        return httpx.Response(
            200,
            headers={"x-provider-id": "codex_cli", "x-reasoning-effort": "high"},
            json={"model": "gpt-6-luna", "choices": [{
                "finish_reason": "stop",
                "message": {"content": json.dumps({"language": "da", "reply": "God dag."})},
            }]},
        )

    settings = Settings(_env_file=None, inference_gateway_base_url="http://gateway.test",
                        inference_gateway_token="x" * 32, luna_model_id="gpt-6-luna")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        reply = await check_luna(settings, client)
    assert reply.language == "da"
    assert calls == ["/health", "/v1/models", "/v1/chat/completions"]


@pytest.mark.asyncio
async def test_smoke_without_token_never_contacts_gateway():
    def unexpected(_request):
        pytest.fail("unconfigured smoke must not make HTTP requests")

    settings = Settings(_env_file=None, inference_gateway_token="")
    async with httpx.AsyncClient(transport=httpx.MockTransport(unexpected)) as client:
        with pytest.raises(SmokeFailure, match="gateway_not_configured"):
            await check_luna(settings, client)


@pytest.mark.asyncio
async def test_smoke_rejects_unavailable_model_without_generation():
    calls = []

    def handle(request):
        calls.append(request.url.path)
        if request.url.path == "/health":
            return httpx.Response(200)
        return httpx.Response(200, json={"data": [{"id": "other"}]})

    settings = Settings(_env_file=None, inference_gateway_base_url="http://gateway.test",
                        inference_gateway_token="x" * 32, luna_model_id="gpt-6-luna")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(SmokeFailure, match="luna_not_ready"):
            await check_luna(settings, client)
    assert calls == ["/health", "/v1/models"]


def test_smoke_requires_explicit_live_flag(monkeypatch):
    monkeypatch.setattr("sys.argv", ["smoke_luna"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
