"""Run one explicitly authorized Luna readiness and structured-generation probe."""
import argparse
import asyncio
import json

import httpx

from app.ai.llm import ProbeReply
from app.ai.providers import GPT6_LUNA_HIGH, build_narrator_registry
from app.core.settings import Settings


class SmokeFailure(RuntimeError):
    """A safe, non-secret failure code for the command line."""


async def check_luna(settings: Settings, client: httpx.AsyncClient) -> ProbeReply:
    if not settings.inference_gateway_token:
        raise SmokeFailure("gateway_not_configured")
    registry = build_narrator_registry(settings, client)
    if not await registry.is_ready(GPT6_LUNA_HIGH):
        raise SmokeFailure("luna_not_ready")
    provider = registry.require_configured(GPT6_LUNA_HIGH)
    # The client validates the served model, provider metadata, completion
    # status and JSON schema before returning this probe.
    return await provider.generate_danish_probe()


async def _run() -> dict:
    settings = Settings()
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(settings.llm_completion_timeout_seconds, connect=8.0)
    ) as client:
        reply = await check_luna(settings, client)
    return {
        "status": "passed",
        "narrator": GPT6_LUNA_HIGH,
        "language": reply.language,
        "reply_characters": len(reply.reply),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Allow one live model request")
    args = parser.parse_args()
    if not args.live:
        parser.error("--live is required to contact the configured gateway")
    try:
        result = asyncio.run(_run())
    except SmokeFailure as exc:
        print(json.dumps({"status": "failed", "code": str(exc)}))
        return 1
    except httpx.HTTPStatusError as exc:
        print(json.dumps({"status": "failed", "code": "http_error",
                          "http_status": exc.response.status_code}))
        return 1
    except Exception as exc:
        # Provider errors can contain prompts, URLs or response bodies.
        print(json.dumps({"status": "failed", "code": type(exc).__name__}))
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
