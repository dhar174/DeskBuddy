"""Opt-in actual locked SDK smoke, with a socket audit guard and MockTransport.

Run from source checkout after cloud-extra installation:
    uv run --no-sync python tests/sdk_mock_probe.py
Gate 1 deliberately blocks optional SDK imports, so this is a separate zero-I/O probe.
"""

from __future__ import annotations

import asyncio
import json
import sys
from types import SimpleNamespace

import httpx
import openai

from deskbuddy.cloud import LegacyCloudClient
from deskbuddy.conversation import create_conversation
from deskbuddy.core.types import TurnInput
from deskbuddy.providers import openai_compatible
from deskbuddy.settings import load_settings


def reject_network(event: str, args: tuple) -> None:
    if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
        raise AssertionError("unexpected network I/O in SDK mock probe")


sys.addaudithook(reject_network)


def settings(provider: str):
    return load_settings(
        environ={
            "DESKBUDDY_MODEL_PROVIDER": provider,
            "DESKBUDDY_LOCAL_MODEL_ID": "fixture-model",
            "DESKBUDDY_OPENAI_MODEL": "fixture-model",
            "OPENAI_API_KEY": "synthetic-cloud",
        }
    )


def mock_response(expected_url: str, expected_key: str):
    calls = []

    def respond(request):
        calls.append(request)
        assert str(request.url) == expected_url
        assert request.headers["authorization"] == f"Bearer {expected_key}"
        content = json.loads(request.content)
        assert content["model"] == "fixture-model"
        assert content["messages"][-1] == {"role": "user", "content": "hi"}
        return httpx.Response(
            200,
            json={
                "id": "fixture",
                "object": "chat.completion",
                "created": 1,
                "model": "fixture-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "offline reply"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    return calls, respond


async def exercise(provider: str, expected_url: str, expected_key: str) -> None:
    calls, respond = mock_response(expected_url, expected_key)

    def import_module(name):
        if name == "openai":
            return openai
        assert name == "httpx"
        return SimpleNamespace(
            AsyncClient=lambda **kwargs: httpx.AsyncClient(
                **kwargs, transport=httpx.MockTransport(respond)
            )
        )

    original = openai_compatible.import_module
    openai_compatible.import_module = import_module
    try:
        core = create_conversation(settings(provider))
        try:
            result = await core.process_turn(TurnInput("hi"))
            assert result.response.text == "offline reply"
            assert core.state.committed_turns == 1
            assert len(calls) == 1
        finally:
            await core.aclose()
    finally:
        openai_compatible.import_module = original


def exercise_sync() -> None:
    from deskbuddy import cloud

    calls, respond = mock_response("https://api.openai.com/v1/chat/completions", "synthetic-cloud")

    def import_module(name):
        if name == "openai":
            return openai
        assert name == "httpx"
        return SimpleNamespace(
            Client=lambda **kwargs: httpx.Client(**kwargs, transport=httpx.MockTransport(respond))
        )

    original = cloud.import_module
    cloud.import_module = import_module
    try:
        response = LegacyCloudClient(settings("openai")).chat_create(
            model="fixture-model", messages=[{"role": "user", "content": "hi"}]
        )
        assert response["choices"][0]["message"]["content"] == "offline reply"
        assert len(calls) == 1
    finally:
        cloud.import_module = original


async def main() -> None:
    await exercise("local", "http://127.0.0.1:11434/v1/chat/completions", "deskbuddy-local-no-key")
    await exercise("openai", "https://api.openai.com/v1/chat/completions", "synthetic-cloud")
    exercise_sync()
    print(f"PASS: 3 actual SDK mock routes, openai={openai.__version__}; no network I/O")


if __name__ == "__main__":
    asyncio.run(main())
