"""Opt-in actual locked SDK smoke, with a socket audit guard and MockTransport.

Run from source checkout after cloud-extra installation:
    uv run --no-sync python tests/sdk_mock_probe.py
Gate 1 deliberately blocks optional SDK imports, so this is a separate zero-I/O probe.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import openai

from deskbuddy.cloud import LegacyCloudClient
from deskbuddy.conversation import create_conversation
from deskbuddy.core.types import ProviderError, TurnInput
from deskbuddy.providers import openai_compatible
from deskbuddy.settings import SettingsError, load_settings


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


async def exercise(
    provider: str, expected_url: str, expected_key: str, *, reject_headers=False
) -> None:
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
            if reject_headers:
                try:
                    await core.process_turn(TurnInput("hi"))
                except ProviderError as error:
                    assert error.kind == "configuration"
                    assert "OPENAI_CUSTOM_HEADERS" in str(error)
                    assert "synthetic-ambient" not in str(error)
                else:
                    raise AssertionError("ambient headers were not rejected")
                assert core.state.committed_turns == 0
                assert not calls
                assert not (await core.health()).available
            else:
                result = await core.process_turn(TurnInput("hi"))
                assert result.response.text == "offline reply"
                assert core.state.committed_turns == 1
                assert len(calls) == 1
                sent = json.loads(calls[0].content)
                if provider == "openai":
                    assert sent["max_completion_tokens"] == 256
                else:
                    assert "max_completion_tokens" not in sent and "max_tokens" not in sent
        finally:
            await core.aclose()
    finally:
        openai_compatible.import_module = original


def exercise_sync(*, reject_headers=False) -> None:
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
        adapter = LegacyCloudClient(settings("openai"))
        if reject_headers:
            for operation, kwargs in (
                (
                    adapter.chat_create,
                    {"model": "fixture-model", "messages": [{"role": "user", "content": "hi"}]},
                ),
                (adapter.completion_create, {"model": "fixture-model", "prompt": "hi"}),
            ):
                try:
                    operation(**kwargs)
                except SettingsError as error:
                    assert "OPENAI_CUSTOM_HEADERS" in str(error)
                    assert "synthetic-ambient" not in str(error)
                else:
                    raise AssertionError("ambient sync headers were not rejected")
            assert not calls
        else:
            response = adapter.chat_create(
                model="fixture-model", messages=[{"role": "user", "content": "hi"}]
            )
            assert response["choices"][0]["message"]["content"] == "offline reply"
            assert len(calls) == 1
    finally:
        cloud.import_module = original


async def main() -> None:
    local = ("local", "http://127.0.0.1:11434/v1/chat/completions", "deskbuddy-local-no-key")
    cloud = ("openai", "https://api.openai.com/v1/chat/completions", "synthetic-cloud")
    with patch.dict(os.environ, {"OPENAI_CUSTOM_HEADERS": ""}):
        await exercise(*local)
        await exercise(*cloud)
        exercise_sync()
    # Test both credential override and unrelated arbitrary header leakage. The
    # test owns this synthetic environment; the production adapter never edits it.
    ambient = "Authorization: Bearer synthetic-ambient-cloud\nX-Private: synthetic-ambient-other"
    failures = []
    with patch.dict(os.environ, {"OPENAI_CUSTOM_HEADERS": ambient}):
        for provider in (local, cloud):
            try:
                await exercise(*provider, reject_headers=True)
            except Exception as error:
                failures.append(f"{provider[0]}: {type(error).__name__}")
        try:
            exercise_sync(reject_headers=True)
        except Exception as error:
            failures.append(f"sync: {type(error).__name__}")
        assert os.environ["OPENAI_CUSTOM_HEADERS"] == ambient
    assert not failures, "ambient header isolation failures: " + ", ".join(failures)
    print(
        f"PASS: 3 actual SDK mock routes + 4 ambient-header rejections, openai={openai.__version__}; no network I/O"
    )


if __name__ == "__main__":
    asyncio.run(main())
