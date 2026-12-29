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
import tempfile
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import openai

from deskbuddy.cloud import LegacyCloudClient
from deskbuddy.conversation import create_conversation
from deskbuddy.core.types import ProviderError, TurnInput
from deskbuddy.providers import openai_compatible
from deskbuddy.providers.cloud_budget import BudgetPolicy, CloudBudget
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


async def exercise_guarded(stream: bool) -> None:
    """Actual SDK serialization and SSE decoding under exclusive socket guard."""
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        ledger = directory / "openai-budget.sqlite3"
        CloudBudget.initialize(ledger, existing_month_spend_micros=0)
        policy_file = directory / "policy.json"
        policy = BudgetPolicy(
            "fixture-model",
            "synthetic",
            (datetime.now(timezone.utc) + timedelta(days=1)).isoformat(),
            10_000_000,
            20_000_000,
            100,
            2000,
        )
        policy_file.write_text(json.dumps(asdict(policy)), encoding="utf-8")
        configured = settings("openai").model_copy(
            update={
                "data_dir": directory,
                "openai_budget_policy_file": policy_file,
                "openai_budget_enabled": True,
                "openai_max_output_tokens": 10,
            }
        )
        calls = []
        usage = {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
        base = {"id": "fixture", "created": 1, "model": "fixture-model"}

        def respond(request):
            calls.append(request)
            assert str(request.url) == "https://api.openai.com/v1/chat/completions"
            payload = json.loads(request.content)
            assert payload["max_completion_tokens"] == 10
            assert payload["service_tier"] == "default" and payload["n"] == 1
            if not stream:
                return httpx.Response(
                    200,
                    json={
                        **base,
                        "object": "chat.completion",
                        "usage": usage,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "fixture reply"},
                                "finish_reason": "stop",
                            }
                        ],
                    },
                )
            assert payload["stream_options"] == {"include_usage": True}
            events = [
                {
                    **base,
                    "object": "chat.completion.chunk",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": "fixture reply"},
                            "finish_reason": None,
                        }
                    ],
                    "usage": None,
                },
                {
                    **base,
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": None,
                },
                {**base, "object": "chat.completion.chunk", "choices": [], "usage": usage},
            ]
            body = (
                "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
            )
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text=body)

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
            core = create_conversation(configured)
            try:
                result = await core.process_turn(TurnInput("synthetic fixture", stream=stream))
                assert result.response.text == "fixture reply"
                assert core.state.committed_turns == 1 and len(calls) == 1
                import sqlite3

                with sqlite3.connect(ledger) as db:
                    assert db.execute(
                        "SELECT reserved, actual, input_tokens, output_tokens FROM attempts WHERE id!='opening'"
                    ).fetchone() == (1200, 90, 5, 2)
            finally:
                await core.aclose()
        finally:
            openai_compatible.import_module = original


async def main() -> None:
    local = ("local", "http://127.0.0.1:11434/v1/chat/completions", "deskbuddy-local-no-key")
    cloud = ("openai", "https://api.openai.com/v1/chat/completions", "synthetic-cloud")
    with patch.dict(os.environ, {"OPENAI_CUSTOM_HEADERS": ""}):
        await exercise(*local)
        await exercise(*cloud)
        exercise_sync()
        await exercise_guarded(False)
        await exercise_guarded(True)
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
        f"PASS: 3 actual SDK mock routes + 2 guarded billing routes + 4 ambient-header rejections, openai={openai.__version__}; no network I/O"
    )


if __name__ == "__main__":
    asyncio.run(main())
