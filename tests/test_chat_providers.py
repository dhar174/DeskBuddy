"""Offline contracts for the pluggable AsyncOpenAI-compatible adapters."""

from __future__ import annotations

import asyncio
import importlib
from collections.abc import AsyncIterator
from contextlib import aclosing
from types import SimpleNamespace
from typing import Any

import pytest

from deskbuddy.core.protocols import ChatModel
from deskbuddy.core.types import (
    ChatDelta,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    GenerationOptions,
    ProviderError,
)
from deskbuddy.providers import CloudOpenAI, LocalOpenAICompatible
from deskbuddy.providers import openai_compatible as adapters

_FAKE_SECRET = "synthetic-not-a-real-key"
_REQUEST = ChatRequest(
    (ChatMessage("system", "  Keep exact words. "), ChatMessage("user", "User: Explain this."))
)


class StatusFailure(Exception):
    def __init__(self, status: int) -> None:
        super().__init__(f"private prompt and {_FAKE_SECRET}")
        self.status_code = status


class FakeStream:
    def __init__(self, chunks: list[Any], *, block_at: int | None = None) -> None:
        self.chunks = chunks
        self.block_at = block_at
        self.index = 0
        self.waiting = asyncio.Event()
        self.release = asyncio.Event()
        self.closed = 0

    def __aiter__(self) -> AsyncIterator[Any]:
        return self

    async def __anext__(self) -> Any:
        if self.block_at == self.index and not self.release.is_set():
            self.waiting.set()
            await self.release.wait()
        if self.index == len(self.chunks):
            raise StopAsyncIteration
        value = self.chunks[self.index]
        self.index += 1
        if isinstance(value, Exception):
            raise value
        return value

    async def close(self) -> None:
        self.closed += 1


class FakeClient:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []
        self.close_count = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        self.waiting = asyncio.Event()
        self.release = asyncio.Event()
        self.block = False

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.block:
            self.waiting.set()
            await self.release.wait()
        if isinstance(self.response, Exception):
            raise self.response
        return self.response

    async def close(self) -> None:
        self.close_count += 1


class FakeFactory:
    def __init__(self, client: FakeClient) -> None:
        self.client = client
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> FakeClient:
        self.calls.append(kwargs)
        return self.client


def _completion(content: Any = " A reply. ", **kwargs: Any) -> Any:
    return SimpleNamespace(
        model="returned-model",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(role="assistant", content=content),
                finish_reason="stop",
            )
        ],
        **kwargs,
    )


def _chunk(
    content: Any = None,
    *,
    finish: str | None = None,
    model: str = "returned-model",
    **fields: Any,
) -> Any:
    return SimpleNamespace(
        model=model,
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(content=content, **fields),
                finish_reason=finish,
            )
        ],
    )


async def test_local_no_environment_key_or_sdk_import_and_parameter_mapping(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", _FAKE_SECRET)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://should-not-be-used.example/v1")
    client = FakeClient(_completion("User: literal marker inside reply "))
    factory = FakeFactory(client)
    provider: ChatModel = LocalOpenAICompatible(
        model="my-local-model",
        endpoint="http://127.0.0.1:8080/",
        client_factory=factory,
        timeout=12,
    )
    assert factory.calls == []
    status = await provider.health()
    assert status.available and "not probed" in status.detail
    assert factory.calls == []
    request = ChatRequest(
        _REQUEST.messages,
        GenerationOptions(
            max_output_tokens=42,
            temperature=0,
            top_p=0.75,
            stop=("end", "\nStop"),
            timeout=2,
        ),
    )
    reply = await provider.complete(request)
    assert reply == ChatResponse(
        "User: literal marker inside reply ", "local-openai-compatible", "returned-model"
    )
    assert factory.calls == [
        {
            "api_key": "deskbuddy-local-no-key",
            "base_url": "http://127.0.0.1:8080/v1",
            "timeout": 12.0,
            "max_retries": 0,
        }
    ]
    assert client.calls == [
        {
            "model": "my-local-model",
            "messages": [
                {"role": "system", "content": "  Keep exact words. "},
                {"role": "user", "content": "User: Explain this."},
            ],
            "stream": False,
            "timeout": 2,
            "max_tokens": 42,
            "temperature": 0,
            "top_p": 0.75,
            "stop": ["end", "\nStop"],
        }
    ]
    assert _FAKE_SECRET not in repr(factory.calls)
    await provider.complete(_REQUEST)
    assert len(factory.calls) == 1
    assert client.calls[-1]["timeout"] == 12
    assert not ({"max_tokens", "temperature", "top_p", "stop"} & client.calls[-1].keys())
    await provider.aclose()
    await provider.aclose()
    assert client.close_count == 1
    assert not (await provider.health()).available
    with pytest.raises(ProviderError) as exc:
        await provider.complete(_REQUEST)
    assert exc.value.kind == "closed"
    assert len(client.calls) == 2


@pytest.mark.parametrize(
    ("endpoint", "expected"),
    [
        ("http://127.0.0.1:8080/v1", "http://127.0.0.1:8080/v1"),
        ("https://localhost:443/v1/", "https://localhost:443/v1"),
        ("https://inference.example/tenant", "https://inference.example/tenant/v1"),
        ("http://[::1]:8080", "http://[::1]:8080/v1"),
    ],
)
async def test_local_endpoint_normalization_and_explicit_local_key(endpoint, expected):
    factory = FakeFactory(FakeClient(_completion()))
    adapter = LocalOpenAICompatible(
        model="demo", endpoint=endpoint, api_key="explicit-local-test-key", client_factory=factory
    )
    await adapter.complete(_REQUEST)
    assert factory.calls[0]["base_url"] == expected
    assert factory.calls[0]["api_key"] == "explicit-local-test-key"
    await adapter.aclose()


@pytest.mark.parametrize(
    "endpoint",
    [
        "",
        "ftp://example.com/",
        "https://",
        "http://user:password@localhost:123",
        "http://example.com/v1?secret=key",
        "https://example.com/v1#fragment",
        "http://localhost:bad",
        "http://localhost:99999",
        "http://bad host/",
        "http://localhost/v1/chat/completions",
        "http://localhost/v1/models",
        "http://localhost/foo/../v1",
        "http://localhost/%2e%2e/v1",
        "http://localhost\\fake",
        "http://localhost:123\n",
    ],
)
def test_local_rejects_ambiguous_or_credential_bearing_endpoints(endpoint):
    factory = FakeFactory(FakeClient(_completion()))
    with pytest.raises(ProviderError) as exc:
        LocalOpenAICompatible(model="demo", endpoint=endpoint, client_factory=factory)
    assert exc.value.kind == "configuration"
    assert factory.calls == []
    assert "password@" not in str(exc.value)
    assert "secret=key" not in str(exc.value)


async def test_cloud_explicit_key_no_env_fallback_and_modern_parameter(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", _FAKE_SECRET)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://fake.example/v1")
    client = FakeClient(_completion())
    factory = FakeFactory(client)
    absent = CloudOpenAI(model="configured-model", client_factory=factory)
    status = await absent.health()
    assert not status.available and "explicitly supplied" in status.detail
    with pytest.raises(ProviderError) as exc:
        await absent.complete(_REQUEST)
    assert exc.value.kind == "configuration"
    assert _FAKE_SECRET not in str(exc.value)
    assert not factory.calls
    adapter = CloudOpenAI(
        model="configured-model", api_key="synthetic-explicit-key", client_factory=factory
    )
    reply = await adapter.complete(
        ChatRequest(_REQUEST.messages, GenerationOptions(max_output_tokens=7))
    )
    assert reply == ChatResponse(" A reply. ", "openai", "returned-model")
    assert factory.calls[0]["base_url"] == "https://api.openai.com/v1"
    assert factory.calls[0]["api_key"] == "synthetic-explicit-key"
    assert factory.calls[0]["max_retries"] == 0
    assert client.calls[0]["max_completion_tokens"] == 7
    assert "max_tokens" not in client.calls[0]
    await adapter.aclose()


async def test_async_factory_is_lazy_and_missing_sdk_is_actionable(monkeypatch):
    factory_calls: list[dict[str, Any]] = []

    async def factory(**kwargs: Any) -> FakeClient:
        factory_calls.append(kwargs)
        return FakeClient(_completion())

    monkeypatch.setattr(adapters, "_sdk_available", lambda: False)
    missing = LocalOpenAICompatible(model="local")
    assert not (await missing.health()).available
    with pytest.raises(ProviderError, match="modern OpenAI SDK") as exc:
        await missing.complete(_REQUEST)
    assert exc.value.kind == "configuration"
    injected = LocalOpenAICompatible(model="local", client_factory=factory)
    assert (await injected.health()).available
    assert not factory_calls
    await injected.complete(_REQUEST)
    assert len(factory_calls) == 1
    await injected.aclose()


async def test_default_factory_explicit_sdk_transport_without_network(monkeypatch):
    calls = {"sdk": [], "http": []}

    class MockHttp:
        def __init__(self, **kwargs):
            calls["http"].append(kwargs)

        async def aclose(self):
            pass

    class MockSDK(FakeClient):
        def __init__(self, **kwargs):
            calls["sdk"].append(kwargs)
            super().__init__(_completion())

    def fake_import(name):
        if name == "openai":
            return SimpleNamespace(AsyncOpenAI=MockSDK)
        if name == "httpx":
            return SimpleNamespace(AsyncClient=MockHttp)
        raise AssertionError("unexpected import")

    monkeypatch.setattr(adapters, "_sdk_available", lambda: True)
    monkeypatch.setattr(adapters, "import_module", fake_import)
    monkeypatch.setenv("OPENAI_API_KEY", _FAKE_SECRET)
    monkeypatch.setenv("OPENAI_ORG_ID", "not-for-local")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "not-for-local")
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.example:123")
    adapter = LocalOpenAICompatible(model="explicit")
    assert calls == {"sdk": [], "http": []}
    await adapter.complete(_REQUEST)
    assert calls["http"] == [{"trust_env": False, "follow_redirects": False}]
    sdk = calls["sdk"][0]
    assert sdk["organization"] == "" and sdk["project"] == ""
    assert sdk["api_key"] == "deskbuddy-local-no-key"
    assert sdk["base_url"] == "http://127.0.0.1:8080/v1"
    assert sdk["max_retries"] == 0
    await adapter.aclose()


@pytest.mark.parametrize(
    ("failure", "kind"),
    [
        (StatusFailure(401), "authentication"),
        (StatusFailure(403), "authentication"),
        (StatusFailure(404), "unavailable"),
        (StatusFailure(429), "rate_limit"),
        (StatusFailure(500), "unavailable"),
        (StatusFailure(422), "request"),
        (ConnectionError(_FAKE_SECRET), "connection"),
        (TimeoutError(_FAKE_SECRET), "timeout"),
        (RuntimeError(_FAKE_SECRET), "provider"),
        (ProviderError("vendor", _FAKE_SECRET), "provider"),
    ],
)
async def test_errors_are_typed_redacted_and_single_attempt(failure, kind):
    client = FakeClient(failure)
    adapter = LocalOpenAICompatible(model="demo", client_factory=FakeFactory(client))
    with pytest.raises(ProviderError) as exc:
        await adapter.complete(_REQUEST)
    assert exc.value.kind == kind
    assert _FAKE_SECRET not in str(exc.value)
    assert exc.value.__context__ is None
    assert exc.value.__cause__ is None
    assert len(client.calls) == 1
    client.response = _completion()
    assert (await adapter.complete(_REQUEST)).text == " A reply. "
    assert len(client.calls) == 2
    await adapter.aclose()


@pytest.mark.parametrize(
    ("response", "kind"),
    [
        ({}, "invalid_response"),
        ({"choices": []}, "invalid_response"),
        ({"choices": [{"message": {"content": 3}}]}, "invalid_response"),
        ({"choices": [{"message": {"content": None}}]}, "invalid_response"),
        ({"choices": [{"message": {"content": " "}}]}, "empty_response"),
        ({"choices": [{"message": {"content": "x", "role": "user"}}]}, "invalid_response"),
        (
            {"choices": [{"message": {"content": "x", "tool_calls": ["something"]}}]},
            "unsupported_response",
        ),
        (
            {"choices": [{"message": {"content": "x"}, "finish_reason": "content_filter"}]},
            "unsupported_response",
        ),
        ({"model": [], "choices": [{"message": {"content": "x"}}]}, "invalid_response"),
    ],
)
async def test_complete_rejects_malformed_empty_and_nontext(response, kind):
    adapter = LocalOpenAICompatible(model="demo", client_factory=FakeFactory(FakeClient(response)))
    with pytest.raises(ProviderError) as exc:
        await adapter.complete(_REQUEST)
    assert exc.value.kind == kind
    await adapter.aclose()


async def test_complete_timeout_and_cancellation_then_recovery():
    client = FakeClient(_completion())
    adapter = LocalOpenAICompatible(model="demo", timeout=1, client_factory=FakeFactory(client))
    client.block = True
    with pytest.raises(ProviderError) as exc:
        await adapter.complete(ChatRequest(_REQUEST.messages, GenerationOptions(timeout=0.02)))
    assert exc.value.kind == "timeout"
    client.waiting.clear()
    task = asyncio.create_task(adapter.complete(_REQUEST))
    await asyncio.wait_for(client.waiting.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    client.block = False
    assert (await adapter.complete(_REQUEST)).text == " A reply. "
    await adapter.aclose()


async def test_stream_text_order_finish_usage_and_exact_model_metadata():
    upstream = FakeStream(
        [
            _chunk(role="assistant"),
            _chunk(" User:"),
            _chunk(" literal "),
            _chunk("label"),
            _chunk(finish="stop"),
            SimpleNamespace(choices=[], usage=SimpleNamespace(total_tokens=3)),
        ]
    )
    client = FakeClient(upstream)
    provider = CloudOpenAI(
        model="requested", api_key="explicit-test-key", client_factory=FakeFactory(client)
    )
    assert [delta async for delta in provider.stream(_REQUEST)] == [
        ChatDelta(" User:", "openai", "returned-model"),
        ChatDelta(" literal ", "openai", "returned-model"),
        ChatDelta("label", "openai", "returned-model"),
    ]
    assert upstream.closed == 1 and client.calls[0]["stream"] is True
    await provider.aclose()


@pytest.mark.parametrize(
    ("chunks", "kind"),
    [
        ([_chunk("partial")], "incomplete_stream"),
        ([_chunk("partial"), ConnectionError(_FAKE_SECRET)], "connection"),
        ([_chunk(finish="stop")], "empty_response"),
        ([_chunk(" "), _chunk(finish="stop")], "empty_response"),
        ([_chunk("text"), _chunk(finish="tool_calls")], "unsupported_response"),
        ([_chunk("text"), _chunk("x", model="other")], "invalid_response"),
        ([_chunk("text"), _chunk(finish="stop"), _chunk("extra")], "invalid_response"),
        ([_chunk("text"), {"choices": []}], "invalid_response"),
        ([_chunk("text"), _chunk(17)], "invalid_response"),
        ([_chunk("text"), {"choices": [dict(finish_reason="stop")]}], "invalid_response"),
    ],
)
async def test_stream_failure_is_not_success_and_closes(chunks, kind):
    upstream = FakeStream(chunks)
    provider = LocalOpenAICompatible(model="demo", client_factory=FakeFactory(FakeClient(upstream)))
    with pytest.raises(ProviderError) as exc:
        async for _ in provider.stream(_REQUEST):
            pass
    assert exc.value.kind == kind
    assert upstream.closed == 1
    assert _FAKE_SECRET not in str(exc.value)
    await provider.aclose()


async def test_stream_early_close_and_cancellation_cleanup():
    upstream = FakeStream([_chunk("one"), _chunk("two"), _chunk(finish="stop")])
    client = FakeClient(upstream)
    provider = LocalOpenAICompatible(model="demo", client_factory=FakeFactory(client))
    async with aclosing(provider.stream(_REQUEST)) as stream:
        assert (await anext(stream)).text == "one"
    assert upstream.closed == 1
    blocked = FakeStream([_chunk("one"), _chunk(finish="stop")], block_at=1)
    client.response = blocked

    async def consume():
        return [delta async for delta in provider.stream(_REQUEST)]

    task = asyncio.create_task(consume())
    await asyncio.wait_for(blocked.waiting.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert blocked.closed == 1
    client.response = FakeStream([_chunk("recovered", finish="length")])
    assert [d.text async for d in provider.stream(_REQUEST)] == ["recovered"]
    await provider.aclose()


async def test_stream_absolute_timeout_includes_time_between_chunks():
    upstream = FakeStream([_chunk("one"), _chunk("two", finish="stop")])
    provider = LocalOpenAICompatible(
        model="local", client_factory=FakeFactory(FakeClient(upstream))
    )
    request = ChatRequest(_REQUEST.messages, GenerationOptions(timeout=0.025))
    async with aclosing(provider.stream(request)) as stream:
        assert (await anext(stream)).text == "one"
        # The adapter's deadline is a whole generation, not renewed per token.
        await asyncio.sleep(0.05)
        with pytest.raises(ProviderError) as exc:
            await anext(stream)
    assert exc.value.kind == "timeout"
    assert upstream.closed == 1
    await provider.aclose()


def test_provider_import_does_not_load_sdk_or_model_weights(monkeypatch):
    attempted: list[str] = []
    original_import = importlib.import_module

    def reject_heavy(name, *args, **kwargs):
        if name in {"openai", "httpx", "torch", "transformers", "deepspeed", "BotCortex"}:
            attempted.append(name)
            raise AssertionError("import not allowed at provider import")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", reject_heavy)
    importlib.reload(adapters)
    assert attempted == []


async def test_late_stream_acquired_despite_cancel_is_closed_not_delivered():
    upstream = FakeStream([_chunk("late reply", finish="stop")])

    class LateClient(FakeClient):
        async def create(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                # Some compatible transports suppress timeout cancellation.
                # The adapter must still reject and release the late stream.
                return self.response

    client = LateClient(upstream)
    provider = LocalOpenAICompatible(model="local", client_factory=FakeFactory(client))
    request = ChatRequest(_REQUEST.messages, GenerationOptions(timeout=0.025))
    with pytest.raises(ProviderError) as exc:
        async for _item in provider.stream(request):
            raise AssertionError("late stream text must not be delivered")
    assert exc.value.kind == "timeout"
    assert upstream.closed == 1
    assert len(client.calls) == 1
    await provider.aclose()
