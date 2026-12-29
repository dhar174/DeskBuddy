"""Exercise production composition with actual provider adapter and fake SDK I/O."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from test_chat_providers import FakeClient, FakeFactory, FakeStream, _chunk

from deskbuddy.conversation import TranscriptReplyAdapter, create_conversation
from deskbuddy.core.types import ProviderError, TurnInput
from deskbuddy.settings import Settings, SettingsError, load_settings


async def test_integrated_stream_failure_then_success_and_close() -> None:
    settings = load_settings(
        environ={
            "DESKBUDDY_MODEL_PROVIDER": "local",
            "DESKBUDDY_LOCAL_MODEL_ID": "fixture",
            "OPENAI_API_KEY": "synthetic-cloud-not-used",
        }
    )
    bad = FakeStream([_chunk("partial"), ConnectionError("private")])
    client = FakeClient(bad)
    factory = FakeFactory(client)
    poll = AsyncMock(side_effect=["bad", "good"])
    send = AsyncMock()
    bridge = TranscriptReplyAdapter(poll, send, stream=True)
    core = create_conversation(settings, client_factory=factory, transport=bridge)
    assert factory.calls == []
    with pytest.raises(ProviderError) as error:
        await core.poll_once()
    assert error.value.kind == "connection"
    assert core.state.committed_turns == 0
    assert not core.state.history
    assert bad.closed == 1
    send.assert_not_awaited()
    good = FakeStream([_chunk("hello"), _chunk(" world", finish="stop")])
    client.response = good
    result = await core.poll_once()
    assert result is not None
    assert result.transport_delivery == "delivered"
    assert result.speech_delivery == "not_requested"
    assert [m.content for m in core.state.history] == ["good", "hello world"]
    assert core.state.committed_turns == 1
    send.assert_awaited_once_with("hello world")
    assert poll.await_count == 2
    assert good.closed == 1
    assert len(factory.calls) == 1
    assert factory.calls[0]["api_key"] == "deskbuddy-local-no-key"
    assert factory.calls[0]["base_url"] == "http://127.0.0.1:11434/v1"
    await core.aclose()
    await core.aclose()
    assert client.close_count == 1
    with pytest.raises(ProviderError, match="closed"):
        await core.process_turn(TurnInput("after close"))


def test_provider_selection_is_explicit() -> None:
    with pytest.raises(SettingsError, match="MODEL_PROVIDER"):
        create_conversation(Settings())
    with pytest.raises(SettingsError, match="LOCAL_MODEL_ID"):
        create_conversation(Settings(model_provider="local"))
