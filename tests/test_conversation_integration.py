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


def test_cli_modern_chat_uses_configured_provider_and_closes(monkeypatch, capsys) -> None:
    from test_chat_providers import _completion

    from deskbuddy import cli, conversation

    client = FakeClient(_completion("explicit modern reply"))
    factory = FakeFactory(client)
    create = conversation.create_conversation
    monkeypatch.setattr(
        cli,
        "load_settings",
        lambda **kwargs: Settings(
            model_provider="local", local_model_id="fixture", local_model_api_key="local-key"
        ),
    )
    monkeypatch.setattr(
        conversation,
        "create_conversation",
        lambda settings: create(settings, client_factory=factory),
    )
    assert cli.main(["--chat", "hi"]) == 0
    assert capsys.readouterr().out == "explicit modern reply\n"
    assert client.close_count == 1
    assert factory.calls[0]["api_key"] == "local-key"
    assert client.calls[0]["model"] == "fixture"


async def test_modern_empty_reply_rejected_without_commit() -> None:
    from test_chat_providers import _completion

    client = FakeClient(_completion(""))
    core = create_conversation(
        Settings(model_provider="local", local_model_id="fixture"),
        client_factory=FakeFactory(client),
    )
    try:
        with pytest.raises(ProviderError) as error:
            await core.process_turn(TurnInput("hi"))
        assert error.value.kind == "empty_response"
        assert core.state.committed_turns == 0
        assert not core.state.history
    finally:
        await core.aclose()


@pytest.mark.parametrize("provider", ["local", "openai"])
async def test_ambient_sdk_headers_are_rejected_without_loading_sdk(provider, monkeypatch) -> None:
    from deskbuddy.providers import openai_compatible

    value = "Authorization: Bearer private-credential\nX-Private: private-data"
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", value)
    monkeypatch.setattr(
        openai_compatible, "import_module", lambda name: pytest.fail("SDK import not permitted")
    )
    settings = load_settings(
        environ={
            "DESKBUDDY_MODEL_PROVIDER": provider,
            "DESKBUDDY_LOCAL_MODEL_ID": "fake",
            "OPENAI_API_KEY": "synthetic-cloud",
        }
    )
    core = create_conversation(settings)
    try:
        assert not (await core.health()).available
        with pytest.raises(ProviderError) as error:
            await core.process_turn(TurnInput("hello"))
        assert error.value.kind == "configuration"
        assert "OPENAI_CUSTOM_HEADERS" in str(error.value)
        assert "private" not in str(error.value)
        assert core.state.committed_turns == 0
    finally:
        await core.aclose()
