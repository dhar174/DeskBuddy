"""Output cap is applied at the outbound cloud request, not after generation."""

from __future__ import annotations

import pytest
from test_chat_providers import FakeClient, FakeFactory, FakeStream, _chunk, _completion

from deskbuddy.conversation import create_conversation
from deskbuddy.core.types import GenerationOptions, ProviderError, TurnInput
from deskbuddy.providers import CloudOpenAI
from deskbuddy.settings import Settings, SettingsError, load_settings


@pytest.mark.parametrize("requested,expected", [(None, 32), (8, 8), (32, 32), (99, 32)])
@pytest.mark.parametrize("stream", [False, True])
async def test_cloud_configured_cap_is_applied(requested, expected, stream):
    settings = load_settings(
        environ={
            "DESKBUDDY_MODEL_PROVIDER": "openai",
            "OPENAI_API_KEY": "synthetic",
            "DESKBUDDY_OPENAI_MAX_OUTPUT_TOKENS": "32",
        }
    )
    response = FakeStream([_chunk("fixed"), _chunk(finish="stop")]) if stream else _completion()
    client = FakeClient(response)
    core = create_conversation(settings, client_factory=FakeFactory(client))
    try:
        await core.process_turn(
            TurnInput(
                "fixture only",
                options=GenerationOptions(max_output_tokens=requested),
                stream=stream,
            )
        )
        assert len(client.calls) == 1
        assert client.calls[0]["max_completion_tokens"] == expected
        assert "max_tokens" not in client.calls[0]
    finally:
        await core.aclose()


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "true"])
def test_invalid_configured_cap_rejected(value):
    with pytest.raises(SettingsError, match="openai_max_output_tokens"):
        load_settings(environ={"DESKBUDDY_OPENAI_MAX_OUTPUT_TOKENS": value})


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_direct_cloud_cap_rejected(value):
    with pytest.raises(ProviderError, match="positive integer"):
        CloudOpenAI(model="fake", api_key="synthetic", max_output_tokens=value)


async def test_cloud_cap_does_not_change_local_defaults():
    client = FakeClient(_completion())
    core = create_conversation(
        Settings(model_provider="local", local_model_id="fake", openai_max_output_tokens=1),
        client_factory=FakeFactory(client),
    )
    try:
        await core.process_turn(
            TurnInput("fixture", options=GenerationOptions(max_output_tokens=99))
        )
        assert client.calls[0]["max_tokens"] == 99
        assert "max_completion_tokens" not in client.calls[0]
    finally:
        await core.aclose()
