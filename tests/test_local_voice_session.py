import hashlib

import pytest
from test_aligned_speech import provider
from test_chat_providers import FakeClient, FakeFactory, _completion

from deskbuddy.aligned_speech import SpeechError
from deskbuddy.local_voice_session import CapturedUtterance, LocalVoiceSession, PlaybackResult
from deskbuddy.render_clock import map_sample
from deskbuddy.settings import Settings


class Capture:
    def __init__(self):
        self.calls = 0

    async def capture(self):
        self.calls += 1
        return CapturedUtterance("Synthetic test question", 44100 * 4, 44100)


class Provider:
    def __init__(self, tmp_path):
        self.inner, self.worker = provider(tmp_path)
        self.closed = 0

    async def synthesize(self, request):
        return await self.inner.synthesize(request)

    async def aclose(self):
        self.closed += 1


class Playback:
    def __init__(self, fail=False):
        self.calls = 0
        self.fail = fail

    async def play(self, envelope):
        self.calls += 1
        return PlaybackResult(
            envelope.source.request_id,
            hashlib.sha256(envelope.wav).hexdigest(),
            map_sample(envelope.samples, 48000),
            48000,
            True,
            not self.fail,
        )


def settings():
    return Settings(
        model_provider="local",
        local_model_endpoint="http://127.0.0.1:1234/v1",
        local_model_id="fixture",
    )


async def test_one_operator_turn_composes_no_raw_transcript(tmp_path):
    cap = Capture()
    speech = Provider(tmp_path)
    play = Playback()
    client = FakeClient(_completion("Synthetic short answer."))
    session = LocalVoiceSession(
        settings=settings(),
        capture=cap,
        provider=speech,
        playback=play,
        client_factory=FakeFactory(client),
    )
    result = await session.run_once()
    assert result["speech_delivery"] == "delivered" and result["committed_turns"] == 1
    assert "Synthetic" not in repr(result)
    assert result["audio_drained"] and not result["physical_acoustic_output_verified"]
    assert cap.calls == speech.worker.calls == play.calls == 1
    assert client.calls[0]["max_tokens"] == 32
    await session.aclose()
    assert speech.closed == 1 and client.close_count == 1


async def test_cleanup_uncertainty_refuses_repeat(tmp_path):
    cap = Capture()
    speech = Provider(tmp_path)
    play = Playback(fail=True)
    session = LocalVoiceSession(
        settings=settings(),
        capture=cap,
        provider=speech,
        playback=play,
        client_factory=FakeFactory(FakeClient(_completion("Synthetic answer."))),
    )
    result = await session.run_once()
    assert result["speech_delivery"] == "unknown" and result["committed_turns"] == 1
    with pytest.raises(SpeechError):
        await session.run_once()
    assert cap.calls == speech.worker.calls == play.calls == 1
    await session.aclose()
    assert speech.closed == 1


def test_voice_never_implicitly_uses_cloud_or_remote(tmp_path):
    with pytest.raises(SpeechError):
        LocalVoiceSession(
            settings=Settings(), capture=Capture(), provider=Provider(tmp_path), playback=Playback()
        )
    with pytest.raises(SpeechError):
        LocalVoiceSession(
            settings=Settings(
                model_provider="local",
                local_model_id="fixture",
                local_model_endpoint="http://192.0.2.1:1234/v1",
            ),
            capture=Capture(),
            provider=Provider(tmp_path),
            playback=Playback(),
        )


def test_capture_requires_sufficient_bounded_samples():
    with pytest.raises(SpeechError):
        CapturedUtterance("", 44100 * 4, 44100)
    with pytest.raises(SpeechError):
        CapturedUtterance("test", 100, 44100)
