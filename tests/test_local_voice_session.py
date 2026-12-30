import asyncio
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


@pytest.mark.parametrize("phase", ["capture", "synthesis", "playback"])
async def test_swallowed_owner_cancellation_retires_without_downstream_action(tmp_path, phase):
    cap = Capture()
    speech = Provider(tmp_path)
    play = Playback()
    entered = asyncio.Event()
    if phase == "capture":
        original = cap.capture
    elif phase == "synthesis":
        original = speech.synthesize
    else:
        original = play.play

    async def suppress_cancel(*args):
        entered.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            # Even deliberate child uncancel cannot clear the owner's count.
            task = asyncio.current_task()
            assert task is not None
            task.uncancel()
        return await original(*args)

    if phase == "capture":
        cap.capture = suppress_cancel
    elif phase == "synthesis":
        speech.synthesize = suppress_cancel
    else:
        play.play = suppress_cancel
    client = FakeClient(_completion("Synthetic answer."))
    session = LocalVoiceSession(
        settings=settings(),
        capture=cap,
        provider=speech,
        playback=play,
        client_factory=FakeFactory(client),
    )
    task = asyncio.create_task(session.run_once())
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    if phase == "capture":
        assert not client.calls and speech.worker.calls == 0 and play.calls == 0
    elif phase == "synthesis":
        assert len(client.calls) == 1 and speech.worker.calls == 1 and play.calls == 0
    else:
        assert play.calls == 1 and session.embodiment.receipt is None
    with pytest.raises(SpeechError):
        await session.run_once()
    await session.aclose()


async def test_capture_deadline_swallowed_still_refuses_generation(tmp_path, monkeypatch):
    import deskbuddy.local_voice_session as voice

    monkeypatch.setattr(voice, "CAPTURE_TIMEOUT", 0.01)
    cap = Capture()
    speech = Provider(tmp_path)
    play = Playback()
    client = FakeClient(_completion("Synthetic answer."))
    original = cap.capture

    async def late_capture():
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            return await original()

    cap.capture = late_capture
    session = LocalVoiceSession(
        settings=settings(),
        capture=cap,
        provider=speech,
        playback=play,
        client_factory=FakeFactory(client),
    )
    with pytest.raises(TimeoutError):
        await session.run_once()
    assert not client.calls and speech.worker.calls == 0 and play.calls == 0
    with pytest.raises(SpeechError):
        await session.run_once()
    await session.aclose()


@pytest.mark.parametrize("phase", ["synthesis", "playback"])
async def test_delivery_deadline_swallowed_is_unknown_and_retires(tmp_path, monkeypatch, phase):
    import deskbuddy.local_voice_session as voice

    cap = Capture()
    speech = Provider(tmp_path)
    play = Playback()
    if phase == "synthesis":
        monkeypatch.setattr(voice, "SYNTHESIS_TIMEOUT", 0.01)
        original = speech.synthesize
    else:
        monkeypatch.setattr(voice, "PLAYBACK_TIMEOUT", 0.01)
        original = play.play

    async def late(*args):
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            return await original(*args)

    if phase == "synthesis":
        speech.synthesize = late
    else:
        play.play = late
    session = LocalVoiceSession(
        settings=settings(),
        capture=cap,
        provider=speech,
        playback=play,
        client_factory=FakeFactory(FakeClient(_completion("Synthetic answer."))),
    )
    result = await session.run_once()
    assert result["speech_delivery"] == "unknown" and result["committed_turns"] == 1
    assert session.embodiment.receipt is None
    if phase == "synthesis":
        assert play.calls == 0
    with pytest.raises(SpeechError):
        await session.run_once()
    await session.aclose()
