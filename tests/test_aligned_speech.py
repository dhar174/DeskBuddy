from __future__ import annotations

import asyncio
import hashlib
import json
import struct
from pathlib import Path

import pytest

from deskbuddy.aligned_speech import (
    AlignedSpeechRehearsal,
    HistoricalMouthPose,
    HistoricalVisemeMap,
    SpeechError,
    SpeechRequest,
)
from deskbuddy.local_speech_worker import LocalBundleSpeechProvider, VoicePins

PINS = VoicePins(
    "fixture",
    (("model", "a" * 64),),
    ((0, "#", "nonlexical"), (1, "a", "phoneme"), (2, "b", "phoneme")),
)
REQUEST = SpeechRequest("a" * 32, "Hello.")
MAPPING = HistoricalVisemeMap((("a", HistoricalMouthPose(1, 2)), ("b", HistoricalMouthPose(3, 4))))


def digest(value):
    return hashlib.sha256(value).hexdigest()


def bundle(root: Path, request: SpeechRequest, mutate=None):
    samples = 768
    pcm = bytes(samples * 2)
    wav = (
        struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            36 + len(pcm),
            b"WAVE",
            b"fmt ",
            16,
            1,
            1,
            22050,
            44100,
            2,
            16,
            b"data",
            len(pcm),
        )
        + pcm
    )
    data = {
        "schema": "deskbuddy.larynx.offline.v1",
        "request_id": request.request_id,
        "text_sha256": digest(request.text.encode()),
        "voice": "fixture",
        "provenance": {"model": "a" * 64},
        "audio": {
            "filename": "speech.wav",
            "sample_rate": 22050,
            "channels": 1,
            "sample_bytes": 2,
            "samples": samples,
            "bytes": len(wav),
            "sha256": digest(wav),
        },
        "sentences": [
            {
                "index": 0,
                "text": "Hello.",
                "frames": 2,
                "start_sample": 0,
                "end_sample": 512,
                "tokens": [
                    {
                        "phoneme_id": 0,
                        "symbol": "#",
                        "kind": "nonlexical",
                        "frames": 1,
                        "start_sample": 0,
                        "end_sample": 256,
                    },
                    {
                        "phoneme_id": 1,
                        "symbol": "a",
                        "kind": "phoneme",
                        "frames": 1,
                        "start_sample": 256,
                        "end_sample": 512,
                    },
                ],
            },
            {
                "index": 1,
                "text": "End.",
                "frames": 1,
                "start_sample": 512,
                "end_sample": 768,
                "tokens": [
                    {
                        "phoneme_id": 2,
                        "symbol": "b",
                        "kind": "phoneme",
                        "frames": 1,
                        "start_sample": 512,
                        "end_sample": 768,
                    }
                ],
            },
        ],
    }
    if mutate:
        mutate(data)
    metadata = json.dumps(data).encode()
    marker = {
        "request_id": request.request_id,
        "response_sha256": digest(metadata),
        "wav_sha256": digest(wav),
        "load_s": 1,
        "generation_s": 1,
    }
    folder = root / request.request_id
    folder.mkdir()
    (folder / "response.json").write_bytes(metadata)
    (folder / "speech.wav").write_bytes(wav)
    (folder / "complete.json").write_text(json.dumps(marker))
    return json.dumps(
        {
            "request_id": request.request_id,
            "status": "ok",
            "samples": samples,
            "sentences": 2,
            "load_s": 1,
            "generation_s": 1,
        }
    ).encode()


class Worker:
    def __init__(self, root, mutate=None):
        self.root = root
        self.mutate = mutate
        self.calls = 0
        self.block = None
        self.entered = asyncio.Event()

    async def run(self, request):
        self.calls += 1
        self.entered.set()
        if self.block:
            await self.block.wait()
        return bundle(self.root, request, self.mutate)


def provider(tmp_path, worker=None, timeout=1):
    w = worker or Worker(tmp_path)
    return LocalBundleSpeechProvider(bundles=tmp_path, pins=PINS, invocation=w, timeout=timeout), w


async def test_native_two_sentence_bundle_and_no_replay(tmp_path):
    speech, w = provider(tmp_path)
    result = await speech.synthesize(REQUEST)
    assert result.samples == 768
    assert [
        (span.symbol, span.kind, span.start_sample, span.end_sample) for span in result.spans
    ] == [("#", "nonlexical", 0, 256), ("a", "phoneme", 256, 512), ("b", "phoneme", 512, 768)]
    with pytest.raises(SpeechError, match="already attempted"):
        await speech.synthesize(REQUEST)
    assert w.calls == 1


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(request_id="b" * 32),
        lambda d: d.update(text_sha256="a" * 64),
        lambda d: d.update(voice="other"),
        lambda d: d["audio"].update(filename="../outside.wav"),
        lambda d: d["audio"].update(samples=True),
        lambda d: d["audio"].update(sample_rate=22051),
        lambda d: d["sentences"][1].update(start_sample=510),
        lambda d: d["sentences"][0]["tokens"][0].update(kind="phoneme"),
        lambda d: d["sentences"][0]["tokens"][0].update(symbol="x"),
        lambda d: d["sentences"][0]["tokens"][0].update(end_sample=500),
        lambda d: d["sentences"][1].update(end_sample=800),
    ],
)
async def test_bad_bundle_quarantines(tmp_path, mutate):
    speech, w = provider(tmp_path, Worker(tmp_path, mutate))
    with pytest.raises(SpeechError):
        await speech.synthesize(REQUEST)
    with pytest.raises(SpeechError) as error:
        await speech.synthesize(SpeechRequest("b" * 32, "Again"))
    assert error.value.kind == "quarantined"
    assert w.calls == 1


async def test_busy_cancellation_quarantine(tmp_path):
    speech, worker = provider(tmp_path)
    worker.block = asyncio.Event()
    task = asyncio.create_task(speech.synthesize(REQUEST))
    await worker.entered.wait()
    with pytest.raises(SpeechError) as error:
        await speech.synthesize(SpeechRequest("b" * 32, "Other"))
    assert error.value.kind == "busy"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    with pytest.raises(SpeechError) as error:
        await speech.synthesize(SpeechRequest("c" * 32, "Later"))
    assert error.value.kind == "quarantined"
    assert worker.calls == 1


async def test_timeout_quarantine(tmp_path):
    speech, worker = provider(tmp_path, timeout=0.01)
    worker.block = asyncio.Event()
    with pytest.raises(SpeechError) as error:
        await speech.synthesize(REQUEST)
    assert error.value.kind == "timeout"
    with pytest.raises(SpeechError) as error:
        await speech.synthesize(SpeechRequest("b" * 32, "Other"))
    assert error.value.kind == "quarantined"


class Playback:
    def __init__(self):
        self.calls = []
        self.block = None
        self.late = False
        self.wait_entered = asyncio.Event()

    async def start(self, speech):
        self.calls.append("start")

    async def wait_until(self, sample):
        self.wait_entered.set()
        if self.block:
            await self.block.wait()
        self.calls.append(sample)
        return max(sample, 256) if self.late else sample

    async def stop(self):
        self.calls.append("stop")


class Sink:
    def __init__(self):
        self.events = []

    async def accept(self, frame, sample):
        span = frame.span
        self.events.append((span.symbol, span.kind, sample, frame.pose))

    async def rest(self):
        self.events.append("rest")


async def test_rehearsal_sample_clock_skip_late_and_rest(tmp_path):
    speech, _ = provider(tmp_path)
    clock, sink = Playback(), Sink()
    clock.late = True
    await AlignedSpeechRehearsal(speech, clock, sink, MAPPING).speak("Hello")
    assert sink.events == [
        ("a", "phoneme", 256, HistoricalMouthPose(1, 2)),
        ("b", "phoneme", 512, HistoricalMouthPose(3, 4)),
        "rest",
    ]
    assert clock.calls == ["start", 0, 256, 512, 768, "stop"]


async def test_rehearsal_cancel_stops_and_rests(tmp_path):
    speech, _ = provider(tmp_path)
    clock, sink = Playback(), Sink()
    clock.block = asyncio.Event()
    task = asyncio.create_task(AlignedSpeechRehearsal(speech, clock, sink, MAPPING).speak("Hello"))
    await clock.wait_entered.wait()
    assert clock.calls == ["start"]
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert clock.calls == ["start", "stop"]
    assert sink.events == ["rest"]


async def test_invalid_generation_never_starts_playback(tmp_path):
    speech, _ = provider(tmp_path, Worker(tmp_path, lambda d: d.update(voice="bad")))
    clock, sink = Playback(), Sink()
    with pytest.raises(SpeechError):
        await AlignedSpeechRehearsal(speech, clock, sink, MAPPING).speak("Hello")
    assert clock.calls == []
    assert sink.events == []


async def test_unmapped_is_explicit_historical_fallback_only(tmp_path):
    speech, _ = provider(tmp_path)
    result = await speech.synthesize(REQUEST)
    partial = HistoricalVisemeMap((("a", HistoricalMouthPose(1, 2)),))
    with pytest.raises(SpeechError, match="Unmapped"):
        partial.plan(result)
    fallback = HistoricalMouthPose(5, 5)
    plan = HistoricalVisemeMap(partial.entries, fallback=fallback).plan(result)
    assert [frame.mapping_status for frame in plan] == [
        "nonlexical",
        "mapped",
        "historical_fallback",
    ]
    assert plan[-1].pose == fallback


async def test_explicit_modern_composition_commits_before_rehearsal(tmp_path):
    from test_chat_providers import FakeClient, FakeFactory, _completion

    from deskbuddy.conversation import create_conversation
    from deskbuddy.core.types import TurnInput
    from deskbuddy.settings import Settings

    speech, worker = provider(tmp_path)
    clock, sink = Playback(), Sink()
    rehearsal = AlignedSpeechRehearsal(speech, clock, sink, MAPPING)
    core = create_conversation(
        Settings(model_provider="local", local_model_id="fixture"),
        client_factory=FakeFactory(FakeClient(_completion("Hello."))),
        embodiment=rehearsal,
    )
    try:
        output = await core.process_turn(TurnInput("silent"))
        assert output.speech_delivery == "not_requested"
        assert worker.calls == 0
        output = await core.process_turn(TurnInput("rehearse", speak=True))
        assert output.speech_delivery == "delivered"
        assert core.state.committed_turns == 2
        assert worker.calls == 1
        assert sink.events[0] == ("#", "nonlexical", 0, None)
        assert sink.events[-1] == "rest"
    finally:
        await core.aclose()


async def test_missing_commit_marker_rejects_without_delivery(tmp_path):
    class Incomplete(Worker):
        async def run(self, request):
            result = await super().run(request)
            (self.root / request.request_id / "complete.json").unlink()
            return result

    speech, _ = provider(tmp_path, Incomplete(tmp_path))
    clock, sink = Playback(), Sink()
    with pytest.raises(SpeechError):
        await AlignedSpeechRehearsal(speech, clock, sink, MAPPING).speak("Hello")
    assert clock.calls == []
    assert sink.events == []


def test_invalid_request_has_no_path_or_unbounded_input():
    for attack in ("../x", "a" * 33, "A" * 32):
        with pytest.raises(SpeechError):
            SpeechRequest(attack, "Hello")
    for attack in ("x" * 241, "x\n", "\ud800"):
        with pytest.raises(SpeechError):
            SpeechRequest("a" * 32, attack)


async def test_shared_bundle_root_blocks_parallel_and_quarantined_instances(tmp_path):
    first, worker = provider(tmp_path)
    second, other = provider(tmp_path)
    worker.block = asyncio.Event()
    task = asyncio.create_task(first.synthesize(REQUEST))
    await worker.entered.wait()
    with pytest.raises(SpeechError) as error:
        await second.synthesize(SpeechRequest("b" * 32, "Other"))
    assert error.value.kind == "busy"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    with pytest.raises(SpeechError) as error:
        await second.synthesize(SpeechRequest("c" * 32, "Later"))
    assert error.value.kind == "quarantined"
    assert other.calls == 0


@pytest.mark.parametrize("phase", ["stop", "rest"])
@pytest.mark.parametrize("failure", ["error", "timeout", "cancel", "suppressed_timeout"])
async def test_rehearsal_failed_cleanup_quarantines(tmp_path, monkeypatch, phase, failure):
    import deskbuddy.aligned_speech as aligned

    monkeypatch.setattr(
        aligned, "_CLEANUP_TIMEOUT", 0.01 if "timeout" in failure else 1.0, raising=False
    )
    speech, worker = provider(tmp_path)
    calls = []

    async def cleanup(label):
        calls.append(label)
        if label != phase:
            return
        if failure == "error":
            raise RuntimeError("private failure")
        if failure == "cancel":
            raise asyncio.CancelledError()
        if failure == "suppressed_timeout":
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                return
        await asyncio.Future()

    clock, sink = Playback(), Sink()

    async def stop():
        await cleanup("stop")

    async def rest():
        await cleanup("rest")

    clock.stop, sink.rest = stop, rest
    rehearsal = AlignedSpeechRehearsal(speech, clock, sink, MAPPING)
    if failure == "cancel":
        with pytest.raises(asyncio.CancelledError):
            await rehearsal.speak("Hello")
    else:
        with pytest.raises(SpeechError) as error:
            await rehearsal.speak("Hello")
        assert error.value.kind == "cleanup_failure"
        assert "private failure" not in str(error.value)
    assert calls == ["stop", "rest"]
    with pytest.raises(SpeechError) as error:
        await rehearsal.speak("Again")
    assert error.value.kind == "quarantined"
    assert worker.calls == 1


async def test_rehearsal_original_cancel_survives_cleanup_failure(tmp_path):
    speech, worker = provider(tmp_path)
    clock, sink = Playback(), Sink()
    clock.block = asyncio.Event()

    async def stop():
        clock.calls.append("stop")
        raise RuntimeError("private failure")

    clock.stop = stop
    rehearsal = AlignedSpeechRehearsal(speech, clock, sink, MAPPING)
    task = asyncio.create_task(rehearsal.speak("Hello"))
    await clock.wait_entered.wait()
    assert clock.calls == ["start"]
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert clock.calls == ["start", "stop"]
    assert sink.events == ["rest"]
    with pytest.raises(SpeechError) as error:
        await rehearsal.speak("Again")
    assert error.value.kind == "quarantined"
    assert worker.calls == 1


async def test_external_cleanup_cancel_suppressed_still_propagates(tmp_path):
    speech, worker = provider(tmp_path)
    clock, sink = Playback(), Sink()
    entered = asyncio.Event()

    async def stop():
        clock.calls.append("stop")
        entered.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            return

    clock.stop = stop
    rehearsal = AlignedSpeechRehearsal(speech, clock, sink, MAPPING)
    task = asyncio.create_task(rehearsal.speak("Hello"))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert sink.events[-1] == "rest"
    with pytest.raises(SpeechError) as error:
        await rehearsal.speak("Again")
    assert error.value.kind == "quarantined"
    assert worker.calls == 1


@pytest.mark.parametrize("phase", ["start", "wait", "sink"])
@pytest.mark.parametrize("failure", ["error", "cancel"])
async def test_rehearsal_operation_failure_quarantines_despite_clean_cleanup(
    tmp_path, phase, failure
):
    speech, worker = provider(tmp_path)
    clock, sink = Playback(), Sink()

    async def fail(*args):
        if failure == "cancel":
            raise asyncio.CancelledError()
        raise RuntimeError("private operational failure")

    if phase == "start":
        clock.start = fail
    elif phase == "wait":
        clock.wait_until = fail
    else:
        sink.accept = fail
    rehearsal = AlignedSpeechRehearsal(speech, clock, sink, MAPPING)
    expected = asyncio.CancelledError if failure == "cancel" else RuntimeError
    with pytest.raises(expected):
        await rehearsal.speak("Hello")
    assert clock.calls[-1] == "stop"
    assert sink.events[-1] == "rest"
    before = (list(clock.calls), list(sink.events))
    with pytest.raises(SpeechError) as error:
        await rehearsal.speak("Again")
    assert error.value.kind == "quarantined"
    assert worker.calls == 1
    assert (clock.calls, sink.events) == before


async def test_rehearsal_pre_playback_failure_also_retires_composition(tmp_path):
    speech, worker = provider(tmp_path)
    clock, sink = Playback(), Sink()
    rehearsal = AlignedSpeechRehearsal(speech, clock, sink, MAPPING)
    with pytest.raises(SpeechError):
        await rehearsal.speak("")
    assert worker.calls == 0 and not clock.calls and not sink.events
    with pytest.raises(SpeechError) as error:
        await rehearsal.speak("Again")
    assert error.value.kind == "quarantined"
    assert worker.calls == 0


@pytest.mark.parametrize("phase", ["synthesis", "start", "wait", "sink"])
async def test_rehearsal_suppressed_cancellation_has_no_further_output(tmp_path, phase):
    speech, worker = provider(tmp_path)
    clock, sink = Playback(), Sink()
    entered = asyncio.Event()
    if phase == "synthesis":
        original = speech.synthesize
    elif phase == "start":
        original = clock.start
    elif phase == "wait":
        original = clock.wait_until
    else:
        original = sink.accept

    async def suppress(*args):
        entered.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            task = asyncio.current_task()
            assert task is not None
            task.uncancel()
        return await original(*args)

    if phase == "synthesis":
        speech.synthesize = suppress
    elif phase == "start":
        clock.start = suppress
    elif phase == "wait":
        clock.wait_until = suppress
    else:
        sink.accept = suppress
    rehearsal = AlignedSpeechRehearsal(speech, clock, sink, MAPPING)
    task = asyncio.create_task(rehearsal.speak("Hello"))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    if phase == "synthesis":
        assert not clock.calls and not sink.events
    else:
        assert clock.calls[-1] == "stop" and sink.events[-1] == "rest"
        assert len([e for e in sink.events if isinstance(e, tuple)]) <= (
            1 if phase == "sink" else 0
        )
    prior = (worker.calls, list(clock.calls), list(sink.events))
    with pytest.raises(SpeechError, match="uncertain"):
        await rehearsal.speak("Again")
    assert (worker.calls, clock.calls, sink.events) == prior


@pytest.mark.parametrize("cancel", [False, True])
async def test_invocation_suppresses_deadline_or_cancel_but_root_quarantined(tmp_path, cancel):
    entered = asyncio.Event()

    class Suppressing(Worker):
        async def run(self, request):
            self.calls += 1
            entered.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                task = asyncio.current_task()
                assert task is not None
                task.uncancel()
            return bundle(self.root, request)

    worker = Suppressing(tmp_path)
    speech, _ = provider(tmp_path, worker, timeout=1 if cancel else 0.01)
    second, other = provider(tmp_path)
    if cancel:
        task = asyncio.create_task(speech.synthesize(REQUEST))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        with pytest.raises(SpeechError) as error:
            await speech.synthesize(REQUEST)
        assert error.value.kind == "timeout"
    assert worker.calls == 1
    with pytest.raises(SpeechError) as error:
        await second.synthesize(SpeechRequest("d" * 32, "Later"))
    assert error.value.kind == "quarantined" and other.calls == 0
