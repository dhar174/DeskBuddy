"""Equivalence and cleanup contracts for the retained PCM capture pipeline."""

from __future__ import annotations

import asyncio
import random
import threading
import wave
from array import array
from pathlib import Path
from sys import byteorder
from types import SimpleNamespace
from typing import Any

import pytest

from deskbuddy import legacy_audio
from deskbuddy.legacy_worker import LegacyWorker

RATE = 44_100
CHUNK = 1024
THRESHOLD = 500


def reference(samples: array, threshold: int = THRESHOLD) -> tuple[array, array, array]:
    """Frozen implementation of the original normalization, trim, and padding."""
    if not samples:
        normalized = array("h")
    else:
        peak = max(abs(sample) for sample in samples)
        if peak == 0:
            normalized = array("h", samples)
        else:
            multiplier = 16384.0 / peak
            normalized = array("h", (int(sample * multiplier) for sample in samples))
    start = next(
        (index for index, sample in enumerate(normalized) if abs(sample) > threshold),
        None,
    )
    if start is None:
        trimmed = array("h")
    else:
        end = len(normalized) - 1
        while end >= start and abs(normalized[end]) <= threshold:
            end -= 1
        trimmed = array("h", normalized[start : end + 1])
    padding = array("h", [0]) * int(0.5 * RATE)
    result = array("h", padding)
    result.extend(trimmed)
    result.extend(padding)
    return normalized, trimmed, result


def chunk_metadata(samples: array, chunk_size: int) -> tuple[list[tuple[int, int, int, int]], int]:
    chunks = []
    peak = 0
    for start in range(0, len(samples), chunk_size):
        chunk = samples[start : start + chunk_size]
        low, high = min(chunk), max(chunk)
        peak = max(peak, abs(low), abs(high))
        chunks.append((start, start + len(chunk), low, high))
    return chunks, peak


def signal_cases() -> list[tuple[str, array, int]]:
    rng = random.Random(37042)
    cases = [
        ("empty", array("h"), 1024),
        ("silence", array("h", [0]) * 4200, 1024),
        ("synthetic-speech", array("h", [1200]) * 1024 + array("h", [0]) * 82944, 1024),
        ("full-scale", array("h", [0, -32768, 32767, -32768, 0]), 2),
        (
            "normalized-threshold",
            array("h", [499, 500, 501, 16384, -501, -500, -499]),
            3,
        ),
        (
            "half-scale-threshold",
            array("h", [999, 1000, 1001, 1002, -32768, -1002, -1001, -1000, -999]),
            2,
        ),
        (
            "internal-silence",
            array("h", [0] * 30 + [900] * 8 + [0] * 35 + [-800] * 8 + [0] * 20),
            17,
        ),
        ("nonzero-background", array("h", [30] * 20 + [1200] * 10 + [-30] * 20), 9),
        (
            "multiple-boundaries",
            array("h", [0] * 1023 + [16384] + [0] * 2048 + [-800] + [0] * 1023),
            1024,
        ),
    ]
    for length in (1, 2, 7, 63, 1023, 1024, 1025, 4099, 16385):
        samples = array("h", (rng.randint(-32768, 32767) for _ in range(length)))
        cases.append((f"random-{length}", samples, rng.choice((1, 17, 1024))))
    return cases


@pytest.mark.parametrize(
    ("name", "samples", "chunk_size"),
    signal_cases(),
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_optimized_pcm_matches_frozen_reference(
    name: str, samples: array, chunk_size: int, tmp_path: Path
) -> None:
    del name
    chunks, peak = chunk_metadata(samples, chunk_size)
    multiplier = 16384.0 / peak if peak else 1.0
    expected_normalized, expected_trimmed, expected_padded = reference(samples)

    # Check the normalization of all captured samples, then the optimized range.
    normalized = legacy_audio._normalize_range(samples, 0, len(samples), multiplier, None)
    assert normalized.tobytes() == expected_normalized.tobytes()
    start, end = legacy_audio._trim_bounds(samples, chunks, multiplier, THRESHOLD, None)
    trimmed = legacy_audio._normalize_range(samples, start, end, multiplier, None)
    assert trimmed.tobytes() == expected_trimmed.tobytes()
    padding = array("h", [0]) * int(0.5 * RATE)
    padded = padding + trimmed + padding
    assert padded.tobytes() == expected_padded.tobytes()
    path = tmp_path / "case.wav"
    legacy_audio.write_wav(path, 2, padded, rate=RATE)
    if byteorder == "big":
        expected_padded.byteswap()
    with wave.open(str(path), "rb") as recording:
        assert (
            recording.getnchannels(),
            recording.getsampwidth(),
            recording.getframerate(),
            recording.getnframes(),
        ) == (1, 2, RATE, len(expected_padded))
        assert recording.readframes(recording.getnframes()) == expected_padded.tobytes()


class StopAfterChecks(threading.Event):
    def __init__(self, after: int) -> None:
        super().__init__()
        self.checks = 0
        self.after = after

    def is_set(self) -> bool:
        self.checks += 1
        return self.checks >= self.after


def test_long_pcm_processing_checks_for_stop() -> None:
    samples = array("h", [0]) * 20_000 + array("h", [1200]) * 20_000
    chunks, peak = chunk_metadata(samples, 1000)
    multiplier = 16384.0 / peak
    stop = StopAfterChecks(3)
    with pytest.raises(legacy_audio.CaptureStopped):
        legacy_audio._trim_bounds(samples, chunks, multiplier, THRESHOLD, stop)
    assert stop.checks == 3

    stop = StopAfterChecks(3)
    with pytest.raises(legacy_audio.CaptureStopped):
        legacy_audio._normalize_range(samples, 0, len(samples), multiplier, stop)
    assert stop.checks == 3


class AudioBackend:
    def __init__(
        self,
        chunks: list[array],
        stop_after_read: threading.Event | None = None,
        stop_on_termination: threading.Event | None = None,
    ) -> None:
        self.chunks = chunks
        self.stop_after_read = stop_after_read
        self.stop_on_termination = stop_on_termination
        self.reads = 0
        self.stopped = 0
        self.closed = 0
        self.terminated = 0
        self.open_args: dict[str, Any] = {}

    def as_module(self) -> SimpleNamespace:
        backend = self

        class Stream:
            def read(self, frame_count: int, *, exception_on_overflow: bool = True) -> bytes:
                assert exception_on_overflow is False
                assert frame_count == CHUNK
                chunk = array("h", backend.chunks[backend.reads])
                backend.reads += 1
                if backend.stop_after_read is not None:
                    backend.stop_after_read.set()
                if byteorder == "big":
                    chunk.byteswap()
                return chunk.tobytes()

            def stop_stream(self) -> None:
                backend.stopped += 1

            def close(self) -> None:
                backend.closed += 1

        class PyAudio:
            def open(self, **kwargs: Any) -> Stream:
                backend.open_args = kwargs
                return Stream()

            def get_sample_size(self, audio_format: int) -> int:
                assert audio_format == 8
                return 2

            def terminate(self) -> None:
                backend.terminated += 1
                if backend.stop_on_termination is not None:
                    backend.stop_on_termination.set()

        return SimpleNamespace(PyAudio=PyAudio)


def capture_chunks(silence_chunks: int, *, low_peak: bool = False) -> list[array]:
    # Signed-maximum VAD must ignore an initially negative full-scale chunk.
    first = -2000 if low_peak else -32768
    noise = 80 if low_peak else 17
    return [
        array("h", [first]) * CHUNK,
        array("h", [1200]) * CHUNK,
        array("h", [0]) * CHUNK,
        array("h", [-600, 900]) * (CHUNK // 2),
        *[array("h", [noise]) * CHUNK for _ in range(silence_chunks)],
    ]


def options(backend: AudioBackend, silence_chunks: int, **kwargs: Any) -> dict[str, Any]:
    return {
        "pyaudio_module": backend.as_module(),
        "audio_format": 8,
        "rate": RATE,
        "chunk_size": CHUNK,
        "threshold": THRESHOLD,
        "silence_chunks": silence_chunks,
        **kwargs,
    }


@pytest.mark.parametrize("silence_chunks", [30, 80])
@pytest.mark.parametrize("low_peak", [False, True])
def test_capture_wav_matches_reference_frames_and_format(
    silence_chunks: int, low_peak: bool, tmp_path: Path
) -> None:
    chunks = capture_chunks(silence_chunks, low_peak=low_peak)
    backend = AudioBackend(chunks)
    recorded: dict[str, Any] = {}

    class Whisper:
        def transcribe(self, path: str) -> dict[str, str]:
            recorded["path"] = Path(path)
            with wave.open(path, "rb") as source:
                recorded["parameters"] = source.getparams()
                recorded["frames"] = source.readframes(source.getnframes())
            return {"text": "recognized"}

    result = legacy_audio.capture_and_transcribe(
        **options(backend, silence_chunks, whisper_model=Whisper(), temp_dir=tmp_path)
    )
    captured = array("h")
    for chunk in chunks:
        captured.extend(chunk)
    expected = reference(captured)[2]
    if byteorder == "big":
        expected.byteswap()
    assert result == {"text": "recognized"}
    assert backend.reads == len(chunks)
    assert (backend.stopped, backend.closed, backend.terminated) == (1, 1, 1)
    assert backend.open_args == {
        "format": 8,
        "channels": 1,
        "rate": RATE,
        "input": True,
        "output": False,
        "frames_per_buffer": CHUNK,
    }
    params = recorded["parameters"]
    assert (params.nchannels, params.sampwidth, params.framerate, params.nframes) == (
        1,
        2,
        RATE,
        len(expected),
    )
    assert recorded["frames"] == expected.tobytes()
    assert not recorded["path"].exists()
    assert list(tmp_path.iterdir()) == []


def test_failure_and_capture_stop_clean_resources_and_private_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FailingWhisper:
        def transcribe(self, path: str) -> None:
            assert Path(path).is_file()
            raise RuntimeError("whisper failure")

    backend = AudioBackend(capture_chunks(30))
    with pytest.raises(RuntimeError, match="whisper failure"):
        legacy_audio.capture_and_transcribe(
            **options(backend, 30, whisper_model=FailingWhisper(), temp_dir=tmp_path)
        )
    assert (backend.stopped, backend.closed, backend.terminated) == (1, 1, 1)
    assert list(tmp_path.iterdir()) == []

    stop = threading.Event()
    backend = AudioBackend(capture_chunks(30), stop_after_read=stop)
    with pytest.raises(legacy_audio.CaptureStopped):
        legacy_audio.capture_and_transcribe(
            **options(backend, 30, whisper_model=FailingWhisper(), temp_dir=tmp_path, stop=stop)
        )
    assert backend.reads == 1
    assert (backend.stopped, backend.closed, backend.terminated) == (1, 1, 1)
    assert list(tmp_path.iterdir()) == []

    stop = threading.Event()
    backend = AudioBackend(capture_chunks(30), stop_on_termination=stop)
    with pytest.raises(legacy_audio.CaptureStopped):
        legacy_audio.capture_and_transcribe(
            **options(backend, 30, whisper_model=FailingWhisper(), temp_dir=tmp_path, stop=stop)
        )
    assert (backend.stopped, backend.closed, backend.terminated) == (1, 1, 1)
    assert list(tmp_path.iterdir()) == []

    def fail_wav(path: Path, *_args: Any, **_kwargs: Any) -> None:
        Path(path).write_bytes(b"partial")
        raise OSError("WAV write failed")

    monkeypatch.setattr(legacy_audio, "write_wav", fail_wav)
    backend = AudioBackend(capture_chunks(30))
    with pytest.raises(OSError, match="WAV write failed"):
        legacy_audio.capture_and_transcribe(
            **options(backend, 30, whisper_model=FailingWhisper(), temp_dir=tmp_path)
        )
    assert (backend.stopped, backend.closed, backend.terminated) == (1, 1, 1)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("use_default_executor", [False, True])
async def test_abandoned_whisper_finishes_and_removes_private_file(
    tmp_path: Path, use_default_executor: bool
) -> None:
    started, release, finished = (threading.Event() for _ in range(3))
    stop = threading.Event()
    backend = AudioBackend(capture_chunks(30))
    paths: list[Path] = []

    class Whisper:
        def transcribe(self, path: str) -> dict[str, str]:
            paths.append(Path(path))
            started.set()
            if not release.wait(5):
                raise TimeoutError("test did not release fake Whisper")
            return {"text": "abandoned"}

    def capture() -> Any:
        try:
            return legacy_audio.capture_and_transcribe(
                **options(backend, 30, whisper_model=Whisper(), temp_dir=tmp_path, stop=stop)
            )
        finally:
            finished.set()

    worker = LegacyWorker("pcm-cleanup", use_default_executor=use_default_executor)
    worker.start()
    task = asyncio.create_task(worker.submit(capture, stop=stop))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert stop.is_set() and worker.busy and worker.abandoned
        assert len(paths) == 1 and paths[0].exists()
    finally:
        release.set()
        assert await asyncio.to_thread(finished.wait, 5)
        worker.shutdown()
    assert not paths[0].exists()
    assert list(tmp_path.iterdir()) == []
