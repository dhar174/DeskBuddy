"""Synchronous audio capture used by the retained robot adapters.

The legacy robot scripts run these functions through ``LegacyWorker`` so device
reads, WAV I/O, and Whisper inference never execute on the asyncio event loop.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
import wave
from array import array
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from sys import byteorder
from threading import Event
from typing import Any

from deskbuddy.legacy_worker import LegacyWorker, WorkerClosedError


class CaptureStopped(RuntimeError):
    """Raised when a capture is asked to stop between blocking reads."""


class CaptureStopToken(Event):
    """A fresh per-attempt stop token optionally linked to a runtime stop event."""

    def __init__(self, external: Event | None = None) -> None:
        super().__init__()
        self._external = external

    def is_set(self) -> bool:
        return super().is_set() or (self._external is not None and self._external.is_set())


def _raise_if_stopped(stop: Event | CaptureStopToken | None) -> None:
    if stop is not None and stop.is_set():
        raise CaptureStopped("audio capture stopped")


def _trim_bounds(
    samples: array,
    chunks: list[tuple[int, int, int, int]],
    multiplier: float,
    threshold: int,
    stop: Event | CaptureStopToken | None,
) -> tuple[int, int]:
    """Locate the retained range using the threshold after normalization."""
    first_chunk: tuple[int, int, int, int] | None = None
    for chunk in chunks:
        _raise_if_stopped(stop)
        _, _, minimum, maximum = chunk
        if max(abs(int(minimum * multiplier)), abs(int(maximum * multiplier))) > threshold:
            first_chunk = chunk
            break
    if first_chunk is None:
        _raise_if_stopped(stop)
        return 0, 0

    start = first_chunk[0]
    while abs(int(samples[start] * multiplier)) <= threshold:
        if start % 4096 == 0:
            _raise_if_stopped(stop)
        start += 1

    for chunk in reversed(chunks):
        _raise_if_stopped(stop)
        _, _, minimum, maximum = chunk
        if max(abs(int(minimum * multiplier)), abs(int(maximum * multiplier))) > threshold:
            end = chunk[1] - 1
            break
    else:
        # The first qualifying chunk also qualifies in reverse.
        raise AssertionError("qualifying PCM chunk disappeared")

    while abs(int(samples[end] * multiplier)) <= threshold:
        if end % 4096 == 0:
            _raise_if_stopped(stop)
        end -= 1
    return start, end + 1


def _normalize_range(
    samples: array,
    start: int,
    end: int,
    multiplier: float,
    stop: Event | CaptureStopToken | None,
) -> array:
    """Normalize only retained samples, retaining the original truncation."""
    normalized = array("h")
    for offset in range(start, end, 4096):
        _raise_if_stopped(stop)
        normalized.extend(
            int(sample * multiplier) for sample in samples[offset : min(offset + 4096, end)]
        )
    _raise_if_stopped(stop)
    return normalized


def capture_pcm(
    *,
    pyaudio_module: Any,
    audio_format: int,
    rate: int,
    chunk_size: int,
    threshold: int,
    silence_chunks: int,
    stop: Event | CaptureStopToken | None = None,
) -> tuple[int, array]:
    """Capture one VAD-delimited utterance and return normalized signed PCM."""
    if pyaudio_module is None:
        raise RuntimeError("PyAudio is unavailable")
    _raise_if_stopped(stop)

    audio = pyaudio_module.PyAudio()
    with ExitStack() as cleanup:
        cleanup.callback(audio.terminate)
        stream = audio.open(
            format=audio_format,
            channels=1,
            rate=rate,
            input=True,
            output=False,
            frames_per_buffer=chunk_size,
        )
        cleanup.callback(stream.close)
        cleanup.callback(stream.stop_stream)
        silent_chunks = 0
        speech_started = False
        samples = array("h")
        chunks: list[tuple[int, int, int, int]] = []
        peak = 0
        pending = bytearray()
        chunk_bytes = chunk_size * 2

        while True:
            _raise_if_stopped(stop)
            if pending:
                raw = bytes(pending)
                pending.clear()
            else:
                raw = stream.read(chunk_size, exception_on_overflow=False)
                _raise_if_stopped(stop)
            if not raw:
                raise RuntimeError("audio input ended before a complete PCM chunk")
            if len(raw) < chunk_bytes:
                partial = bytearray(raw)
                while len(partial) < chunk_bytes:
                    _raise_if_stopped(stop)
                    frames_needed = (chunk_bytes - len(partial) + 1) // 2
                    fragment = stream.read(frames_needed, exception_on_overflow=False)
                    _raise_if_stopped(stop)
                    if not fragment:
                        raise RuntimeError("audio input ended before a complete PCM chunk")
                    partial.extend(fragment)
                raw = partial
            if len(raw) > chunk_bytes:
                pending.extend(raw[chunk_bytes:])
                raw = raw[:chunk_bytes]
            chunk = array("h", raw)
            if byteorder == "big":
                chunk.byteswap()
            _raise_if_stopped(stop)
            minimum = min(chunk)
            maximum = max(chunk)
            peak = max(peak, abs(minimum), abs(maximum))
            start = len(samples)
            samples.extend(chunk)
            chunks.append((start, len(samples), minimum, maximum))

            # This intentionally matches the old adapters' max(sample) VAD.
            silent = maximum < threshold
            if silent and speech_started:
                silent_chunks += 1
            elif not silent and not speech_started:
                speech_started = True

            if speech_started and silent_chunks > silence_chunks:
                break

        _raise_if_stopped(stop)
        sample_width = audio.get_sample_size(audio_format)

    multiplier = 16384.0 / peak if peak else 1.0
    start, end = _trim_bounds(samples, chunks, multiplier, threshold, stop)
    trimmed = _normalize_range(samples, start, end, multiplier, stop)
    padding = array("h", [0]) * int(0.5 * rate)
    result = array("h", padding)
    result.extend(trimmed)
    result.extend(padding)
    _raise_if_stopped(stop)
    return sample_width, result


def write_wav(
    path: str | os.PathLike[str],
    sample_width: int,
    samples: array,
    *,
    rate: int,
) -> None:
    """Write signed mono PCM in the little-endian format expected by WAV."""
    pcm = array("h", samples)
    if byteorder == "big":
        pcm.byteswap()
    with wave.open(os.fspath(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(sample_width)
        output.setframerate(rate)
        output.writeframes(pcm.tobytes())


def capture_and_transcribe(
    *,
    pyaudio_module: Any,
    whisper_model: Any,
    audio_format: int,
    rate: int,
    chunk_size: int,
    threshold: int,
    silence_chunks: int,
    stop: Event | CaptureStopToken | None = None,
    temp_dir: str | os.PathLike[str] | None = None,
) -> Any:
    """Capture, normalize, trim, transcribe, and remove a private attempt WAV."""
    sample_width, samples = capture_pcm(
        pyaudio_module=pyaudio_module,
        audio_format=audio_format,
        rate=rate,
        chunk_size=chunk_size,
        threshold=threshold,
        silence_chunks=silence_chunks,
        stop=stop,
    )

    _raise_if_stopped(stop)
    descriptor, temporary_name = tempfile.mkstemp(suffix=".wav", dir=temp_dir)
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        write_wav(temporary_path, sample_width, samples, rate=rate)
        _raise_if_stopped(stop)
        if whisper_model is None:
            raise RuntimeError("Whisper model is unavailable")
        return whisper_model.transcribe(os.fspath(temporary_path))
    finally:
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass


async def submit_until_stopped(
    worker: LegacyWorker,
    operation: Callable[[], Any],
    *,
    stop_event: asyncio.Event,
    capture_stop: Event | CaptureStopToken,
) -> tuple[bool, Any]:
    """Await audio work while allowing the loop to stop before it finishes."""

    def stopped() -> bool:
        return stop_event.is_set() or capture_stop.is_set()

    def check_admission() -> None:
        if stopped():
            raise CaptureStopped("capture stopped before admission")

    if stopped():
        capture_stop.set()
        return False, None

    operation_task = asyncio.create_task(
        worker.submit(operation, stop=capture_stop, check_admission=check_admission)
    )

    async def stop_on_shutdown() -> None:
        await stop_event.wait()
        capture_stop.set()
        operation_task.cancel()

    async def stop_on_capture_stop() -> None:
        # threading.Event has no event-loop notification and may be set by a
        # different thread. Poll only while this capture is in flight.
        while not capture_stop.is_set():
            await asyncio.sleep(0.01)
        # shutdown() sets the token itself and wakes submit with WorkerClosedError.
        if not worker.closed:
            operation_task.cancel()

    stop_task = asyncio.create_task(stop_on_shutdown())
    capture_stop_task = asyncio.create_task(stop_on_capture_stop())
    try:
        try:
            # gather forwards parent cancellation immediately to the worker's
            # delivery future. A shutdown-initiated child cancellation is collected.
            await asyncio.gather(operation_task, return_exceptions=True)
        finally:
            if not stop_task.done():
                stop_task.cancel()
            if not capture_stop_task.done():
                capture_stop_task.cancel()
            await asyncio.gather(stop_task, capture_stop_task, return_exceptions=True)

        # Resolve both success and failure only after the stop waiter is collected.
        if not stop_event.is_set() and not operation_task.cancelled():
            error = operation_task.exception()
            if isinstance(error, WorkerClosedError):
                raise error
        if stopped():
            capture_stop.set()
            return False, None
        return True, operation_task.result()
    except asyncio.CancelledError:
        capture_stop.set()
        raise
