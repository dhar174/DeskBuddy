"""Audio input and worker shutdown regressions from the PR review."""

from __future__ import annotations

import asyncio
import threading
from array import array
from collections import deque
from pathlib import Path
from sys import byteorder
from types import SimpleNamespace
from typing import Any

import pytest

from deskbuddy.legacy_audio import CaptureStopToken, capture_and_transcribe, submit_until_stopped
from deskbuddy.legacy_worker import LegacyWorker, WorkerClosedError


class FragmentedAudio:
    def __init__(self, fragments: list[bytes]) -> None:
        self.fragments = deque(fragments)
        self.opens: list[dict[str, Any]] = []
        self.reads: list[int] = []
        self.stopped = 0
        self.closed = 0
        self.terminated = 0

    def as_module(self) -> SimpleNamespace:
        backend = self

        class Stream:
            def read(self, count: int, *, exception_on_overflow: bool = True) -> bytes:
                assert exception_on_overflow is False
                backend.reads.append(count)
                return backend.fragments.popleft() if backend.fragments else b""

            def stop_stream(self) -> None:
                backend.stopped += 1

            def close(self) -> None:
                backend.closed += 1

        class PyAudio:
            def open(self, **kwargs: Any) -> Stream:
                backend.opens.append(kwargs)
                return Stream()

            def get_sample_size(self, audio_format: int) -> int:
                assert audio_format == 8
                return 2

            def terminate(self) -> None:
                backend.terminated += 1

        return SimpleNamespace(PyAudio=PyAudio)


def pcm_bytes(values: list[int]) -> bytes:
    samples = array("h", values)
    if byteorder == "big":
        samples.byteswap()
    return samples.tobytes()


def run_capture(backend: FragmentedAudio, temp_dir: Path, model: Any) -> Any:
    return capture_and_transcribe(
        pyaudio_module=backend.as_module(),
        whisper_model=model,
        audio_format=8,
        rate=8,
        chunk_size=4,
        threshold=500,
        silence_chunks=1,
        temp_dir=temp_dir,
    )


@pytest.mark.parametrize("fragments", [[b""], [b"\x01", b""], [b"\x01\x02", b""]])
def test_incomplete_pcm_reports_device_failure_and_cleans_up(
    fragments: list[bytes], tmp_path: Path
) -> None:
    backend = FragmentedAudio(fragments)
    calls: list[str] = []
    model = SimpleNamespace(transcribe=lambda path: calls.append(path))
    with pytest.raises(RuntimeError, match="audio input"):
        run_capture(backend, tmp_path, model)
    assert (backend.stopped, backend.closed, backend.terminated) == (1, 1, 1)
    assert backend.opens[0]["input"] is True and backend.opens[0]["output"] is False
    assert calls == [] and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("sizes", [[1, 3, 4, 2, 6, 8], [1, 8, 7, 8]])
def test_short_and_odd_fragments_are_reassembled_before_vad(
    sizes: list[int], tmp_path: Path
) -> None:
    import wave

    data = pcm_bytes([1200] * 4 + [0] * 8)
    chunks = []
    offset = 0
    for size in sizes:
        chunks.append(data[offset : offset + size])
        offset += size
    assert offset == len(data)
    backend = FragmentedAudio(chunks)
    frames: list[bytes] = []

    class Model:
        def transcribe(self, path: str) -> dict[str, str]:
            with wave.open(path, "rb") as wav:
                assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 8)
                frames.append(wav.readframes(wav.getnframes()))
            return {"text": "ok"}

    assert run_capture(backend, tmp_path, Model()) == {"text": "ok"}
    assert frames == [pcm_bytes([0] * 4 + [16384] * 4 + [0] * 4)]
    assert (backend.stopped, backend.closed, backend.terminated) == (1, 1, 1)
    assert backend.opens[0]["input"] is True and backend.opens[0]["output"] is False
    assert len(backend.reads) == len(chunks)
    assert list(tmp_path.iterdir()) == []


class GatedOperation:
    def __init__(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.started = asyncio.Event()
        self.release = threading.Event()

    def __call__(self) -> str:
        self.loop.call_soon_threadsafe(self.started.set)
        if not self.release.wait(5):
            raise AssertionError("operation did not receive release")
        return "abandoned"


@pytest.mark.parametrize("use_default_executor", [False, True], ids=["thread", "executor"])
@pytest.mark.parametrize("linked", [False, True], ids=["direct-stop", "linked-stop"])
async def test_external_stop_detaches_running_capture_and_retains_ownership(
    use_default_executor: bool, linked: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = LegacyWorker("external-stop", use_default_executor=use_default_executor)
    worker.start()
    external = threading.Event()
    token = CaptureStopToken(external) if linked else external
    capture = GatedOperation()
    completed = asyncio.Event()
    complete = worker._complete

    def track_completion(job: Any) -> None:
        complete(job)
        completed.set()

    monkeypatch.setattr(worker, "_complete", track_completion)
    caller = asyncio.create_task(
        submit_until_stopped(worker, capture, stop_event=asyncio.Event(), capture_stop=token)
    )
    try:
        await asyncio.wait_for(capture.started.wait(), 5)
        await asyncio.to_thread(external.set)
        assert await asyncio.wait_for(caller, 2) == (False, None)
        assert token.is_set() and worker.busy and worker.abandoned
        capture.release.set()
        await asyncio.wait_for(completed.wait(), 5)
        assert await asyncio.wait_for(worker.submit(lambda: "fresh"), 5) == "fresh"
    finally:
        capture.release.set()
        if not caller.done():
            caller.cancel()
            await asyncio.gather(caller, return_exceptions=True)
        worker.shutdown()


@pytest.mark.parametrize("use_default_executor", [False, True], ids=["thread", "executor"])
async def test_external_stop_detaches_queued_capture_without_launch(
    use_default_executor: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = LegacyWorker("external-queued-stop", use_default_executor=use_default_executor)
    worker.start()
    first = GatedOperation()
    owner = asyncio.create_task(worker.submit(first))
    queued_started = asyncio.Event()
    touched = threading.Event()
    external = threading.Event()
    submit = worker.submit

    async def observe(*args: Any, **kwargs: Any) -> Any:
        queued_started.set()
        return await submit(*args, **kwargs)

    try:
        await asyncio.wait_for(first.started.wait(), 5)
        monkeypatch.setattr(worker, "submit", observe)
        queued = asyncio.create_task(
            submit_until_stopped(
                worker, touched.set, stop_event=asyncio.Event(), capture_stop=external
            )
        )
        await asyncio.wait_for(queued_started.wait(), 5)
        external.set()
        assert await asyncio.wait_for(queued, 2) == (False, None)
        assert worker.busy and not touched.is_set()
        first.release.set()
        assert await asyncio.wait_for(owner, 5) == "abandoned"
        assert await asyncio.wait_for(worker.submit(lambda: "fresh"), 5) == "fresh"
        assert not touched.is_set()
    finally:
        first.release.set()
        if not owner.done():
            owner.cancel()
            await asyncio.gather(owner, return_exceptions=True)
        worker.shutdown()


@pytest.mark.parametrize("use_default_executor", [False, True], ids=["thread", "executor"])
@pytest.mark.parametrize("runtime_stopped", [False, True], ids=["closed", "runtime-stop"])
async def test_worker_close_is_reported_unless_runtime_is_stopping(
    use_default_executor: bool, runtime_stopped: bool
) -> None:
    worker = LegacyWorker("worker-shutdown", use_default_executor=use_default_executor)
    worker.start()
    stop = asyncio.Event()
    token = threading.Event()
    capture = GatedOperation()
    caller = asyncio.create_task(
        submit_until_stopped(worker, capture, stop_event=stop, capture_stop=token)
    )
    try:
        await asyncio.wait_for(capture.started.wait(), 5)
        if runtime_stopped:
            stop.set()
        worker.shutdown()
        if runtime_stopped:
            assert await asyncio.wait_for(caller, 2) == (False, None)
        else:
            with pytest.raises(WorkerClosedError):
                await asyncio.wait_for(caller, 2)
        assert token.is_set() and worker.busy and worker.abandoned
    finally:
        capture.release.set()
        if not caller.done():
            caller.cancel()
            await asyncio.gather(caller, return_exceptions=True)
        worker.shutdown()
