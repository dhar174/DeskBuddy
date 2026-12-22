"""Deterministic cancellation checks at robot hardware workflow boundaries."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

import buddy1
from deskbuddy.legacy_worker import LegacyWorker
from transport.hardware import get_default_hardware_executor, reset_default_hardware_executor
from transport.protocol import ExecutionOutcomeUnknown, TransportError, TransportErrorCode
from transport.transcripts import TranscriptQueue
from windows import buddy1 as windows_buddy1
from windows import buddy2 as windows_buddy2

ADAPTERS = (buddy1, windows_buddy1, windows_buddy2)


class Keyboard:
    def __init__(self) -> None:
        self.pressed = True
        self.checked = asyncio.Queue[bool]()

    def is_pressed(self, key: str) -> bool:
        assert key == "space"
        self.checked.put_nowait(self.pressed)
        return self.pressed


def configure_adapter(adapter: ModuleType, monkeypatch: pytest.MonkeyPatch) -> Keyboard:
    keyboard = Keyboard()
    monkeypatch.setattr(adapter, "keyboard", keyboard)
    for name, value in (
        ("listening", True),
        ("can_listen", True),
        ("recording", False),
        ("recorded", False),
        ("result", None),
        ("lastTranscription", "before"),
        ("priorTranscription", "earlier"),
        ("lastReplyMessage", "previous reply"),
        ("priorReplyMessage", "earlier reply"),
    ):
        monkeypatch.setattr(adapter, name, value, raising=False)
    monkeypatch.setattr(
        adapter, "transcript_queue", TranscriptQueue(max_payload_size=65536, secret="test-secret")
    )
    return keyboard


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda module: module.__name__)
@pytest.mark.parametrize("workflow", ("listen", "reply"))
@pytest.mark.parametrize("boundary", ("running", "completed", "failed"))
async def test_cancel_at_led_boundary(
    adapter: ModuleType, workflow: str, boundary: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_adapter(adapter, monkeypatch)
    reset_default_hardware_executor()
    executor = get_default_hardware_executor()
    loop = asyncio.get_running_loop()
    reached = asyncio.Event()
    finished = asyncio.Event()
    release = threading.Event()
    colors: list[tuple[int, int, int]] = []
    speech: list[str] = []
    captures: list[bool] = []
    operations: list[Any] = []

    def color(*rgb: int) -> None:
        colors.append(rgb)
        if boundary == "running":
            loop.call_soon_threadsafe(reached.set)
            if not release.wait(5):
                raise TimeoutError("LED driver was not released")
        if boundary == "failed":
            raise RuntimeError("controlled LED failure")

    def before_notify(operation: Any) -> None:
        operations.append(operation)
        if boundary in ("completed", "failed"):
            loop.call_soon_threadsafe(reached.set)
            if not release.wait(5):
                raise TimeoutError("completion notification was not released")
        loop.call_soon_threadsafe(finished.set)

    def capture(*args: Any, **kwargs: Any) -> dict[str, str]:
        captures.append(True)
        return {"text": "unexpected transcript"}

    monkeypatch.setattr(
        adapter,
        "picoh",
        SimpleNamespace(setBaseColour=color, say=lambda text: speech.append(text)),
    )
    monkeypatch.setattr(adapter, "_capture_operation", capture)
    executor._before_completion_notify_hook = before_notify
    worker = LegacyWorker("test-led-cancellation")
    stop_token = threading.Event()
    if workflow == "listen":
        task = asyncio.create_task(adapter.MyFunctions.listen(asyncio.Event(), worker, stop_token))
    else:
        task = asyncio.create_task(adapter.MyFunctions.reply("cancelled reply"))
    try:
        await asyncio.wait_for(reached.wait(), 2)
        assert task.cancel()
        outcome = (await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 2))[0]
        if boundary == "running" and workflow == "reply":
            assert isinstance(outcome, ExecutionOutcomeUnknown)
        elif boundary == "failed" and workflow == "reply":
            assert isinstance(outcome, RuntimeError)
        else:
            assert isinstance(outcome, asyncio.CancelledError)
            assert task.cancelled()
        if boundary == "running":
            assert executor.has_unresolved_operation
            assert executor.unresolved_operation is not None
        else:
            assert operations[0].state.value == ("failed" if boundary == "failed" else "completed")
            assert not executor.has_unresolved_operation
        assert colors == [(0, 8, 0) if workflow == "listen" else (8, 0, 0)]
        assert captures == []
        assert speech == []
        assert adapter.transcript_queue.poll() is None
        assert adapter.lastTranscription == "before"
        assert adapter.priorTranscription == "earlier"
        assert adapter.lastReplyMessage == "previous reply"
        assert adapter.priorReplyMessage == "earlier reply"
        if workflow == "listen":
            assert stop_token.is_set()
            assert not adapter.recording and not adapter.recorded and adapter.result is None
    finally:
        release.set()
        await asyncio.wait_for(finished.wait(), 2)
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        adapter._shutdown_runtime_audio_worker(worker)
        reset_default_hardware_executor()
    assert not executor.has_unresolved_operation


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda module: module.__name__)
async def test_pending_cancellation_before_speech_preserves_reply_state(
    adapter: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_adapter(adapter, monkeypatch)
    reached = asyncio.Event()
    gate = asyncio.Event()
    speech: list[str] = []

    async def color(*rgb: int) -> None:
        return None

    async def wait_for_reply(seconds: float) -> None:
        reached.set()
        try:
            await gate.wait()
        except asyncio.CancelledError:
            # Model a dependency that completed while consuming cancellation.
            return None

    async def say(text: str) -> None:
        speech.append(text)

    monkeypatch.setattr(adapter.MyFunctions, "baseCol", color)
    monkeypatch.setattr(adapter.MyFunctions, "picoh_wait", wait_for_reply)
    monkeypatch.setattr(adapter.MyFunctions, "picoh_say", say)
    task = asyncio.create_task(adapter.MyFunctions.reply("abandoned reply"))
    try:
        await asyncio.wait_for(reached.wait(), 2)
        task.cancel()
        outcome = (await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 2))[0]
        assert isinstance(outcome, asyncio.CancelledError)
        assert task.cancelled()
        assert speech == []
        assert adapter.lastReplyMessage == "previous reply"
        assert adapter.priorReplyMessage == "earlier reply"
    finally:
        gate.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda module: module.__name__)
@pytest.mark.parametrize("error_kind", ("unknown", "busy", "driver"))
async def test_uncertain_led_requires_release_and_fresh_press(
    adapter: ModuleType, error_kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    keyboard = configure_adapter(adapter, monkeypatch)
    colors: list[tuple[int, int, int]] = []
    captures: list[bool] = []
    stop = asyncio.Event()
    advance_poll: asyncio.Queue[None] = asyncio.Queue()
    published = asyncio.Event()
    worker = LegacyWorker("test-uncertain-led-recovery")
    original_send_response = adapter.MyFunctions.send_response

    async def color(*rgb: int) -> None:
        colors.append(rgb)
        if len(colors) == 1:
            if error_kind == "unknown":
                raise ExecutionOutcomeUnknown("id", "led")
            if error_kind == "driver":
                raise OSError("LED disconnected")
            raise TransportError(TransportErrorCode.EXECUTION_OUTCOME_UNKNOWN, "busy")

    def capture(*args: Any, **kwargs: Any) -> dict[str, str]:
        captures.append(True)
        return {"text": "fresh transcript"}

    async def publish(text: str) -> None:
        await original_send_response(text)
        published.set()
        stop.set()

    async def wait_for_reply(seconds: float) -> None:
        return None

    async def poll_once(stop_event: asyncio.Event) -> None:
        if not stop_event.is_set():
            await advance_poll.get()

    monkeypatch.setattr(adapter.MyFunctions, "baseCol", color)
    monkeypatch.setattr(adapter.MyFunctions, "picoh_wait", wait_for_reply)
    monkeypatch.setattr(adapter.MyFunctions, "send_response", publish)
    monkeypatch.setattr(adapter, "wait_for_next_poll", poll_once)
    monkeypatch.setattr(adapter, "_capture_operation", capture)
    listener = asyncio.create_task(adapter.MyFunctions.listen(stop, worker))
    try:
        assert await asyncio.wait_for(keyboard.checked.get(), 2) is True
        advance_poll.put_nowait(None)
        assert await asyncio.wait_for(keyboard.checked.get(), 2) is True
        assert colors == [(0, 8, 0)]
        assert captures == []
        assert adapter.transcript_queue.poll() is None
        keyboard.pressed = False
        advance_poll.put_nowait(None)
        assert await asyncio.wait_for(keyboard.checked.get(), 2) is False
        keyboard.pressed = True
        advance_poll.put_nowait(None)
        await asyncio.wait_for(published.wait(), 2)
        await asyncio.wait_for(listener, 2)
        assert colors == [(0, 8, 0), (0, 8, 0), (0, 0, 5)]
        assert captures == [True]
        item = adapter.transcript_queue.poll()
        assert item is not None and item["text"] == "fresh transcript"
    finally:
        stop.set()
        if not listener.done():
            listener.cancel()
            await asyncio.gather(listener, return_exceptions=True)
        adapter._shutdown_runtime_audio_worker(worker)


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda module: module.__name__)
async def test_cancel_while_speech_awaits_hardware_does_not_commit_reply(
    adapter: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_adapter(adapter, monkeypatch)
    reset_default_hardware_executor()
    executor = get_default_hardware_executor()
    waiting = asyncio.Event()
    speech: list[str] = []
    original_say = adapter.MyFunctions.picoh_say

    async def observe_speech(text: str) -> None:
        waiting.set()
        await original_say(text)

    async def no_wait(*args: Any) -> None:
        pass

    monkeypatch.setattr(adapter, "picoh", SimpleNamespace(say=speech.append))
    monkeypatch.setattr(adapter.MyFunctions, "baseCol", no_wait)
    monkeypatch.setattr(adapter.MyFunctions, "picoh_wait", no_wait)
    monkeypatch.setattr(adapter.MyFunctions, "picoh_say", observe_speech)
    try:
        async with executor._async_lock:
            task = asyncio.create_task(adapter.MyFunctions.reply("cancelled"))
            await asyncio.wait_for(waiting.wait(), 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert not speech
        assert (adapter.priorReplyMessage, adapter.lastReplyMessage) == (
            "earlier reply",
            "previous reply",
        )
        await adapter.MyFunctions.reply("fresh")
        assert speech == ["fresh"]
        assert (adapter.priorReplyMessage, adapter.lastReplyMessage) == ("previous reply", "fresh")
    finally:
        reset_default_hardware_executor()


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda module: module.__name__)
async def test_record_to_file_cancel_at_completed_led(
    adapter: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configure_adapter(adapter, monkeypatch)
    reset_default_hardware_executor()
    executor = get_default_hardware_executor()
    loop = asyncio.get_running_loop()
    reached = asyncio.Event()
    release = threading.Event()
    colors: list[tuple[int, ...]] = []
    path = tmp_path / "completed.wav"

    def before_notify(operation: Any) -> None:
        loop.call_soon_threadsafe(reached.set)
        release.wait(5)

    def write_capture(filename: str, *_: Any) -> None:
        Path(filename).write_bytes(b"completed")

    monkeypatch.setattr(
        adapter, "picoh", SimpleNamespace(setBaseColour=lambda *c: colors.append(c))
    )
    executor._before_completion_notify_hook = before_notify
    if adapter is windows_buddy2:
        call = adapter.MyFunctions.record_to_file(str(path), 2, [1, 2])
    else:
        monkeypatch.setattr(adapter, "_capture_to_path", write_capture)
        call = adapter.MyFunctions.record_to_file(str(path))
    task = asyncio.create_task(call)
    try:
        await asyncio.wait_for(reached.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
        assert path.read_bytes()
        assert colors == [(0, 0, 5)]
        assert not adapter.recording and not adapter.recorded
    finally:
        release.set()
        reset_default_hardware_executor()


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda module: module.__name__)
async def test_idle_poll_waits_for_shutdown(
    adapter: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    keyboard = configure_adapter(adapter, monkeypatch)
    keyboard.pressed = False
    waiting = asyncio.Event()

    class ObservedStop(asyncio.Event):
        async def wait(self) -> bool:
            waiting.set()
            return await super().wait()

    stop = ObservedStop()
    listener = asyncio.create_task(adapter.MyFunctions.listen(stop))
    try:
        await asyncio.wait_for(waiting.wait(), 2)
        assert await keyboard.checked.get() is False
    finally:
        stop.set()
        await asyncio.wait_for(listener, 2)
    assert adapter.transcript_queue.poll() is None


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda module: module.__name__)
async def test_stopped_capture_never_cues_led(
    adapter: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_adapter(adapter, monkeypatch)
    stop = threading.Event()
    stop.set()
    colors = []

    async def color(*rgb: int) -> None:
        colors.append(rgb)

    monkeypatch.setattr(adapter.MyFunctions, "baseCol", color)
    await asyncio.wait_for(adapter.MyFunctions.listen(capture_stop=stop), 2)
    assert not colors


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda module: module.__name__)
async def test_unresolved_driver_requires_fresh_press_after_completion(
    adapter: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    keyboard = configure_adapter(adapter, monkeypatch)
    reset_default_hardware_executor()
    executor = get_default_hardware_executor()
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    finished = asyncio.Event()
    rejected = asyncio.Event()
    published = asyncio.Event()
    release = threading.Event()
    stop = asyncio.Event()
    advance_poll: asyncio.Queue[None] = asyncio.Queue()
    worker = LegacyWorker("test-preexisting-unresolved-led")
    colors: list[tuple[int, int, int]] = []
    captures: list[bool] = []
    original_base_color = adapter.MyFunctions.baseCol
    original_send_response = adapter.MyFunctions.send_response

    def blocked_driver() -> None:
        loop.call_soon_threadsafe(started.set)
        if not release.wait(5):
            raise TimeoutError("physical operation was not released")

    async def color(*rgb: int) -> None:
        try:
            await original_base_color(*rgb)
        except TransportError:
            rejected.set()
            raise

    def capture(*args: Any, **kwargs: Any) -> dict[str, str]:
        captures.append(True)
        return {"text": "fresh transcript"}

    async def publish(text: str) -> None:
        await original_send_response(text)
        published.set()
        stop.set()

    async def wait_for_reply(seconds: float) -> None:
        return None

    async def poll_once(stop_event: asyncio.Event) -> None:
        if not stop_event.is_set():
            await advance_poll.get()

    monkeypatch.setattr(
        adapter, "picoh", SimpleNamespace(setBaseColour=lambda *rgb: colors.append(rgb))
    )
    monkeypatch.setattr(adapter.MyFunctions, "baseCol", color)
    monkeypatch.setattr(adapter.MyFunctions, "picoh_wait", wait_for_reply)
    monkeypatch.setattr(adapter.MyFunctions, "send_response", publish)
    monkeypatch.setattr(adapter, "wait_for_next_poll", poll_once)
    monkeypatch.setattr(adapter, "_capture_operation", capture)
    executor._before_completion_notify_hook = lambda operation: loop.call_soon_threadsafe(
        finished.set
    )
    driver_task = asyncio.create_task(executor.execute(blocked_driver))
    listener: asyncio.Task[Any] | None = None
    try:
        await asyncio.wait_for(started.wait(), 2)
        driver_task.cancel()
        outcome = (await asyncio.gather(driver_task, return_exceptions=True))[0]
        assert isinstance(outcome, ExecutionOutcomeUnknown)
        assert executor.has_unresolved_operation
        listener = asyncio.create_task(adapter.MyFunctions.listen(stop, worker))
        assert await asyncio.wait_for(keyboard.checked.get(), 2) is True
        await asyncio.wait_for(rejected.wait(), 2)
        release.set()
        await asyncio.wait_for(finished.wait(), 2)
        assert not executor.has_unresolved_operation
        advance_poll.put_nowait(None)
        assert await asyncio.wait_for(keyboard.checked.get(), 2) is True
        assert colors == [] and captures == []
        assert adapter.transcript_queue.poll() is None
        keyboard.pressed = False
        advance_poll.put_nowait(None)
        assert await asyncio.wait_for(keyboard.checked.get(), 2) is False
        keyboard.pressed = True
        advance_poll.put_nowait(None)
        await asyncio.wait_for(published.wait(), 2)
        await asyncio.wait_for(listener, 2)
        assert colors == [(0, 8, 0), (0, 0, 5)] and captures == [True]
        item = adapter.transcript_queue.poll()
        assert item is not None and item["text"] == "fresh transcript"
    finally:
        release.set()
        stop.set()
        if listener is not None and not listener.done():
            listener.cancel()
            await asyncio.gather(listener, return_exceptions=True)
        if not driver_task.done():
            driver_task.cancel()
            await asyncio.gather(driver_task, return_exceptions=True)
        adapter._shutdown_runtime_audio_worker(worker)
        reset_default_hardware_executor()
