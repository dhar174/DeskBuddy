"""Regression coverage for adapter review findings."""

from __future__ import annotations

import asyncio
import signal
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

import buddy1
from deskbuddy.legacy_worker import LegacyWorker, WorkerBusyError, WorkerClosedError
from transport.hardware import get_default_hardware_executor, reset_default_hardware_executor
from transport.transcripts import TranscriptQueue
from windows import buddy1 as windows_buddy1
from windows import buddy2 as windows_buddy2

ADAPTERS = (buddy1, windows_buddy1, windows_buddy2)


def configure_adapter(adapter: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in (
        ("_shared_audio_worker", None),
        ("_shared_audio_users", 0),
        ("_shared_audio_worker_owned", False),
        ("_runtime_stop_event", None),
        ("listening", True),
        ("can_listen", True),
        ("recording", False),
        ("recorded", False),
        ("result", None),
        ("lastTranscription", "before"),
        ("priorTranscription", "earlier"),
        ("lastReplyMessage", "before reply"),
        ("priorReplyMessage", "earlier reply"),
        ("RATE", 44100),
    ):
        monkeypatch.setattr(adapter, name, value, raising=False)
    monkeypatch.setattr(
        adapter, "transcript_queue", TranscriptQueue(max_payload_size=65536, secret="test-secret")
    )


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda module: module.__name__)
async def test_replacing_retired_worker_resets_old_lease_count(
    adapter: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_adapter(adapter, monkeypatch)
    old = LegacyWorker("old-audio-owner")
    old.start()
    old.shutdown()
    monkeypatch.setattr(adapter, "_shared_audio_worker", old)
    monkeypatch.setattr(adapter, "_shared_audio_users", 1)
    monkeypatch.setattr(adapter, "_shared_audio_worker_owned", True)

    replacement, lease = adapter._audio_worker_for_call(None)
    assert replacement is not old and adapter._shared_audio_users == 1
    adapter._release_audio_worker(old, True)
    assert adapter._shared_audio_users == 1
    adapter._release_audio_worker(replacement, lease)
    assert adapter._shared_audio_worker is None and adapter._shared_audio_users == 0
    assert replacement._closed

    runtime = LegacyWorker("new-runtime-owner")
    runtime.start()
    adapter._bind_runtime_audio_worker(runtime)
    adapter._shutdown_runtime_audio_worker(runtime)
    assert adapter._shared_audio_worker is None


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda module: module.__name__)
async def test_conflicting_supplied_worker_is_not_started(
    adapter: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_adapter(adapter, monkeypatch)
    owner, lease = adapter._audio_worker_for_call(None)
    other = LegacyWorker("unstarted-conflicting-owner")
    try:
        with pytest.raises(WorkerBusyError):
            adapter._audio_worker_for_call(other)
        assert other._loop is None and other._executor is None
    finally:
        adapter._release_audio_worker(owner, lease)


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda module: module.__name__)
async def test_supplied_listener_worker_is_unbound_without_being_closed(
    adapter: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_adapter(adapter, monkeypatch)
    stop = asyncio.Event()
    stop.set()
    supplied = LegacyWorker("supplied-audio-owner")
    try:
        await adapter.MyFunctions.listen(stop, supplied)
        assert adapter._shared_audio_worker is None and adapter._shared_audio_users == 0
        assert not supplied._closed
        assert await supplied.submit(lambda: "reusable") == "reusable"
    finally:
        supplied.shutdown()


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda module: module.__name__)
async def test_supplied_abandoned_worker_owns_audio_until_completion(
    adapter: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_adapter(adapter, monkeypatch)
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    finished = asyncio.Event()
    release = threading.Event()
    supplied = LegacyWorker("abandoned-audio-owner")
    other = LegacyWorker("next-audio-owner")
    worker, lease = adapter._audio_worker_for_call(supplied)

    def capture() -> None:
        loop.call_soon_threadsafe(started.set)
        if not release.wait(5):
            raise TimeoutError("capture gate was not released")

    task = asyncio.create_task(worker.submit(capture))
    try:
        await asyncio.wait_for(started.wait(), 2)
        operation = worker._active
        assert operation is not None
        operation.result.add_done_callback(lambda _: loop.call_soon_threadsafe(finished.set))
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        adapter._release_audio_worker(worker, lease)
        assert adapter._shared_audio_worker is supplied and supplied.busy
        with pytest.raises(WorkerBusyError):
            adapter._audio_worker_for_call(other)
        release.set()
        await asyncio.wait_for(finished.wait(), 2)
        replacement, replacement_lease = adapter._audio_worker_for_call(other)
        assert replacement is other
        adapter._release_audio_worker(replacement, replacement_lease)
        assert adapter._shared_audio_worker is None
    finally:
        release.set()
        supplied.shutdown()
        other.shutdown()


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda module: module.__name__)
@pytest.mark.parametrize("initial_recorded", (False, True))
async def test_record_to_file_preserves_listener_turn_gate(
    adapter: ModuleType, initial_recorded: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configure_adapter(adapter, monkeypatch)
    adapter.recorded = initial_recorded
    path = tmp_path / "recorded.wav"

    async def color(*args: Any) -> None:
        return None

    def write_capture(filename: str, *args: Any, **kwargs: Any) -> None:
        Path(filename).write_bytes(b"completed audio")

    monkeypatch.setattr(adapter.MyFunctions, "baseCol", color)
    if adapter is windows_buddy2:
        monkeypatch.setattr(adapter, "write_wav", write_capture)
        await adapter.MyFunctions.record_to_file(str(path), 2, [1, 2])
    else:
        monkeypatch.setattr(adapter, "_capture_to_path", write_capture)
        await adapter.MyFunctions.record_to_file(str(path))
    assert path.read_bytes() == b"completed audio"
    assert adapter.recorded is initial_recorded and not adapter.recording
    assert adapter._shared_audio_worker is None


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda module: module.__name__)
async def test_listener_exits_when_audio_worker_is_closed(
    adapter: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_adapter(adapter, monkeypatch)
    monkeypatch.setattr(adapter, "keyboard", SimpleNamespace(is_pressed=lambda key: True))
    colors: list[tuple[int, ...]] = []

    async def color(*rgb: int) -> None:
        colors.append(rgb)

    async def closed(*args: Any, **kwargs: Any) -> Any:
        raise WorkerClosedError("closed")

    monkeypatch.setattr(adapter.MyFunctions, "baseCol", color)
    monkeypatch.setattr(adapter, "submit_until_stopped", closed)
    await asyncio.wait_for(adapter.MyFunctions.listen(), 2)
    assert colors == [(0, 8, 0)]
    assert adapter.transcript_queue.poll() is None and adapter._shared_audio_worker is None


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda module: module.__name__)
async def test_external_stop_before_idle_led_prevents_led_and_publication(
    adapter: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_adapter(adapter, monkeypatch)
    stop = threading.Event()
    monkeypatch.setattr(adapter, "keyboard", SimpleNamespace(is_pressed=lambda key: True))
    monkeypatch.setattr(adapter, "_capture_operation", lambda *args: {"text": "ignored"})
    colors: list[tuple[int, ...]] = []

    async def color(*rgb: int) -> None:
        colors.append(rgb)

    async def stop_before_idle(seconds: float) -> None:
        stop.set()

    monkeypatch.setattr(adapter.MyFunctions, "baseCol", color)
    monkeypatch.setattr(adapter.MyFunctions, "picoh_wait", stop_before_idle)
    await asyncio.wait_for(adapter.MyFunctions.listen(capture_stop=stop), 2)
    assert colors == [(0, 8, 0)]
    assert adapter.transcript_queue.poll() is None and adapter.lastTranscription == "before"


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda module: module.__name__)
async def test_cancel_after_completed_idle_led_cannot_publish(
    adapter: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_adapter(adapter, monkeypatch)
    reset_default_hardware_executor()
    executor = get_default_hardware_executor()
    loop = asyncio.get_running_loop()
    reached = asyncio.Event()
    finished = asyncio.Event()
    release = threading.Event()
    colors: list[tuple[int, ...]] = []
    capture_stop = threading.Event()

    def hook(operation: Any) -> None:
        if operation.args == (0, 0, 5):
            loop.call_soon_threadsafe(reached.set)
            if not release.wait(5):
                raise TimeoutError("idle LED notification gate was not released")
            loop.call_soon_threadsafe(finished.set)

    async def no_wait(seconds: float) -> None:
        return None

    monkeypatch.setattr(adapter, "keyboard", SimpleNamespace(is_pressed=lambda key: True))
    monkeypatch.setattr(adapter, "_capture_operation", lambda *args: {"text": "ignored"})
    monkeypatch.setattr(
        adapter, "picoh", SimpleNamespace(setBaseColour=lambda *c: colors.append(c))
    )
    monkeypatch.setattr(adapter.MyFunctions, "picoh_wait", no_wait)
    executor._before_completion_notify_hook = hook
    listener = asyncio.create_task(adapter.MyFunctions.listen(capture_stop=capture_stop))
    try:
        await asyncio.wait_for(reached.wait(), 2)
        listener.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(listener, 2)
        assert colors == [(0, 8, 0), (0, 0, 5)]
        assert capture_stop.is_set() and adapter.transcript_queue.poll() is None
        assert adapter.lastTranscription == "before"
    finally:
        release.set()
        await asyncio.wait_for(finished.wait(), 2)
        reset_default_hardware_executor()


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda module: module.__name__)
async def test_completed_speech_at_timeout_preserves_physical_success(
    adapter: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_adapter(adapter, monkeypatch)
    reset_default_hardware_executor()
    executor = get_default_hardware_executor()
    loop = asyncio.get_running_loop()
    reached = asyncio.Event()
    finished = asyncio.Event()
    release = threading.Event()
    speech: list[str] = []
    waits: list[float] = []

    def say(text: str) -> None:
        speech.append(text)

    def hook(operation: Any) -> None:
        if operation.func is say:
            loop.call_soon_threadsafe(reached.set)
            if not release.wait(5):
                raise TimeoutError("speech notification gate was not released")
            loop.call_soon_threadsafe(finished.set)

    async def color(*args: int) -> None:
        return None

    async def wait(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(adapter, "picoh", SimpleNamespace(say=say))
    monkeypatch.setattr(adapter.MyFunctions, "baseCol", color)
    monkeypatch.setattr(adapter.MyFunctions, "picoh_wait", wait)
    executor._before_completion_notify_hook = hook
    waiter = asyncio.create_task(asyncio.wait_for(adapter.MyFunctions.reply("hello"), 0.1))
    try:
        await asyncio.wait_for(reached.wait(), 2)
        assert await asyncio.wait_for(waiter, 2) is None
        assert speech == ["hello"] and waits == [0.1]
        assert (adapter.priorReplyMessage, adapter.lastReplyMessage) == ("before reply", "hello")
    finally:
        release.set()
        await asyncio.wait_for(finished.wait(), 2)
        reset_default_hardware_executor()


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda module: module.__name__)
async def test_windows_sigint_fallback_wakes_loop_and_escalates(
    adapter: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    handlers: list[Any] = []
    old_handler = object()

    def unsupported(*args: Any) -> None:
        raise NotImplementedError

    def install(signum: int, handler: Any) -> None:
        assert signum == signal.SIGINT
        handlers.append(handler)

    monkeypatch.setattr(loop, "add_signal_handler", unsupported)
    monkeypatch.setattr(adapter.signal, "getsignal", lambda signum: old_handler)
    monkeypatch.setattr(adapter.signal, "signal", install)
    registered_loop, previous = adapter._install_runtime_sigint(stop)
    try:
        assert registered_loop is None and previous is old_handler
        handlers[0](signal.SIGINT, None)
        await asyncio.wait_for(stop.wait(), 2)
        with pytest.raises(KeyboardInterrupt):
            handlers[0](signal.SIGINT, None)
    finally:
        adapter._restore_runtime_sigint(registered_loop, previous)
    assert handlers[-1] is old_handler


async def test_root_startup_yields_and_stops_before_follow_on_actions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configure_adapter(buddy1, monkeypatch)
    reset_default_hardware_executor()
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    released = threading.Event()
    heartbeat = asyncio.Event()
    stop = asyncio.Event()
    actions: list[str] = []

    def reset() -> None:
        actions.append("reset")
        loop.call_soon_threadsafe(entered.set)
        if not released.wait(5):
            raise TimeoutError("startup driver was not released")

    device = SimpleNamespace(
        reset=reset,
        wait=lambda seconds: actions.append("wait"),
        setEyeShape=lambda shape: actions.append("shape"),
        say=lambda text: actions.append("say"),
    )
    server = SimpleNamespace(stop=lambda: asyncio.sleep(0))
    monkeypatch.setattr(buddy1, "picoh", device)
    task = asyncio.create_task(buddy1.main(server=server, stop_event=stop))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        loop.call_soon(heartbeat.set)
        await asyncio.wait_for(heartbeat.wait(), 2)
        stop.set()
        released.set()
        await asyncio.wait_for(task, 2)
        assert actions == ["reset"]
    finally:
        stop.set()
        released.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        reset_default_hardware_executor()


async def test_windows_buddy2_reentry_restores_listener(monkeypatch: pytest.MonkeyPatch) -> None:
    configure_adapter(windows_buddy2, monkeypatch)
    monkeypatch.setattr(windows_buddy2, "firstLoop", False, raising=False)
    seen: list[bool] = []

    async def no_hardware(*args: Any) -> None:
        return None

    async def listener(stop: asyncio.Event, *args: Any) -> None:
        seen.append(windows_buddy2.listening)
        stop.set()

    async def waiting(stop: asyncio.Event, *args: Any) -> None:
        await stop.wait()

    async def start_server(*args: Any) -> None:
        await windows_buddy2._runtime_stop_event.wait()

    monkeypatch.setattr(windows_buddy2, "run_hardware_op", no_hardware)
    monkeypatch.setattr(windows_buddy2, "start_server", start_server)
    monkeypatch.setattr(windows_buddy2.MyFunctions, "listen", listener)
    for name in ("blinkLids", "randomLook", "randomNod", "randomTurn"):
        monkeypatch.setattr(windows_buddy2.MyFunctions, name, waiting)
    server = SimpleNamespace(stop=lambda: asyncio.sleep(0))
    for _ in range(2):
        await asyncio.wait_for(windows_buddy2.main(server=server), 2)
        windows_buddy2.listening = False
    assert seen == [True, True]


@pytest.mark.parametrize("failure", ("reset", "brightness", "shape", "say"))
async def test_windows_buddy2_disconnection_keeps_runtime_available(
    failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_adapter(windows_buddy2, monkeypatch)
    monkeypatch.setattr(windows_buddy2, "firstLoop", True, raising=False)
    stop = asyncio.Event()
    listener_started = asyncio.Event()
    actions: list[str] = []
    device = SimpleNamespace(
        reset=lambda: None,
        setEyeBrightness=lambda value: None,
        setEyeShape=lambda value: None,
        say=lambda text: None,
    )
    names = {
        device.reset: "reset",
        device.setEyeBrightness: "brightness",
        device.setEyeShape: "shape",
        device.say: "say",
    }

    async def run_hardware(operation: Any, *args: Any) -> None:
        action = names[operation]
        actions.append(action)
        if action == failure:
            raise OSError("disconnected")

    async def skip_delay(stop_event: asyncio.Event | None, delay: float) -> bool:
        return stop_event is not None and stop_event.is_set()

    async def listener(*args: Any) -> None:
        listener_started.set()
        await stop.wait()

    async def waiting(*args: Any) -> None:
        await stop.wait()

    monkeypatch.setattr(windows_buddy2, "picoh", device)
    monkeypatch.setattr(windows_buddy2, "run_hardware_op", run_hardware)
    monkeypatch.setattr(windows_buddy2, "wait_for_motion", skip_delay)
    monkeypatch.setattr(windows_buddy2, "start_server", waiting)
    monkeypatch.setattr(windows_buddy2.MyFunctions, "listen", listener)
    for name in ("blinkLids", "randomLook", "randomNod", "randomTurn"):
        monkeypatch.setattr(windows_buddy2.MyFunctions, name, waiting)
    server = SimpleNamespace(stop=lambda: asyncio.sleep(0))
    task = asyncio.create_task(windows_buddy2.main(server=server, stop_event=stop))
    try:
        await asyncio.wait_for(listener_started.wait(), 2)
        expected = ["reset", "brightness", "shape", "say"]
        assert actions == expected[: expected.index(failure) + 1]
        assert not windows_buddy2.listening
        assert not windows_buddy2.moving and not windows_buddy2.blinking
        assert not task.done()
    finally:
        stop.set()
        await asyncio.wait_for(task, 2)


async def test_windows_buddy2_startup_delay_wakes_on_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    configure_adapter(windows_buddy2, monkeypatch)
    monkeypatch.setattr(windows_buddy2, "firstLoop", True, raising=False)
    stop = asyncio.Event()
    waiting = asyncio.Event()
    actions: list[str] = []
    device = SimpleNamespace(
        reset=lambda: None,
        setEyeBrightness=lambda value: None,
        setEyeShape=lambda value: None,
        say=lambda text: None,
    )
    original_wait = windows_buddy2.wait_for_motion

    async def run_hardware(operation: Any, *args: Any) -> None:
        actions.append("reset" if operation is device.reset else "later")

    async def observe_wait(stop_event: asyncio.Event | None, delay: float) -> bool:
        waiting.set()
        return await original_wait(stop_event, delay)

    monkeypatch.setattr(windows_buddy2, "picoh", device)
    monkeypatch.setattr(windows_buddy2, "run_hardware_op", run_hardware)
    monkeypatch.setattr(windows_buddy2, "wait_for_motion", observe_wait)
    server = SimpleNamespace(stop=lambda: asyncio.sleep(0))
    task = asyncio.create_task(windows_buddy2.main(server=server, stop_event=stop))
    try:
        await asyncio.wait_for(waiting.wait(), 2)
        stop.set()
        await asyncio.wait_for(task, 2)
        assert actions == ["reset"]
    finally:
        stop.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
