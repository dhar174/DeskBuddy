"""Cancellation contracts at the audio worker's result-delivery boundary."""

from __future__ import annotations

import asyncio
import threading
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

import buddy1
from deskbuddy import legacy_worker
from deskbuddy.legacy_audio import submit_until_stopped
from deskbuddy.legacy_worker import LegacyWorker
from transport.transcripts import TranscriptQueue
from windows import buddy1 as windows_buddy1
from windows import buddy2 as windows_buddy2


class CancelParentOnWaiterCleanup(asyncio.Event):
    """Cancel the parent as soon as its private stop waiter finishes."""

    def __init__(self) -> None:
        super().__init__()
        self.waiter_started = asyncio.Event()
        self.parent: asyncio.Task[Any] | None = None

    async def wait(self) -> bool:
        waiter = asyncio.current_task()
        assert waiter is not None
        assert self.parent is not None
        waiter.add_done_callback(lambda _: self.parent.cancel())
        self.waiter_started.set()
        return await super().wait()


class StopOnWaiterCleanup(asyncio.Event):
    async def wait(self) -> bool:
        waiter = asyncio.current_task()
        assert waiter is not None
        waiter.add_done_callback(lambda _: self.set())
        return await super().wait()


class GatedCapture:
    def __init__(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.entered = asyncio.Event()
        self.release = threading.Event()
        self.tokens: list[Any] = []

    def __call__(self, token: Any = None, *_: Any) -> dict[str, str]:
        self.tokens.append(token)
        self.loop.call_soon_threadsafe(self.entered.set)
        if not self.release.wait(10):
            raise AssertionError("capture was not released")
        return {"text": "abandoned transcript"}


@pytest.mark.parametrize("use_default_executor", [False, True], ids=["thread", "executor"])
@pytest.mark.parametrize("audio", [False, True], ids=["direct", "capture"])
async def test_cancel_request_precedes_thread_entry(
    use_default_executor: bool, audio: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = LegacyWorker("entry", use_default_executor=use_default_executor)
    worker.start()
    loop = asyncio.get_running_loop()
    at_entry = asyncio.Event()
    release = threading.Event()
    finished = threading.Event()
    touched = threading.Event()
    token = threading.Event()
    original = legacy_worker._Operation.run

    def gated(job: Any, operation: Any) -> None:
        loop.call_soon_threadsafe(at_entry.set)
        if not release.wait(5):
            raise AssertionError("entry gate timed out")
        original(job, operation)
        finished.set()

    monkeypatch.setattr(legacy_worker._Operation, "run", gated)
    if audio:
        call = submit_until_stopped(
            worker, touched.set, stop_event=asyncio.Event(), capture_stop=token
        )
    else:
        call = worker.submit(touched.set, stop=token)
    caller = asyncio.create_task(call)
    try:
        await asyncio.wait_for(at_entry.wait(), 5)
        assert caller.cancel()
        # Let the worker race ahead of the event loop's cancellation handler.
        release.set()
        assert finished.wait(5)
        with pytest.raises(asyncio.CancelledError):
            await caller
        assert token.is_set()
        assert not touched.is_set()
        assert await worker.submit(lambda: "fresh") == "fresh"
    finally:
        release.set()
        worker.shutdown()


def configure_listener(adapter: ModuleType, monkeypatch: pytest.MonkeyPatch) -> TranscriptQueue:
    queue = TranscriptQueue(max_payload_size=65_536, secret="audio-test-secret")
    keyboard = SimpleNamespace(is_pressed=lambda key: key == "space")
    monkeypatch.setattr(adapter, "keyboard", keyboard)
    monkeypatch.setattr(adapter, "listening", True)
    monkeypatch.setattr(adapter, "recording", False, raising=False)
    monkeypatch.setattr(adapter, "recorded", False, raising=False)
    monkeypatch.setattr(adapter, "result", None, raising=False)
    monkeypatch.setattr(adapter, "lastTranscription", "previous")
    monkeypatch.setattr(adapter, "priorTranscription", "earlier")
    monkeypatch.setattr(adapter, "transcript_queue", queue)
    monkeypatch.setattr(adapter, "_shared_audio_worker", None)
    monkeypatch.setattr(adapter, "_shared_audio_users", 0)
    monkeypatch.setattr(adapter, "_shared_audio_worker_owned", False)

    async def no_op(*args: Any, **kwargs: Any) -> None:
        pass

    monkeypatch.setattr(adapter.MyFunctions, "baseCol", no_op)
    monkeypatch.setattr(adapter.MyFunctions, "picoh_wait", no_op)
    return queue


@pytest.mark.parametrize("use_default_executor", [False, True], ids=["thread", "executor"])
async def test_cancel_during_stop_waiter_cleanup_discards_worker_result(
    use_default_executor: bool,
) -> None:
    worker = LegacyWorker("delivery-boundary", use_default_executor=use_default_executor)
    worker.start()
    stop = CancelParentOnWaiterCleanup()
    capture_stop = threading.Event()
    capture = GatedCapture()
    parent = asyncio.create_task(
        submit_until_stopped(worker, capture, stop_event=stop, capture_stop=capture_stop)
    )
    stop.parent = parent
    try:
        await asyncio.wait_for(capture.entered.wait(), 5)
        await asyncio.wait_for(stop.waiter_started.wait(), 5)
        capture.release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(parent, 5)
        assert parent.cancelled()
        assert capture_stop.is_set()
        assert await asyncio.wait_for(worker.submit(lambda: "fresh"), 5) == "fresh"
    finally:
        capture.release.set()
        if not parent.done():
            parent.cancel()
            await asyncio.gather(parent, return_exceptions=True)
        worker.shutdown()


@pytest.mark.parametrize("adapter", [buddy1, windows_buddy1, windows_buddy2])
@pytest.mark.parametrize("use_default_executor", [False, True], ids=["thread", "executor"])
async def test_listener_cancelled_during_waiter_cleanup_cannot_publish(
    adapter: ModuleType, use_default_executor: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = LegacyWorker("listener-delivery", use_default_executor=use_default_executor)
    stop = CancelParentOnWaiterCleanup()
    audio_stop = threading.Event()
    capture = GatedCapture()
    queue = configure_listener(adapter, monkeypatch)
    monkeypatch.setattr(adapter, "_capture_operation", capture)
    original_publish = adapter.MyFunctions.send_response

    async def publish_and_stop(text: str) -> None:
        await original_publish(text)
        stop.set()

    monkeypatch.setattr(adapter.MyFunctions, "send_response", publish_and_stop)
    listener = asyncio.create_task(adapter.MyFunctions.listen(stop, worker, audio_stop))
    fresh_listener: asyncio.Task[Any] | None = None
    stop.parent = listener
    try:
        await asyncio.wait_for(capture.entered.wait(), 5)
        await asyncio.wait_for(stop.waiter_started.wait(), 5)
        capture.release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(listener, 5)
        assert listener.cancelled()
        assert len(capture.tokens) == 1 and capture.tokens[0].is_set()
        assert audio_stop.is_set()
        assert adapter.lastTranscription == "previous"
        assert adapter.priorTranscription == "earlier"
        assert adapter.recording is False and adapter.recorded is False
        assert adapter.result is None and adapter.listening is False
        assert queue.poll() is None

        fresh_stop = asyncio.Event()

        async def publish_fresh(text: str) -> None:
            await original_publish(text)
            fresh_stop.set()

        monkeypatch.setattr(adapter, "listening", True)
        monkeypatch.setattr(adapter, "_capture_operation", lambda *_: {"text": "fresh"})
        monkeypatch.setattr(adapter.MyFunctions, "send_response", publish_fresh)
        fresh_listener = asyncio.create_task(adapter.MyFunctions.listen(fresh_stop, worker))
        await asyncio.wait_for(fresh_listener, 5)
        assert adapter.lastTranscription == "fresh"
        assert adapter.priorTranscription == "previous"
        queued = queue.poll()
        assert queued is not None and queued["text"] == "fresh"
    finally:
        capture.release.set()
        stop.set()
        if not listener.done():
            listener.cancel()
            await asyncio.gather(listener, return_exceptions=True)
        if fresh_listener is not None and not fresh_listener.done():
            fresh_listener.cancel()
            await asyncio.gather(fresh_listener, return_exceptions=True)
        adapter._shutdown_runtime_audio_worker(worker)


@pytest.mark.parametrize("adapter", [buddy1, windows_buddy1, windows_buddy2])
@pytest.mark.parametrize("use_default_executor", [False, True], ids=["thread", "executor"])
async def test_listener_runtime_stop_wins_concurrent_completion(
    adapter: ModuleType, use_default_executor: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = LegacyWorker("listener-stop-race", use_default_executor=use_default_executor)
    queue = configure_listener(adapter, monkeypatch)
    capture_tokens: list[Any] = []
    completion_pending = asyncio.Event()
    pending_jobs: list[Any] = []
    complete = worker._complete

    def capture(token: Any, *_: Any) -> dict[str, str]:
        capture_tokens.append(token)
        return {"text": "must be discarded"}

    def hold_completion(job: Any) -> None:
        pending_jobs.append(job)
        completion_pending.set()

    monkeypatch.setattr(adapter, "_capture_operation", capture)
    monkeypatch.setattr(worker, "_complete", hold_completion)
    stop = asyncio.Event()
    audio_stop = threading.Event()
    listener = asyncio.create_task(adapter.MyFunctions.listen(stop, worker, audio_stop))
    try:
        await asyncio.wait_for(completion_pending.wait(), 5)
        stop.set()
        complete(pending_jobs.pop())
        monkeypatch.setattr(worker, "_complete", complete)
        await asyncio.wait_for(listener, 5)
        assert len(capture_tokens) == 1 and capture_tokens[0].is_set()
        assert audio_stop.is_set()
        assert adapter.lastTranscription == "previous"
        assert adapter.priorTranscription == "earlier"
        assert adapter.recording is False and adapter.recorded is False
        assert adapter.result is None and adapter.listening is False
        assert queue.poll() is None
    finally:
        stop.set()
        if not listener.done():
            listener.cancel()
            await asyncio.gather(listener, return_exceptions=True)
        adapter._shutdown_runtime_audio_worker(worker)


@pytest.mark.parametrize("use_default_executor", [False, True], ids=["thread", "executor"])
@pytest.mark.parametrize("fails", [False, True], ids=["success", "failure"])
async def test_stop_arriving_during_waiter_cleanup_discards_result(
    use_default_executor: bool,
    fails: bool,
) -> None:
    worker = LegacyWorker("cleanup-stop", use_default_executor=use_default_executor)
    worker.start()
    stop = StopOnWaiterCleanup()
    capture_stop = threading.Event()

    def complete() -> str:
        if fails:
            raise RuntimeError("capture failed during shutdown")
        return "completed"

    try:
        result = await asyncio.wait_for(
            submit_until_stopped(worker, complete, stop_event=stop, capture_stop=capture_stop),
            5,
        )
        assert result == (False, None)
        assert capture_stop.is_set()
        assert await asyncio.wait_for(worker.submit(lambda: "fresh"), 5) == "fresh"
    finally:
        worker.shutdown()


@pytest.mark.parametrize("use_default_executor", [False, True], ids=["thread", "executor"])
async def test_stopped_attempt_never_submits_and_live_errors_propagate(
    use_default_executor: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = LegacyWorker("stopped-at-entry", use_default_executor=use_default_executor)
    worker.start()
    stop = asyncio.Event()
    token = threading.Event()
    submitted = []
    submit = worker.submit

    async def observe(*args: Any, **kwargs: Any) -> Any:
        submitted.append(True)
        return await submit(*args, **kwargs)

    def fail() -> None:
        raise RuntimeError("live failure")

    monkeypatch.setattr(worker, "submit", observe)
    try:
        stop.set()
        assert await submit_until_stopped(worker, fail, stop_event=stop, capture_stop=token) == (
            False,
            None,
        )
        assert token.is_set() and not submitted
        stop.clear()
        assert await submit_until_stopped(worker, fail, stop_event=stop, capture_stop=token) == (
            False,
            None,
        )
        assert not submitted
        token.clear()
        with pytest.raises(RuntimeError, match="live failure"):
            await submit_until_stopped(worker, fail, stop_event=stop, capture_stop=token)
        assert submitted == [True]
    finally:
        worker.shutdown()


@pytest.mark.parametrize("use_default_executor", [False, True], ids=["thread", "executor"])
@pytest.mark.parametrize("cancel_parent", [False, True], ids=["stop", "cancel"])
async def test_stop_at_queued_capture_admission_prevents_launch(
    use_default_executor: bool, cancel_parent: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = LegacyWorker("queued-stop", use_default_executor=use_default_executor)
    worker.start()
    first = GatedCapture()
    owner = asyncio.create_task(worker.submit(first))
    stop = asyncio.Event()
    token = threading.Event()
    waiting = asyncio.Event()
    launched = []
    launch = worker._launch
    complete = worker._complete
    submit = worker.submit

    async def observe_admission(*args: Any, **kwargs: Any) -> Any:
        waiting.set()
        return await submit(*args, **kwargs)

    def stop_on_release(job: Any) -> None:
        complete(job)
        if cancel_parent:
            queued.cancel()
        else:
            stop.set()

    def record_launch(*args: Any) -> None:
        launched.append(True)
        launch(*args)

    try:
        await asyncio.wait_for(first.entered.wait(), 5)
        monkeypatch.setattr(worker, "_complete", stop_on_release)
        monkeypatch.setattr(worker, "_launch", record_launch)
        monkeypatch.setattr(worker, "submit", observe_admission)
        queued = asyncio.create_task(
            submit_until_stopped(worker, lambda: "stale", stop_event=stop, capture_stop=token)
        )
        await asyncio.wait_for(waiting.wait(), 5)
        first.release.set()
        await asyncio.wait_for(owner, 5)
        if cancel_parent:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(queued, 5)
        else:
            assert await asyncio.wait_for(queued, 5) == (False, None)
        assert token.is_set() and not launched
        assert await worker.submit(lambda: "fresh") == "fresh"
    finally:
        first.release.set()
        worker.shutdown()


@pytest.mark.parametrize("use_default_executor", [False, True], ids=["thread", "executor"])
async def test_running_cancellation_signals_before_waiter_cleanup_finishes(
    use_default_executor: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    class SlowStopWaiter(asyncio.Event):
        def __init__(self) -> None:
            super().__init__()
            self.waiter_started = asyncio.Event()
            self.cleanup_started = asyncio.Event()
            self.release_cleanup = asyncio.Event()

        async def wait(self) -> bool:
            self.waiter_started.set()
            try:
                return await super().wait()
            except asyncio.CancelledError:
                self.cleanup_started.set()
                await self.release_cleanup.wait()
                raise

    worker = LegacyWorker("running-cancel", use_default_executor=use_default_executor)
    worker.start()
    completed = asyncio.Event()
    complete = worker._complete

    def track_completion(job: Any) -> None:
        complete(job)
        completed.set()

    monkeypatch.setattr(worker, "_complete", track_completion)
    stop = SlowStopWaiter()
    capture_stop = threading.Event()
    capture = GatedCapture()
    parent = asyncio.create_task(
        submit_until_stopped(worker, capture, stop_event=stop, capture_stop=capture_stop)
    )
    try:
        await asyncio.wait_for(capture.entered.wait(), 5)
        await asyncio.wait_for(stop.waiter_started.wait(), 5)
        parent.cancel()
        await asyncio.wait_for(stop.cleanup_started.wait(), 5)
        assert capture_stop.is_set()
        assert worker.busy
        stop.release_cleanup.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(parent, 5)
        assert worker.busy and worker.abandoned
        capture.release.set()
        await asyncio.wait_for(completed.wait(), 5)
        assert await asyncio.wait_for(worker.submit(lambda: "fresh"), 5) == "fresh"
    finally:
        capture.release.set()
        stop.release_cleanup.set()
        if not parent.done():
            parent.cancel()
            await asyncio.gather(parent, return_exceptions=True)
        worker.shutdown()


@pytest.mark.parametrize("use_default_executor", [False, True], ids=["thread", "executor"])
async def test_runtime_stop_wins_when_completion_is_also_ready(
    use_default_executor: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = LegacyWorker("simultaneous-stop", use_default_executor=use_default_executor)
    worker.start()
    completion_pending = asyncio.Event()
    pending_jobs: list[Any] = []
    complete = worker._complete

    def hold_completion(job: Any) -> None:
        pending_jobs.append(job)
        completion_pending.set()

    monkeypatch.setattr(worker, "_complete", hold_completion)
    stop = asyncio.Event()
    capture_stop = threading.Event()
    parent = asyncio.create_task(
        submit_until_stopped(
            worker, lambda: "completed", stop_event=stop, capture_stop=capture_stop
        )
    )
    try:
        await asyncio.wait_for(completion_pending.wait(), 5)
        stop.set()
        complete(pending_jobs.pop())
        monkeypatch.setattr(worker, "_complete", complete)
        assert await asyncio.wait_for(parent, 5) == (False, None)
        assert capture_stop.is_set()
        assert await asyncio.wait_for(worker.submit(lambda: "fresh"), 5) == "fresh"
    finally:
        if not parent.done():
            parent.cancel()
            await asyncio.gather(parent, return_exceptions=True)
        worker.shutdown()
