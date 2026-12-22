"""Runtime supervision and cancellation tests for optional robot motion."""

from __future__ import annotations

import asyncio
import logging
import threading
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

import buddy1
from transport import RobotClient, TransportConfig
from transport.hardware import get_default_hardware_executor, reset_default_hardware_executor
from transport.protocol import TransportError, TransportErrorCode
from windows import buddy1 as windows_buddy1
from windows import buddy2 as windows_buddy2

ADAPTERS = (buddy1, windows_buddy1, windows_buddy2)
MOTIONS = ("blinkLids", "randomLook", "randomNod", "randomTurn")


def prepare_startup(adapter: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    if adapter is buddy1:
        monkeypatch.setattr(adapter, "init_hardware", lambda *args: None)
    if adapter is windows_buddy2:

        async def no_hardware(*args: Any, **kwargs: Any) -> None:
            return None

        monkeypatch.setattr(adapter, "run_hardware_op", no_hardware)
        monkeypatch.setattr(adapter, "firstLoop", False, raising=False)


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda module: module.__name__)
@pytest.mark.parametrize("failure", ("driver", "unresolved"))
async def test_failed_optional_motion_is_retired_and_server_stays_responsive(
    adapter: ModuleType,
    failure: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    prepare_startup(adapter, monkeypatch)
    stop = asyncio.Event()
    server_started = asyncio.Event()
    listener_started = asyncio.Event()
    motion_started = asyncio.Event()
    failed_motion: asyncio.Task[Any] | None = None
    attempts = 0

    async def listener(*args: Any, **kwargs: Any) -> None:
        listener_started.set()
        await stop.wait()

    async def failed(*args: Any, **kwargs: Any) -> None:
        nonlocal attempts, failed_motion
        attempts += 1
        failed_motion = asyncio.current_task()
        await server_started.wait()
        motion_started.set()
        if failure == "unresolved":
            raise TransportError(
                TransportErrorCode.EXECUTION_OUTCOME_UNKNOWN, "controlled unresolved operation"
            )
        raise OSError("controlled motion driver failure")

    async def waiting(*args: Any, **kwargs: Any) -> None:
        await stop.wait()

    monkeypatch.setattr(adapter.MyFunctions, "listen", listener)
    monkeypatch.setattr(adapter.MyFunctions, "blinkLids", failed)
    for name in MOTIONS[1:]:
        monkeypatch.setattr(adapter.MyFunctions, name, waiting)
    config = TransportConfig(host="127.0.0.1", port=0, secret="motion-loopback-test-secret")
    server = adapter.create_robot_server(config)
    original_start = server.start

    async def start_server() -> None:
        await original_start()
        server_started.set()

    monkeypatch.setattr(server, "start", start_server)
    caplog.set_level(logging.ERROR)
    main = asyncio.create_task(adapter.main(config, server, stop))
    try:
        await asyncio.wait_for(listener_started.wait(), 2)
        await asyncio.wait_for(motion_started.wait(), 2)
        assert failed_motion is not None
        result = await asyncio.gather(failed_motion, return_exceptions=True)
        assert isinstance(result[0], OSError if failure == "driver" else TransportError)
        async with RobotClient(config.with_overrides(port=server.port)) as client:
            response = await client.request("ping", {})
        assert response.ok and response.result == "Hello"
        assert not main.done() and not stop.is_set()
        assert attempts == 1
        expected_message = (
            "controlled motion driver failure"
            if failure == "driver"
            else "controlled unresolved operation"
        )
        assert expected_message in caplog.text
    finally:
        stop.set()
        await asyncio.wait_for(asyncio.gather(main, return_exceptions=True), 2)
        await server.stop()
    assert not server._is_running


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda module: module.__name__)
async def test_listener_failure_still_stops_runtime(
    adapter: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare_startup(adapter, monkeypatch)
    stop = asyncio.Event()
    server_started = asyncio.Event()

    async def listener(*args: Any, **kwargs: Any) -> None:
        await server_started.wait()
        raise RuntimeError("controlled listener failure")

    async def waiting(*args: Any, **kwargs: Any) -> None:
        await stop.wait()

    monkeypatch.setattr(adapter.MyFunctions, "listen", listener)
    for name in MOTIONS:
        monkeypatch.setattr(adapter.MyFunctions, name, waiting)
    config = TransportConfig(host="127.0.0.1", port=0, secret="motion-loopback-test-secret")
    server = adapter.create_robot_server(config)
    original_start = server.start

    async def start_server() -> None:
        await original_start()
        server_started.set()

    monkeypatch.setattr(server, "start", start_server)
    try:
        with pytest.raises(RuntimeError, match="controlled listener failure"):
            await asyncio.wait_for(adapter.main(config, server, stop), 2)
        assert stop.is_set() and not server._is_running
    finally:
        stop.set()
        await server.stop()


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda module: module.__name__)
async def test_server_failure_still_stops_runtime(
    adapter: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare_startup(adapter, monkeypatch)
    stop = asyncio.Event()
    listener_started = asyncio.Event()

    async def listener(*args: Any, **kwargs: Any) -> None:
        listener_started.set()
        await stop.wait()

    async def failed_server(*args: Any, **kwargs: Any) -> None:
        await listener_started.wait()
        raise RuntimeError("controlled server failure")

    async def waiting(*args: Any, **kwargs: Any) -> None:
        await stop.wait()

    monkeypatch.setattr(adapter.MyFunctions, "listen", listener)
    monkeypatch.setattr(adapter, "start_server", failed_server)
    for name in MOTIONS:
        monkeypatch.setattr(adapter.MyFunctions, name, waiting)
    config = TransportConfig(host="127.0.0.1", port=0, secret="motion-loopback-test-secret")
    server = adapter.create_robot_server(config)
    try:
        with pytest.raises(RuntimeError, match="controlled server failure"):
            await asyncio.wait_for(adapter.main(config, server, stop), 2)
        assert stop.is_set() and not server._is_running
    finally:
        stop.set()
        await server.stop()


class ImmediateSleeps:
    """Keep the test focused on the hardware completion boundary."""

    def __getattr__(self, name: str) -> Any:
        return getattr(asyncio, name)

    async def sleep(self, seconds: float) -> None:
        return None


async def immediate_motion_wait(stop: asyncio.Event | None, delay: float) -> bool:
    return stop is not None and stop.is_set()


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda module: module.__name__)
@pytest.mark.parametrize("method", MOTIONS)
async def test_completed_motion_with_pending_cancellation_stops_before_next_action(
    adapter: ModuleType, method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    reset_default_hardware_executor()
    executor = get_default_hardware_executor()
    loop = asyncio.get_running_loop()
    reached = asyncio.Event()
    released = threading.Event()
    moves: list[tuple[Any, ...]] = []
    dispatches = 0

    def before_notify(operation: Any) -> None:
        loop.call_soon_threadsafe(reached.set)
        if not released.wait(5):
            raise TimeoutError("motion notification gate was not released")

    async def monitored(operation: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal dispatches
        dispatches += 1
        if dispatches > 1:
            raise AssertionError("a subsequent motion was dispatched")
        return await executor.execute(operation, *args, **kwargs)

    monkeypatch.setattr(adapter, "asyncio", ImmediateSleeps())
    monkeypatch.setattr(adapter, "wait_for_motion", immediate_motion_wait)
    monkeypatch.setattr(adapter, "moving", True)
    monkeypatch.setattr(adapter, "blinking", True)
    monkeypatch.setattr(adapter, "listening", False)
    monkeypatch.setattr(adapter, "picoh", SimpleNamespace(move=lambda *args: moves.append(args)))
    monkeypatch.setattr(
        adapter, "run_hardware_op" if adapter is windows_buddy2 else "run_hardware_sync", monitored
    )
    executor._before_completion_notify_hook = before_notify
    task = asyncio.create_task(getattr(adapter.MyFunctions, method)())
    try:
        await asyncio.wait_for(reached.wait(), 2)
        task.cancel()
        outcome = (await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 2))[0]
        assert isinstance(outcome, asyncio.CancelledError)
        assert task.cancelled() and dispatches == 1 and len(moves) == 1
    finally:
        released.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        reset_default_hardware_executor()


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda module: module.__name__)
@pytest.mark.parametrize("method", MOTIONS)
async def test_motion_stops_when_runtime_stop_precedes_hardware_delivery(
    adapter: ModuleType, method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    stop = asyncio.Event()
    moves: list[tuple[Any, ...]] = []

    async def operation(driver: Any, *args: Any, **kwargs: Any) -> None:
        moves.append(args)
        if len(moves) > 1:
            raise AssertionError("a subsequent motion was dispatched")
        stop.set()

    monkeypatch.setattr(adapter, "asyncio", ImmediateSleeps())
    monkeypatch.setattr(adapter, "wait_for_motion", immediate_motion_wait)
    monkeypatch.setattr(adapter, "moving", True)
    monkeypatch.setattr(adapter, "blinking", True)
    monkeypatch.setattr(adapter, "listening", False)
    monkeypatch.setattr(adapter, "_runtime_stop_event", stop)
    monkeypatch.setattr(adapter, "picoh", SimpleNamespace(move=lambda *args: None))
    monkeypatch.setattr(
        adapter, "run_hardware_op" if adapter is windows_buddy2 else "run_hardware_sync", operation
    )
    args = (stop,) if adapter is windows_buddy2 else ()
    await asyncio.wait_for(getattr(adapter.MyFunctions, method)(*args), 2)
    assert stop.is_set() and len(moves) == 1


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda module: module.__name__)
async def test_runtime_shutdown_collects_completed_motion_with_pending_cancellation(
    adapter: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare_startup(adapter, monkeypatch)
    reset_default_hardware_executor()
    executor = get_default_hardware_executor()
    loop = asyncio.get_running_loop()
    reached = asyncio.Event()
    server_started = asyncio.Event()
    released = threading.Event()
    stop = asyncio.Event()
    moves: list[tuple[Any, ...]] = []
    dispatches = 0

    def before_notify(operation: Any) -> None:
        loop.call_soon_threadsafe(reached.set)
        if not released.wait(5):
            raise TimeoutError("motion notification gate was not released")

    async def monitored(operation: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal dispatches
        if operation is device.say or (adapter is buddy1 and operation is adapter.init_hardware):
            return None
        dispatches += 1
        if dispatches > 1:
            raise AssertionError("a subsequent motion was dispatched")
        return await executor.execute(operation, *args, **kwargs)

    async def waiting(*args: Any, **kwargs: Any) -> None:
        await stop.wait()

    device = SimpleNamespace(move=lambda *args: moves.append(args), say=lambda text: None)
    monkeypatch.setattr(adapter, "asyncio", ImmediateSleeps())
    monkeypatch.setattr(adapter, "wait_for_motion", immediate_motion_wait)
    monkeypatch.setattr(adapter, "moving", True)
    monkeypatch.setattr(adapter, "listening", False)
    monkeypatch.setattr(adapter, "picoh", device)
    monkeypatch.setattr(
        adapter, "run_hardware_op" if adapter is windows_buddy2 else "run_hardware_sync", monitored
    )
    monkeypatch.setattr(adapter.MyFunctions, "listen", waiting)
    for name in ("blinkLids", "randomNod", "randomTurn"):
        monkeypatch.setattr(adapter.MyFunctions, name, waiting)
    executor._before_completion_notify_hook = before_notify
    config = TransportConfig(host="127.0.0.1", port=0, secret="motion-loopback-test-secret")
    server = adapter.create_robot_server(config)
    original_start = server.start

    async def start_server() -> None:
        await original_start()
        server_started.set()

    monkeypatch.setattr(server, "start", start_server)
    main = asyncio.create_task(adapter.main(config, server, stop))
    try:
        await asyncio.wait_for(server_started.wait(), 2)
        await asyncio.wait_for(reached.wait(), 2)
        stop.set()
        await asyncio.wait_for(main, 2)
        assert dispatches == 1 and len(moves) == 1
        assert not server._is_running and adapter._shared_audio_worker is None
    finally:
        stop.set()
        released.set()
        if not main.done():
            main.cancel()
            await asyncio.gather(main, return_exceptions=True)
        await server.stop()
        reset_default_hardware_executor()


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda module: module.__name__)
async def test_runtime_shutdown_retains_uncertain_running_motion_ownership(
    adapter: ModuleType, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    prepare_startup(adapter, monkeypatch)
    reset_default_hardware_executor()
    executor = get_default_hardware_executor()
    loop = asyncio.get_running_loop()
    reached = asyncio.Event()
    finished = asyncio.Event()
    server_started = asyncio.Event()
    released = threading.Event()
    stop = asyncio.Event()
    moves: list[tuple[Any, ...]] = []

    def move(*args: Any) -> None:
        moves.append(args)
        loop.call_soon_threadsafe(reached.set)
        if not released.wait(5):
            raise TimeoutError("motion driver gate was not released")

    def before_notify(operation: Any) -> None:
        loop.call_soon_threadsafe(finished.set)

    async def monitored(operation: Any, *args: Any, **kwargs: Any) -> Any:
        if operation is device.say or (adapter is buddy1 and operation is adapter.init_hardware):
            return None
        return await executor.execute(operation, *args, **kwargs)

    async def waiting(*args: Any, **kwargs: Any) -> None:
        await stop.wait()

    device = SimpleNamespace(move=move, say=lambda text: None)
    monkeypatch.setattr(adapter, "asyncio", ImmediateSleeps())
    monkeypatch.setattr(adapter, "wait_for_motion", immediate_motion_wait)
    monkeypatch.setattr(adapter, "moving", True)
    monkeypatch.setattr(adapter, "listening", False)
    monkeypatch.setattr(adapter, "picoh", device)
    monkeypatch.setattr(
        adapter, "run_hardware_op" if adapter is windows_buddy2 else "run_hardware_sync", monitored
    )
    monkeypatch.setattr(adapter.MyFunctions, "listen", waiting)
    for name in ("blinkLids", "randomNod", "randomTurn"):
        monkeypatch.setattr(adapter.MyFunctions, name, waiting)
    executor._before_completion_notify_hook = before_notify
    config = TransportConfig(host="127.0.0.1", port=0, secret="motion-loopback-test-secret")
    server = adapter.create_robot_server(config)
    original_start = server.start

    async def start_server() -> None:
        await original_start()
        server_started.set()

    monkeypatch.setattr(server, "start", start_server)
    main = asyncio.create_task(adapter.main(config, server, stop))
    try:
        caplog.set_level(logging.WARNING)
        await asyncio.wait_for(server_started.wait(), 2)
        await asyncio.wait_for(reached.wait(), 2)
        stop.set()
        await asyncio.wait_for(main, 2)
        assert executor.has_unresolved_operation
        assert len(moves) == 1 and not server._is_running
        assert any("unknown outcome" in record.message for record in caplog.records)
        assert not any(
            record.levelno >= logging.ERROR and "Background motion" in record.message
            for record in caplog.records
        )
        released.set()
        await asyncio.wait_for(finished.wait(), 2)
        assert not executor.has_unresolved_operation and len(moves) == 1
    finally:
        stop.set()
        released.set()
        if not main.done():
            main.cancel()
            await asyncio.gather(main, return_exceptions=True)
        await server.stop()
        reset_default_hardware_executor()


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda module: module.__name__)
@pytest.mark.parametrize("method", MOTIONS)
async def test_transient_busy_skips_gesture_and_keeps_motion_task_alive(
    adapter: ModuleType, method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    stop = asyncio.Event()
    paused = asyncio.Event()
    resume = asyncio.Event()
    attempts: list[tuple[Any, ...]] = []

    async def operation(driver: Any, *args: Any) -> None:
        attempts.append(args)
        if len(attempts) == 1:
            raise TransportError(TransportErrorCode.EXECUTION_OUTCOME_UNKNOWN, "busy")
        stop.set()

    async def gated_wait(stop_event: asyncio.Event | None, delay: float) -> bool:
        if attempts and not paused.is_set():
            paused.set()
            await resume.wait()
        return stop_event is not None and stop_event.is_set()

    monkeypatch.setattr(adapter, "_runtime_stop_event", stop)
    monkeypatch.setattr(adapter, "moving", True)
    monkeypatch.setattr(adapter, "blinking", True)
    monkeypatch.setattr(adapter, "listening", False)
    monkeypatch.setattr(adapter, "picoh", SimpleNamespace(move=lambda *args: None))
    monkeypatch.setattr(adapter, "wait_for_motion", gated_wait)
    monkeypatch.setattr(
        adapter, "run_hardware_op" if adapter is windows_buddy2 else "run_hardware_sync", operation
    )
    task = asyncio.create_task(getattr(adapter.MyFunctions, method)())
    try:
        await asyncio.wait_for(paused.wait(), 2)
        assert len(attempts) == 1 and not task.done()
        resume.set()
        await asyncio.wait_for(task, 2)
        assert len(attempts) == 2 and stop.is_set()
    finally:
        stop.set()
        resume.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda module: module.__name__)
@pytest.mark.parametrize("method", MOTIONS)
async def test_stopped_motion_does_not_issue_cleanup_moves(
    adapter: ModuleType, method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    stop = asyncio.Event()
    stop.set()
    calls: list[tuple[Any, ...]] = []

    async def operation(driver: Any, *args: Any) -> None:
        calls.append(args)

    monkeypatch.setattr(adapter, "_runtime_stop_event", stop)
    monkeypatch.setattr(adapter, "moving", True)
    monkeypatch.setattr(adapter, "blinking", True)
    monkeypatch.setattr(adapter, "picoh", SimpleNamespace(move=lambda *args: None))
    monkeypatch.setattr(
        adapter, "run_hardware_op" if adapter is windows_buddy2 else "run_hardware_sync", operation
    )
    await asyncio.wait_for(getattr(adapter.MyFunctions, method)(), 2)
    assert calls == []


@pytest.mark.parametrize("adapter", ADAPTERS, ids=lambda module: module.__name__)
@pytest.mark.parametrize("method", MOTIONS)
async def test_driver_reported_unknown_outcome_is_not_retried(
    adapter: ModuleType, method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    stop = asyncio.Event()
    calls: list[tuple[Any, ...]] = []

    def move(*args: Any) -> None:
        calls.append(args)
        raise TransportError(TransportErrorCode.EXECUTION_OUTCOME_UNKNOWN, "driver outcome")

    async def operation(driver: Any, *args: Any) -> None:
        driver(*args)

    monkeypatch.setattr(adapter, "_runtime_stop_event", stop)
    monkeypatch.setattr(adapter, "moving", True)
    monkeypatch.setattr(adapter, "blinking", True)
    monkeypatch.setattr(adapter, "listening", False)
    monkeypatch.setattr(adapter, "picoh", SimpleNamespace(move=move))
    monkeypatch.setattr(adapter, "wait_for_motion", immediate_motion_wait)
    monkeypatch.setattr(
        adapter, "run_hardware_op" if adapter is windows_buddy2 else "run_hardware_sync", operation
    )
    with pytest.raises(TransportError, match="driver outcome"):
        await asyncio.wait_for(getattr(adapter.MyFunctions, method)(), 2)
    assert len(calls) == 1


@pytest.mark.parametrize("last_action", ("reset", "brightness", "shape", "say"))
async def test_windows_buddy2_stop_during_startup_prevents_follow_on_actions(
    last_action: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    stop = asyncio.Event()
    entered = asyncio.Event()
    released = asyncio.Event()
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
        if action == last_action:
            entered.set()
            await released.wait()

    monkeypatch.setattr(windows_buddy2, "asyncio", ImmediateSleeps())
    monkeypatch.setattr(windows_buddy2, "wait_for_motion", immediate_motion_wait)
    monkeypatch.setattr(windows_buddy2, "picoh", device)
    monkeypatch.setattr(windows_buddy2, "firstLoop", True, raising=False)
    monkeypatch.setattr(windows_buddy2, "run_hardware_op", run_hardware)
    config = TransportConfig(host="127.0.0.1", port=0, secret="motion-loopback-test-secret")
    server = windows_buddy2.create_robot_server(config)
    task = asyncio.create_task(windows_buddy2.main(config, server, stop))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        stop.set()
        released.set()
        await asyncio.wait_for(task, 2)
        expected = ["reset", "brightness", "shape", "say"]
        assert actions == expected[: expected.index(last_action) + 1]
        assert not server._is_running
    finally:
        stop.set()
        released.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await server.stop()


async def test_windows_buddy2_cancel_after_startup_operation_prevents_follow_on_actions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_default_hardware_executor()
    executor = get_default_hardware_executor()
    loop = asyncio.get_running_loop()
    reached = asyncio.Event()
    released = threading.Event()
    actions: list[str] = []
    device = SimpleNamespace(
        reset=lambda: actions.append("reset"),
        setEyeBrightness=lambda value: actions.append("brightness"),
        setEyeShape=lambda value: actions.append("shape"),
        say=lambda text: actions.append("say"),
    )

    def before_notify(operation: Any) -> None:
        loop.call_soon_threadsafe(reached.set)
        if not released.wait(5):
            raise TimeoutError("startup notification gate was not released")

    monkeypatch.setattr(windows_buddy2, "asyncio", ImmediateSleeps())
    monkeypatch.setattr(windows_buddy2, "picoh", device)
    monkeypatch.setattr(windows_buddy2, "firstLoop", True, raising=False)
    executor._before_completion_notify_hook = before_notify
    config = TransportConfig(host="127.0.0.1", port=0, secret="motion-loopback-test-secret")
    server = windows_buddy2.create_robot_server(config)
    task = asyncio.create_task(windows_buddy2.main(config, server, asyncio.Event()))
    try:
        await asyncio.wait_for(reached.wait(), 2)
        task.cancel()
        outcome = (await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 2))[0]
        assert isinstance(outcome, asyncio.CancelledError) and task.cancelled()
        assert actions == ["reset"] and not server._is_running
        assert windows_buddy2._shared_audio_worker is None
    finally:
        released.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await server.stop()
        reset_default_hardware_executor()
