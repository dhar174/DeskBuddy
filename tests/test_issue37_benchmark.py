"""Contract checks for the robot benchmark's listener supervision."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.support import issue37_qualification
from tests.support import measure_legacy_responsiveness as benchmark


class FakeProber:
    async def stop(self) -> float:
        return 0.0

    def report(self) -> dict[str, Any]:
        return {name: {} for name in ("ping_rtt_ms", "poll_rtt_ms", "ack_rtt_ms")}


class FakeServer:
    async def stop(self) -> None:
        pass


@pytest.fixture
def benchmark_case(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    async def send_response(text: str) -> None:
        pass

    module = SimpleNamespace(MyFunctions=SimpleNamespace(send_response=send_response))
    monkeypatch.setitem(sys.modules, "issue37_fake_robot", module)
    monkeypatch.setitem(benchmark.ROBOT_VARIANTS, "fake", "issue37_fake_robot")
    monkeypatch.setattr(benchmark, "_configure_offline_environment", lambda profile: None)
    monkeypatch.setattr(benchmark, "_install_target_imports", lambda target: None)
    monkeypatch.setattr(benchmark, "_direct_get_input_path_await", lambda target, variant: False)

    async def open_probe(**kwargs: Any) -> tuple[Any, FakeServer, FakeProber, float]:
        return module, FakeServer(), FakeProber(), 0.0

    async def collect(*, operation: Any, **kwargs: Any) -> dict[str, Any]:
        observation = await operation()
        return {"timings_ms": {}, "observation": observation}

    monkeypatch.setattr(benchmark, "_open_authenticated_probe", open_probe)
    monkeypatch.setattr(benchmark, "_collect_samples", collect)
    monkeypatch.setattr(benchmark, "_idle_coroutines", lambda module: [])

    async def run(mode: str = "idle", idle_window_ms: float = 0.0) -> dict[str, Any]:
        return await benchmark._run_robot_listener_case(
            target=tmp_path,
            variant="fake",
            mode=mode,
            profile=tmp_path,
            warmups=0,
            repetitions=1,
            heartbeat_ms=5.0,
            settle_ms=10.0,
            idle_window_ms=idle_window_ms,
            audio_read_delay_ms=1.0,
            whisper_delay_ms=10.0,
            stall_ms=250.0,
        )

    return module, run


@pytest.mark.parametrize("fails", [False, True], ids=["returned", "failed"])
async def test_idle_listener_must_stay_alive_until_shutdown(
    benchmark_case: Any, fails: bool
) -> None:
    module, run = benchmark_case

    async def listener(stop_event: asyncio.Event) -> None:
        if fails:
            raise RuntimeError("injected listener failure")

    module.MyFunctions.listen = listener
    with pytest.raises(RuntimeError, match="listener.*(stopped|failed)"):
        await run()


@pytest.mark.parametrize("fails", [False, True], ids=["returned", "failed"])
async def test_idle_motion_must_stay_alive_until_shutdown(
    benchmark_case: Any, monkeypatch: pytest.MonkeyPatch, fails: bool
) -> None:
    module, run = benchmark_case

    async def listener(stop_event: asyncio.Event) -> None:
        await stop_event.wait()

    async def motion() -> None:
        if fails:
            raise RuntimeError("injected motion failure")

    module.MyFunctions.listen = listener
    monkeypatch.setattr(benchmark, "_idle_coroutines", lambda _: [("motion", motion)])
    with pytest.raises(RuntimeError, match="motion.*(stopped|failed)"):
        await run()


@pytest.mark.parametrize("failed_task", ["listener", "motion"])
async def test_failures_during_shutdown_are_reported(
    benchmark_case: Any, monkeypatch: pytest.MonkeyPatch, failed_task: str
) -> None:
    module, run = benchmark_case

    async def listener(stop_event: asyncio.Event) -> None:
        await stop_event.wait()
        if failed_task == "listener":
            raise RuntimeError("injected listener shutdown failure")

    async def motion() -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            if failed_task == "motion":
                raise RuntimeError("injected motion shutdown failure")
            raise

    module.MyFunctions.listen = listener
    monkeypatch.setattr(benchmark, "_idle_coroutines", lambda _: [("motion", motion)])
    with pytest.raises(RuntimeError, match=f"{failed_task}.*failed"):
        await run()


async def test_shutdown_timeout_is_reported_without_waiting_for_late_listener(
    benchmark_case: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    module, run = benchmark_case
    cleanup_started = asyncio.Event()
    release_cleanup = asyncio.Event()
    listener_finished = asyncio.Event()
    original_wait = asyncio.wait

    async def listener(stop_event: asyncio.Event) -> None:
        try:
            await stop_event.wait()
            cleanup_started.set()
            await release_cleanup.wait()
        finally:
            listener_finished.set()

    async def expired_wait(tasks: Any, *, timeout: float) -> tuple[set[Any], set[Any]]:
        assert timeout == 3.0
        await cleanup_started.wait()
        return set(), set(tasks)

    module.MyFunctions.listen = listener
    monkeypatch.setattr(benchmark.asyncio, "wait", expired_wait)
    try:
        with pytest.raises(RuntimeError, match="shutdown.*timed out"):
            await run()
    finally:
        release_cleanup.set()
        await listener_finished.wait()
        monkeypatch.setattr(benchmark.asyncio, "wait", original_wait)


async def test_capture_listener_failure_is_reported_before_transcript(benchmark_case: Any) -> None:
    module, run = benchmark_case

    async def listener(stop_event: asyncio.Event) -> None:
        raise RuntimeError("injected capture failure")

    module.MyFunctions.listen = listener
    with pytest.raises(RuntimeError, match="listener.*failed"):
        await asyncio.wait_for(run("capture"), 2)


async def test_capture_listener_stays_alive_until_stopped(benchmark_case: Any) -> None:
    module, run = benchmark_case

    async def listener(stop_event: asyncio.Event) -> None:
        await module.MyFunctions.send_response("fake transcript")
        await stop_event.wait()

    module.MyFunctions.listen = listener
    result = await run("capture")
    assert result["status"] == "ok"
    assert result["calls"]["transcript_enqueues"] == 1


async def test_cancel_during_shutdown_propagates(benchmark_case: Any) -> None:
    module, run = benchmark_case
    cleanup_started = asyncio.Event()
    cleanup_finished = asyncio.Event()

    async def listener(stop_event: asyncio.Event) -> None:
        await stop_event.wait()
        cleanup_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleanup_finished.set()

    module.MyFunctions.listen = listener
    operation = asyncio.create_task(run())
    try:
        await cleanup_started.wait()
        operation.cancel()
        with pytest.raises(asyncio.CancelledError):
            await operation
        await cleanup_finished.wait()
    finally:
        if not operation.done():
            operation.cancel()
            await asyncio.gather(operation, return_exceptions=True)


async def test_listener_self_cancellation_during_shutdown_is_reported(benchmark_case: Any) -> None:
    module, run = benchmark_case

    async def listener(stop_event: asyncio.Event) -> None:
        await stop_event.wait()
        raise asyncio.CancelledError

    module.MyFunctions.listen = listener
    with pytest.raises(RuntimeError, match="listener.*cancel"):
        await run()


async def test_idle_operation_time_uses_observed_duration(
    benchmark_case: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    module, run = benchmark_case

    async def listener(stop_event: asyncio.Event) -> None:
        await stop_event.wait()

    # The values bracket idle observation, shutdown, and probe-server shutdown.
    stamps = iter((10.0, 10.3, 10.31, 10.32, 10.33, 10.34))
    monkeypatch.setattr(benchmark, "time", SimpleNamespace(perf_counter=lambda: next(stamps)))
    module.MyFunctions.listen = listener
    result = await run(idle_window_ms=0.0)
    assert result["status"] == "ok"
    assert result["observation"]["operation_ms"] == pytest.approx(300.0)
    assert result["observation"]["turn_ms"] is None


def test_qualification_instrumentation_accepts_benchmark_source() -> None:
    instrumented = issue37_qualification.instrumented_benchmark(lambda *args, **kwargs: None)
    assert callable(instrumented._run_robot_listener_case)
