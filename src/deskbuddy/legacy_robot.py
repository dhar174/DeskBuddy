"""Shared cancellation checks for retained robot workflows."""

from __future__ import annotations

import asyncio
import inspect
import logging
import threading
from collections.abc import Awaitable, Callable
from typing import Any

from transport.protocol import ExecutionOutcomeUnknown, TransportError, TransportErrorCode

logger = logging.getLogger(__name__)


class MotionUnavailable(Exception):
    """A gesture step was rejected before it reached the hardware driver."""


def raise_if_cancelled() -> None:
    """Stop a workflow after a dependency reports its completed physical outcome."""
    task = asyncio.current_task()
    if task is not None and task.cancelling():
        raise asyncio.CancelledError


def motion_stopped(stop_event: asyncio.Event | None) -> bool:
    """Check a motion workflow before or after a physical operation."""
    raise_if_cancelled()
    return stop_event is not None and stop_event.is_set()


def observe_motion_task(task: asyncio.Task[Any]) -> None:
    """Report a retired optional motion without restarting it."""
    if task.cancelled():
        return
    error = task.exception()
    if isinstance(error, ExecutionOutcomeUnknown) and task.cancelling():
        logger.warning("Background motion task %s stopped with an unknown outcome", task.get_name())
        return
    if error is not None:
        logger.error(
            "Background motion task %s failed",
            task.get_name(),
            exc_info=(type(error), error, error.__traceback__),
        )


async def move_if_available(
    runner: Callable[..., Awaitable[Any]], driver: Callable[..., Any], *args: Any
) -> None:
    """Skip a gesture after a confirmed pre-dispatch busy rejection."""
    entered = threading.Event()

    def tracked_driver(*driver_args: Any) -> Any:
        entered.set()
        return driver(*driver_args)

    async def tracked_async_driver(*driver_args: Any) -> Any:
        entered.set()
        return await driver(*driver_args)

    tracked = tracked_async_driver if inspect.iscoroutinefunction(driver) else tracked_driver
    try:
        await runner(tracked, *args)
    except TransportError as error:
        if (
            entered.is_set()
            or isinstance(error, ExecutionOutcomeUnknown)
            or (error.code != TransportErrorCode.EXECUTION_OUTCOME_UNKNOWN)
        ):
            raise
        raise MotionUnavailable from error


async def wait_for_motion(stop: asyncio.Event | None, delay: float) -> bool:
    """Return whether the runtime stopped while waiting between gestures."""
    if stop is None:
        await asyncio.sleep(delay)
        return False
    try:
        async with asyncio.timeout(delay):
            await stop.wait()
    except TimeoutError:
        return False
    return True


def runtime_signal_handler(
    loop: asyncio.AbstractEventLoop, stop: asyncio.Event
) -> Callable[[int, Any], None]:
    """Wake the runtime on first SIGINT and escalate the second."""
    interrupted = False

    def handle(signum: int, frame: Any) -> None:
        nonlocal interrupted
        if interrupted:
            raise KeyboardInterrupt
        interrupted = True
        try:
            loop.call_soon_threadsafe(stop.set)
        except RuntimeError:
            pass

    return handle


async def wait_for_next_poll(stop: asyncio.Event) -> None:
    """Keep the keyboard polling cadence but wake immediately for shutdown."""
    try:
        async with asyncio.timeout(0.1):
            await stop.wait()
    except TimeoutError:
        pass
