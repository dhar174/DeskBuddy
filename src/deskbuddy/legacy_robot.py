"""Shared cancellation checks for retained robot workflows."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

logger = logging.getLogger(__name__)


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
    if error is not None:
        logger.error(
            "Background motion task %s failed",
            task.get_name(),
            exc_info=(type(error), error, error.__traceback__),
        )


async def wait_for_next_poll(stop: asyncio.Event) -> None:
    """Keep the keyboard polling cadence but wake immediately for shutdown."""
    try:
        async with asyncio.timeout(0.1):
            await stop.wait()
    except TimeoutError:
        pass
