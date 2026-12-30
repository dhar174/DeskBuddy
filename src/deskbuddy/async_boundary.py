"""Cooperative async dependency boundary with owner cancellation precedence."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable
from typing import TypeVar

_T = TypeVar("_T")


async def await_owned(action: Awaitable[_T], timeout: float) -> _T:
    """Return only timely results from a single owned dependency task.

    A dependency cannot erase the owner's cancellation count by uncancelling
    itself. Absolute monotonic time is checked even if the timeout callback
    could not run before the dependency returned. Preserve owner cancellation
    precedence over dependency exceptions raised during cleanup.

    This is cooperative, not a hard process watchdog: an adapter that never
    returns still needs its own independent termination/stop boundary.
    """
    owner = asyncio.current_task()
    prior = owner.cancelling() if owner is not None else 0
    loop = asyncio.get_running_loop()
    cutoff = loop.time() + timeout
    child = asyncio.ensure_future(action)
    deadline = asyncio.timeout_at(cutoff)
    try:
        async with deadline:
            value = await child
    except BaseException as error:
        if owner is not None and owner.cancelling() > prior:
            raise asyncio.CancelledError() from None
        if not isinstance(error, asyncio.CancelledError) and (
            deadline.expired() or loop.time() >= cutoff
        ):
            raise TimeoutError() from None
        raise
    if owner is not None and owner.cancelling() > prior:
        raise asyncio.CancelledError()
    if deadline.expired() or loop.time() >= cutoff:
        raise TimeoutError()
    return value
