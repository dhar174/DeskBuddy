"""Shared cancellation checks for retained robot workflows."""

from __future__ import annotations

import asyncio


def raise_if_cancelled() -> None:
    """Stop a workflow after a dependency reports its completed physical outcome."""
    task = asyncio.current_task()
    if task is not None and task.cancelling():
        raise asyncio.CancelledError
