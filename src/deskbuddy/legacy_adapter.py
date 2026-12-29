"""Small explicit seams for the retained desktop/hybrid implementation."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class LegacyHelperDependencies:
    """Lazy getters preserve legacy model initialization and runtime mode changes."""

    model: Callable[[str], Any]
    run_stage: Callable[..., Awaitable[Any]]
    is_local_only: Callable[[], bool]
    request_image: Callable[[str], Awaitable[bool]]


async def legacy_reply(cortex: Any, text: str, tier: str, local_only: bool) -> str | None:
    """Old tier routing isolated; modern composition does not import this runtime."""
    if tier == "Large":
        result = await cortex.talk_history(text)
    elif tier == "Small":
        result = await cortex.talk_small(text)
    elif tier == "Medium":
        if local_only:
            result = await cortex.talk_medium_with_history(text)
        else:
            result = await cortex.talk_medium_API_with_history(text)
    else:
        result = await cortex.talk_fast(text)
    return result
