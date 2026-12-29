"""Async dependency boundaries. Adapters—not the core—own I/O and lazy loading."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol

from .types import (
    AudioChunk,
    ChatDelta,
    ChatRequest,
    ChatResponse,
    ContextItem,
    HealthStatus,
    ImageObservation,
    TranscriptEvent,
    TransportReply,
    TurnInput,
)


class ChatModel(Protocol):
    """A lazy chat provider; callers consume streams to completion or close them."""

    async def complete(self, request: ChatRequest) -> ChatResponse: ...

    def stream(self, request: ChatRequest) -> AsyncIterator[ChatDelta]: ...

    async def health(self) -> HealthStatus: ...

    async def aclose(self) -> None: ...


class MemoryStore(Protocol):
    """Read-only retrieval seam (#12/#13 own storage and consolidation)."""

    async def retrieve(self, query: str, *, limit: int) -> tuple[ContextItem, ...]: ...


class VisionModel(Protocol):
    """Interpret an explicitly supplied observation; no implicit camera access."""

    async def describe(self, image: ImageObservation, *, question: str) -> ContextItem: ...


class EmbeddingModel(Protocol):
    async def embed(self, text: str) -> tuple[float, ...]: ...


class SpeechToText(Protocol):
    def transcribe(self, audio: AsyncIterator[AudioChunk]) -> AsyncIterator[TranscriptEvent]: ...


class TextToSpeech(Protocol):
    def synthesize(self, text: str) -> AsyncIterator[AudioChunk]: ...


class ToolRegistry(Protocol):
    """Discovery only in this slice; #15 owns validation/policy/execution."""

    def available_tools(self) -> tuple[str, ...]: ...


class RobotTransport(Protocol):
    """Adapt authenticated transcript transport; publishing is not a speech command.

    Adapters must construct TurnInput with only the capabilities explicitly allowed
    by the composition; wire text cannot itself authorize vision/memory or speech.
    """

    async def next_turn(self) -> TurnInput | None: ...

    async def publish(self, output: TransportReply) -> None: ...


class Embodiment(Protocol):
    """Speak once after commit; implementation owns physical safety/cleanup."""

    async def speak(self, text: str) -> None: ...
