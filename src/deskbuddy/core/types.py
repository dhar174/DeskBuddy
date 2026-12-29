"""Provider-neutral, immutable data contracts for the incremental DeskBuddy core."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

Role = Literal["system", "user", "assistant"]
ContextKind = Literal["memory", "vision", "tool"]
Delivery = Literal["not_requested", "delivered", "unknown", "unavailable"]


def _nonblank(value: str, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be nonblank text")


def _positive_int(value: int, label: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer")


def _finite_number(value: float, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be finite")


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Role
    content: str

    def __post_init__(self) -> None:
        if self.role not in ("system", "user", "assistant"):
            raise ValueError("unsupported message role")
        _nonblank(self.content, "message content")


@dataclass(frozen=True, slots=True)
class GenerationOptions:
    """Unset controls retain provider defaults; timeout is in seconds."""

    max_output_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    stop: tuple[str, ...] = ()
    timeout: float | None = None

    def __post_init__(self) -> None:
        if self.max_output_tokens is not None:
            _positive_int(self.max_output_tokens, "max_output_tokens")
        if self.temperature is not None:
            _finite_number(self.temperature, "temperature")
            if not 0 <= self.temperature <= 2:
                raise ValueError("temperature must be between 0 and 2")
        if self.top_p is not None:
            _finite_number(self.top_p, "top_p")
            if not 0 < self.top_p <= 1:
                raise ValueError("top_p must be greater than 0 and at most 1")
        if self.timeout is not None:
            _finite_number(self.timeout, "timeout")
            if self.timeout <= 0:
                raise ValueError("timeout must be positive")
        if not isinstance(self.stop, tuple):
            raise ValueError("stop must be a tuple of strings")
        for item in self.stop:
            if not isinstance(item, str) or not item:
                raise ValueError("stop entries must be nonempty strings")


@dataclass(frozen=True, slots=True)
class ChatRequest:
    messages: tuple[ChatMessage, ...]
    options: GenerationOptions = field(default_factory=GenerationOptions)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.messages, tuple)
            or not self.messages
            or not all(isinstance(message, ChatMessage) for message in self.messages)
        ):
            raise ValueError("messages must be a nonempty tuple of ChatMessage")
        if not isinstance(self.options, GenerationOptions):
            raise ValueError("options must be GenerationOptions")


@dataclass(frozen=True, slots=True)
class ChatResponse:
    text: str
    provider: str
    model: str

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise ValueError("response text must be a string")
        _nonblank(self.provider, "provider")
        _nonblank(self.model, "model")


@dataclass(frozen=True, slots=True)
class ChatDelta:
    text: str
    provider: str
    model: str

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise ValueError("delta text must be a string")
        _nonblank(self.provider, "provider")
        _nonblank(self.model, "model")


class ProviderError(Exception):
    """Typed provider failure; callers supply redacted public messages only."""

    def __init__(self, kind: str, message: str) -> None:
        self.kind = kind
        self.message = message
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class HealthStatus:
    available: bool
    provider: str
    model: str
    detail: str = ""


@dataclass(frozen=True, slots=True)
class ImageObservation:
    """Caller-supplied image; core never opens a camera or persists image bytes."""

    data: bytes
    mime_type: str
    source: str

    def __post_init__(self) -> None:
        if not isinstance(self.data, bytes) or not self.data:
            raise ValueError("image must contain immutable bytes")
        _nonblank(self.mime_type, "image mime_type")
        _nonblank(self.source, "image source")


@dataclass(frozen=True, slots=True)
class ContextItem:
    """Untrusted data with provenance; never a system prompt."""

    kind: ContextKind
    text: str
    source: str

    def __post_init__(self) -> None:
        if self.kind not in ("memory", "vision", "tool"):
            raise ValueError("unsupported context kind")
        _nonblank(self.text, "context text")
        _nonblank(self.source, "context source")


@dataclass(frozen=True, slots=True)
class ToolResult:
    """Already-obtained result, not a callable or authorization to invoke a tool."""

    name: str
    text: str
    source: str

    def __post_init__(self) -> None:
        _nonblank(self.name, "tool name")
        _nonblank(self.text, "tool result")
        _nonblank(self.source, "tool result source")


@dataclass(frozen=True, slots=True)
class TurnInput:
    text: str
    request_memory: bool = False
    image: ImageObservation | None = None
    tool_results: tuple[ToolResult, ...] = ()
    speak: bool = False
    stream: bool = False
    options: GenerationOptions = field(default_factory=GenerationOptions)

    def __post_init__(self) -> None:
        _nonblank(self.text, "turn text")
        for flag in (self.request_memory, self.speak, self.stream):
            if type(flag) is not bool:
                raise ValueError("turn flags must be bool")
        if self.image is not None and not isinstance(self.image, ImageObservation):
            raise ValueError("image must be an ImageObservation")
        if not isinstance(self.tool_results, tuple) or not all(
            isinstance(item, ToolResult) for item in self.tool_results
        ):
            raise ValueError("tool_results must be a tuple of ToolResult")
        if not isinstance(self.options, GenerationOptions):
            raise ValueError("options must be GenerationOptions")


@dataclass(frozen=True, slots=True)
class ConversationState:
    """Committed pairs only. System/persona data belongs to runtime configuration."""

    history: tuple[ChatMessage, ...] = ()
    committed_turns: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.history, tuple) or len(self.history) % 2:
            raise ValueError("history must contain complete user/assistant pairs")
        for index, message in enumerate(self.history):
            expected_role = "user" if index % 2 == 0 else "assistant"
            if not isinstance(message, ChatMessage) or message.role != expected_role:
                raise ValueError("history must contain ordered user/assistant pairs")
        if type(self.committed_turns) is not int or self.committed_turns < len(self.history) // 2:
            raise ValueError("committed_turns must cover retained pairs")


@dataclass(frozen=True, slots=True)
class ContextPackage:
    """Bounded provider input and provenance of any attached source data."""

    request: ChatRequest
    items: tuple[ContextItem, ...] = ()
    omitted_items: int = 0


@dataclass(frozen=True, slots=True)
class OutputEvent:
    """Successful final generation; delivery is explicitly independent of commit."""

    turn_index: int
    response: ChatResponse
    context: ContextPackage
    speech_delivery: Delivery = "not_requested"
    transport_delivery: Delivery = "not_requested"


@dataclass(frozen=True, slots=True)
class TransportReply:
    """Minimum outbound reply; never copies persona, source context, or history."""

    turn_index: int
    text: str
    speech_delivery: Delivery = "not_requested"


@dataclass(frozen=True, slots=True)
class AudioChunk:
    """Normalized PCM audio for future speech adapters; no audio devices in core."""

    pcm: bytes
    sample_rate: int = 16_000
    channels: int = 1

    def __post_init__(self) -> None:
        if (
            not isinstance(self.pcm, bytes)
            or not self.pcm
            or len(self.pcm) % 2
            or self.sample_rate != 16_000
            or self.channels != 1
        ):
            raise ValueError("audio must be 16 kHz signed PCM16 mono")


@dataclass(frozen=True, slots=True)
class TranscriptEvent:
    text: str
    final: bool
