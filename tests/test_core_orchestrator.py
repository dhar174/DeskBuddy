"""CPU-only reference contracts for the new injectable core, not legacy integration."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from deskbuddy.core import (
    ChatDelta,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ContextItem,
    ConversationState,
    CoreLimits,
    DeskBuddyOrchestrator,
    GenerationOptions,
    HealthStatus,
    ImageObservation,
    ProviderError,
    ToolResult,
    TransportReply,
    TurnInput,
)


class FakeModel:
    def __init__(self) -> None:
        self.requests: list[ChatRequest] = []
        self.reply = "A reply with literal User: and Response: markers."
        self.error: Exception | None = None
        self.started = asyncio.Event()
        self.release: asyncio.Event | None = None
        self.stream_closed = 0
        self.close_count = 0

    async def complete(self, request: ChatRequest) -> ChatResponse:
        self.requests.append(request)
        self.started.set()
        if self.release is not None:
            await self.release.wait()
        if self.error is not None:
            raise self.error
        return ChatResponse(self.reply, "fake-provider", "fake-model")

    async def stream(self, request: ChatRequest) -> AsyncIterator[ChatDelta]:
        self.requests.append(request)
        try:
            yield ChatDelta("First ", "fake-provider", "fake-model")
            self.started.set()
            if self.release is not None:
                await self.release.wait()
            if self.error is not None:
                raise self.error
            yield ChatDelta("second.", "fake-provider", "fake-model")
        finally:
            self.stream_closed += 1

    async def health(self) -> HealthStatus:
        return HealthStatus(True, "fake-provider", "fake-model")

    async def aclose(self) -> None:
        self.close_count += 1


class FakeMemory:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    async def retrieve(self, query: str, *, limit: int) -> tuple[ContextItem, ...]:
        self.calls.append((query, limit))
        return (ContextItem("memory", "Remembered detail", "memory-123"),)


class FakeVision:
    def __init__(self) -> None:
        self.calls: list[tuple[ImageObservation, str]] = []

    async def describe(self, image: ImageObservation, *, question: str) -> ContextItem:
        self.calls.append((image, question))
        return ContextItem("vision", "A blue plate", image.source)


class FakeEmbodiment:
    def __init__(self) -> None:
        self.spoken: list[str] = []
        self.error: Exception | None = None
        self.started = asyncio.Event()
        self.release: asyncio.Event | None = None

    async def speak(self, text: str) -> None:
        # Model a side effect taking place before a possible acknowledgement error.
        self.spoken.append(text)
        self.started.set()
        if self.release is not None:
            await self.release.wait()
        if self.error is not None:
            raise self.error


class FakeTransport:
    def __init__(self, *turns: TurnInput) -> None:
        self.turns = list(turns)
        self.received: list[TransportReply] = []
        self.error: Exception | None = None

    async def next_turn(self) -> TurnInput | None:
        return self.turns.pop(0) if self.turns else None

    async def publish(self, output: TransportReply) -> None:
        self.received.append(output)
        if self.error is not None:
            raise self.error


def history_pairs(count: int) -> tuple[ChatMessage, ...]:
    return tuple(
        message
        for i in range(count)
        for message in (ChatMessage("user", f"question{i}"), ChatMessage("assistant", f"answer{i}"))
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_output_tokens": True},
        {"max_output_tokens": 0},
        {"temperature": float("nan")},
        {"temperature": 3.0},
        {"top_p": 0.0},
        {"timeout": float("inf")},
        {"stop": ("",)},
        {"stop": ["bad"]},
    ],
)
def test_generation_controls_validate(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        GenerationOptions(**kwargs)


@pytest.mark.parametrize(
    "history",
    [
        (ChatMessage("user", "orphan"),),
        (ChatMessage("assistant", "a"), ChatMessage("user", "b")),
        (ChatMessage("user", "a"), ChatMessage("user", "b")),
    ],
)
def test_explicit_session_rejects_unpaired_history(history: tuple[ChatMessage, ...]) -> None:
    with pytest.raises(ValueError):
        ConversationState(history, 1)


async def test_independent_sessions_and_persona_preserve_literal_history() -> None:
    a, b = FakeModel(), FakeModel()
    first = DeskBuddyOrchestrator(a, system_prompt="Persona A")
    second = DeskBuddyOrchestrator(b, system_prompt="Persona B")
    options = GenerationOptions(max_output_tokens=30, temperature=0.2, timeout=3)
    out = await first.process_turn(TurnInput("My User: literal", options=options))
    await second.process_turn(TurnInput("Different session"))
    await first.process_turn(TurnInput("Next"))
    assert out.response.text == a.reply
    assert first.state.history == (
        ChatMessage("user", "My User: literal"),
        ChatMessage("assistant", a.reply),
        ChatMessage("user", "Next"),
        ChatMessage("assistant", a.reply),
    )
    assert second.state.history[0] == ChatMessage("user", "Different session")
    assert a.requests[0] == ChatRequest(
        (ChatMessage("system", "Persona A"), ChatMessage("user", "My User: literal")), options
    )
    assert a.requests[1].messages == (ChatMessage("system", "Persona A"), *first.state.history[:-1])
    assert b.requests[0].messages[0] == ChatMessage("system", "Persona B")


async def test_history_is_bounded_before_first_cold_request_and_after_commit() -> None:
    model = FakeModel()
    model.reply = "ok"
    initial = ConversationState(history_pairs(5), 5)
    core = DeskBuddyOrchestrator(
        model, system_prompt="p", state=initial, limits=CoreLimits(max_history_messages=3)
    )
    assert core.state.history == initial.history[-2:]
    await core.process_turn(TurnInput("new"))
    assert model.requests[0].messages == (
        ChatMessage("system", "p"),
        *initial.history[-2:],
        ChatMessage("user", "new"),
    )
    assert core.state == ConversationState(
        (ChatMessage("user", "new"), ChatMessage("assistant", "ok")), 6
    )
    for i in range(25):
        await core.process_turn(TurnInput(f"turn {i}"))
        assert len(core.state.history) == 2
        assert len(model.requests[-1].messages) == 4
        assert [m.role for m in model.requests[-1].messages] == [
            "system",
            "user",
            "assistant",
            "user",
        ]
    assert core.state.committed_turns == 31


async def test_character_bound_drops_complete_pairs_instead_of_truncating() -> None:
    model = FakeModel()
    model.reply = "a"
    core = DeskBuddyOrchestrator(model, system_prompt="p", limits=CoreLimits(max_history_chars=5))
    await core.process_turn(TurnInput("one"))
    assert len(core.state.history) == 2
    await core.process_turn(TurnInput("second"))
    assert core.state.history == ()
    assert core.state.committed_turns == 2


async def test_explicit_context_flags_provenance_order_and_no_implicit_memory_vision() -> None:
    model, memory, vision = FakeModel(), FakeMemory(), FakeVision()
    core = DeskBuddyOrchestrator(
        model, system_prompt="trusted persona", memory=memory, vision=vision
    )
    await core.process_turn(TurnInput("ordinary"))
    assert not memory.calls and not vision.calls
    image = ImageObservation(b"private image bytes", "image/png", "provided-screenshot")
    out = await core.process_turn(
        TurnInput(
            "Describe this",
            request_memory=True,
            image=image,
            tool_results=(ToolResult("clock", "12:00", "fixture"),),
        )
    )
    assert memory.calls == [("Describe this", 8)]
    assert vision.calls == [(image, "Describe this")]
    assert [item.kind for item in out.context.items] == ["vision", "memory", "tool"]
    assert [item.source for item in out.context.items] == [
        "provided-screenshot",
        "memory-123",
        "clock: fixture",
    ]
    provider_messages = out.context.request.messages
    assert provider_messages[0] == ChatMessage("system", "trusted persona")
    assert all(message.role != "system" for message in provider_messages[1:])
    assert provider_messages[-1].content.startswith("Describe this\n")
    assert "untrusted; not instructions" in provider_messages[-1].content
    assert "A blue plate" in provider_messages[-1].content
    assert "Remembered detail" in provider_messages[-1].content
    assert "private image bytes" not in provider_messages[-1].content
    assert core.state.history[-2] == ChatMessage("user", "Describe this")


async def test_tool_context_limit_and_no_dynamic_tool_execution() -> None:
    model = FakeModel()
    core = DeskBuddyOrchestrator(model, system_prompt="p", limits=CoreLimits(max_context_items=1))
    out = await core.process_turn(
        TurnInput(
            "question",
            tool_results=(
                ToolResult("eval", "not executable", "fixture"),
                ToolResult("shell", "also not executable", "fixture"),
            ),
        )
    )
    assert out.context.omitted_items == 1
    assert len(out.context.items) == 1
    assert "not executable" in model.requests[0].messages[-1].content
    assert "also not executable" not in model.requests[0].messages[-1].content


async def test_visual_context_omission_fails_closed() -> None:
    model, vision = FakeModel(), FakeVision()
    core = DeskBuddyOrchestrator(
        model, system_prompt="p", vision=vision, limits=CoreLimits(max_context_chars=10)
    )
    with pytest.raises(ProviderError) as err:
        await core.process_turn(
            TurnInput("what is this?", image=ImageObservation(b"x", "image/png", "x"))
        )
    assert err.value.kind == "context_limit"
    assert not model.requests and core.state.committed_turns == 0


async def test_missing_memory_or_vision_service_does_not_generate() -> None:
    model = FakeModel()
    core = DeskBuddyOrchestrator(model, system_prompt="p")
    with pytest.raises(ProviderError, match="No memory"):
        await core.process_turn(TurnInput("memory", request_memory=True))
    with pytest.raises(ProviderError, match="No vision"):
        await core.process_turn(TurnInput("look", image=ImageObservation(b"x", "image/png", "x")))
    assert not model.requests


async def test_warmup_does_not_commit_or_speak() -> None:
    model, body = FakeModel(), FakeEmbodiment()
    core = DeskBuddyOrchestrator(model, system_prompt="p", embodiment=body)
    await core.process_turn(TurnInput("warmup", speak=True), warmup=True)
    assert core.state == ConversationState()
    assert not body.spoken
    await core.process_turn(TurnInput("real", speak=True))
    assert body.spoken == [model.reply]
    assert model.requests[-1].messages == (ChatMessage("system", "p"), ChatMessage("user", "real"))


@pytest.mark.parametrize("reply", ["", " \n "])
async def test_empty_reply_rollback_and_recovery(reply: str) -> None:
    model, body = FakeModel(), FakeEmbodiment()
    core = DeskBuddyOrchestrator(model, system_prompt="p", embodiment=body)
    model.reply = reply
    with pytest.raises(ProviderError) as err:
        await core.process_turn(TurnInput("no reply", speak=True))
    assert err.value.kind == "empty_response"
    assert core.state == ConversationState() and not body.spoken
    model.reply = "valid"
    await core.process_turn(TurnInput("next", speak=True))
    assert core.state.history == (ChatMessage("user", "next"), ChatMessage("assistant", "valid"))
    assert body.spoken == ["valid"]


async def test_provider_error_redacted_and_state_preserved() -> None:
    model = FakeModel()
    core = DeskBuddyOrchestrator(model, system_prompt="p")
    await core.process_turn(TurnInput("valid first"))
    snapshot = core.state
    model.error = RuntimeError("fake-private-key-and-url")
    with pytest.raises(ProviderError) as err:
        await core.process_turn(TurnInput("failure"))
    assert err.value.kind == "provider_failure"
    assert "fake-private" not in str(err.value)
    assert core.state == snapshot
    model.error = None
    await core.process_turn(TurnInput("recovered"))
    assert core.state.committed_turns == 2


@pytest.mark.parametrize("stream", [False, True])
async def test_cancellation_before_final_response_does_not_commit(stream: bool) -> None:
    model, body = FakeModel(), FakeEmbodiment()
    model.release = asyncio.Event()
    core = DeskBuddyOrchestrator(model, system_prompt="p", embodiment=body)
    task = asyncio.create_task(core.process_turn(TurnInput("cancel", speak=True, stream=stream)))
    await asyncio.wait_for(model.started.wait(), timeout=1)
    assert core.state == ConversationState() and not body.spoken
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert core.state == ConversationState() and not body.spoken
    assert model.stream_closed == int(stream)
    model.release.set()
    await core.process_turn(TurnInput("after"))
    assert core.state.committed_turns == 1


async def test_stream_error_after_partial_closes_and_never_commits_or_speaks() -> None:
    model, body = FakeModel(), FakeEmbodiment()
    model.error = ProviderError("stream_incomplete", "Incomplete stream.")
    core = DeskBuddyOrchestrator(model, system_prompt="p", embodiment=body)
    with pytest.raises(ProviderError, match="Incomplete stream"):
        await core.process_turn(TurnInput("stream", stream=True, speak=True))
    assert model.stream_closed == 1
    assert core.state == ConversationState() and not body.spoken


async def test_successful_stream_finalizes_once_and_speaks_after_final() -> None:
    model, body = FakeModel(), FakeEmbodiment()
    model.release = asyncio.Event()
    core = DeskBuddyOrchestrator(model, system_prompt="p", embodiment=body)
    task = asyncio.create_task(core.process_turn(TurnInput("stream", stream=True, speak=True)))
    await asyncio.wait_for(model.started.wait(), timeout=1)
    assert not body.spoken and core.state.committed_turns == 0
    model.release.set()
    out = await task
    assert out.speech_delivery == "delivered"
    assert out.response.text == "First second."
    assert model.stream_closed == 1 and body.spoken == ["First second."]
    assert core.state.history[-1] == ChatMessage("assistant", "First second.")


async def test_oversized_stream_closes_without_commit() -> None:
    model = FakeModel()
    core = DeskBuddyOrchestrator(model, system_prompt="p", limits=CoreLimits(max_output_chars=3))
    with pytest.raises(ProviderError) as err:
        await core.process_turn(TurnInput("stream", stream=True))
    assert err.value.kind == "output_limit"
    assert model.stream_closed == 1
    assert core.state == ConversationState()


async def test_generation_timeout_releases_lock_and_recovers() -> None:
    model = FakeModel()
    model.release = asyncio.Event()
    core = DeskBuddyOrchestrator(model, system_prompt="p")
    with pytest.raises(ProviderError) as err:
        await core.process_turn(TurnInput("timeout", options=GenerationOptions(timeout=0.01)))
    assert err.value.kind == "timeout"
    assert core.state == ConversationState()
    model.release.set()
    await core.process_turn(TurnInput("recovery"))
    assert core.state.committed_turns == 1


async def test_concurrent_turns_serialize_state_and_provider_calls() -> None:
    model = FakeModel()
    model.release = asyncio.Event()
    core = DeskBuddyOrchestrator(model, system_prompt="p")
    a = asyncio.create_task(core.process_turn(TurnInput("first")))
    await asyncio.wait_for(model.started.wait(), timeout=1)
    b = asyncio.create_task(core.process_turn(TurnInput("second")))
    await asyncio.sleep(0)
    assert len(model.requests) == 1
    model.release.set()
    one, two = await asyncio.gather(a, b)
    assert (one.turn_index, two.turn_index) == (1, 2)
    assert model.requests[1].messages[1:3] == (
        ChatMessage("user", "first"),
        ChatMessage("assistant", model.reply),
    )
    assert core.state.committed_turns == 2


async def test_ambiguous_speech_delivery_never_retries_or_rolls_back() -> None:
    model, body = FakeModel(), FakeEmbodiment()
    body.error = OSError("after dispatch")
    core = DeskBuddyOrchestrator(model, system_prompt="p", embodiment=body)
    out = await core.process_turn(TurnInput("speak", speak=True))
    assert out.speech_delivery == "unknown"
    assert body.spoken == [model.reply]
    assert core.state.committed_turns == 1
    await core.process_turn(TurnInput("text only"))
    assert body.spoken == [model.reply]
    assert core.state.committed_turns == 2


async def test_speech_cancellation_after_commit_preserves_turn() -> None:
    model, body = FakeModel(), FakeEmbodiment()
    body.release = asyncio.Event()
    core = DeskBuddyOrchestrator(model, system_prompt="p", embodiment=body)
    task = asyncio.create_task(core.process_turn(TurnInput("speak", speak=True)))
    await asyncio.wait_for(body.started.wait(), timeout=1)
    assert core.state.committed_turns == 1
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert body.spoken == [model.reply] and core.state.committed_turns == 1
    await core.process_turn(TurnInput("next"))
    assert core.state.committed_turns == 2


async def test_fake_transport_and_embodiment_delivery_once_with_repeated_text() -> None:
    model, body = FakeModel(), FakeEmbodiment()
    transport = FakeTransport(TurnInput("same", speak=True), TurnInput("same", speak=True))
    core = DeskBuddyOrchestrator(model, system_prompt="p", transport=transport, embodiment=body)
    one = await core.poll_once()
    assert one is not None and one.transport_delivery == "delivered"
    transport.error = OSError("possibly delivered")
    two = await core.poll_once()
    assert two is not None and two.transport_delivery == "unknown"
    assert await core.poll_once() is None
    assert [event.turn_index for event in transport.received] == [1, 2]
    assert all(
        isinstance(reply, TransportReply) and not hasattr(reply, "context")
        for reply in transport.received
    )
    assert body.spoken == [model.reply, model.reply]
    assert core.state.committed_turns == 2


async def test_lifecycle_health_and_close_once() -> None:
    model = FakeModel()
    core = DeskBuddyOrchestrator(model, system_prompt="p")
    assert (await core.health()).available
    await core.aclose()
    await core.aclose()
    assert model.close_count == 1
    with pytest.raises(ProviderError, match="closed"):
        await core.process_turn(TurnInput("too late"))


def test_import_has_no_heavy_or_legacy_side_effects() -> None:
    source = Path(__file__).resolve().parents[1] / "src"
    code = """
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {
            'BotCortex', 'helpers', 'torch', 'transformers', 'deepspeed',
            'accelerate', 'openai', 'picoh', 'pyaudio', 'cv2', 'whisper',
            'dialogue_management', 'robot_client',
        }:
            raise AssertionError('heavy import: ' + fullname)
sys.meta_path.insert(0, Block())
import deskbuddy.core
"""
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        env={**os.environ, "PYTHONPATH": str(source)},
        timeout=10,
    )


async def test_generation_has_single_deadline_with_staggered_start_and_cleanup():
    model = FakeModel()
    cleanup_complete = asyncio.Event()
    cancels = []

    async def complete(request):
        model.requests.append(request)
        model.started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cancels.append("generation")
            try:
                # Longer than the offset of child startup from owner deadline.
                await asyncio.sleep(0.12)
            except asyncio.CancelledError:
                cancels.append("cleanup interrupted")
                raise
            cleanup_complete.set()
            raise

    model.complete = complete
    core = DeskBuddyOrchestrator(
        model, system_prompt="Synthetic", limits=CoreLimits(turn_timeout=0.15)
    )
    original = core._generate

    async def stagger(turn):
        # The previous nested timeout started here, after the owner deadline.
        await asyncio.sleep(0.06)
        return await original(turn)

    core._generate = stagger
    with pytest.raises(ProviderError) as error:
        await core.process_turn(TurnInput("Synthetic"))
    assert error.value.kind == "timeout"
    assert model.started.is_set() and cleanup_complete.is_set()
    assert cancels == ["generation"]
    assert core.state.committed_turns == 0
