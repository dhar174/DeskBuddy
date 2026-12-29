"""Explicit lightweight composition; no implicit hardware or legacy runtime."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from deskbuddy.core.orchestrator import CoreLimits, DeskBuddyOrchestrator
from deskbuddy.core.protocols import ChatModel, Embodiment, RobotTransport
from deskbuddy.core.types import TransportReply, TurnInput
from deskbuddy.providers import CloudOpenAI, LocalOpenAICompatible
from deskbuddy.providers.cloud_budget import BudgetPolicy, CloudBudget
from deskbuddy.providers.openai_compatible import ClientFactory
from deskbuddy.settings import Settings, SettingsError


def create_conversation(
    settings: Settings,
    *,
    client_factory: ClientFactory | None = None,
    transport: RobotTransport | None = None,
    embodiment: Embodiment | None = None,
) -> DeskBuddyOrchestrator:
    """One provider per session. Disabled does not mean an implicit fallback."""
    if embodiment is not None and isinstance(transport, TranscriptReplyAdapter):
        raise SettingsError("Choose one speech delivery route, not both")
    timeout = settings.conversation_timeout_seconds
    model: ChatModel
    if settings.model_provider == "local":
        if not settings.local_model_id:
            raise SettingsError("Set DESKBUDDY_LOCAL_MODEL_ID for local conversation")
        local_key = settings.local_model_api_key
        model = LocalOpenAICompatible(
            model=settings.local_model_id,
            endpoint=settings.local_model_endpoint,
            api_key=local_key.get_secret_value() if local_key is not None else None,
            timeout=timeout,
            client_factory=client_factory,
        )
    elif settings.model_provider == "openai":
        cloud_key = settings.openai_api_key
        if cloud_key is None:
            raise SettingsError("OPENAI_API_KEY is required for cloud conversation")
        budget = None
        if settings.openai_budget_policy_file is not None:
            policy = BudgetPolicy.load(settings.openai_budget_policy_file)
            budget = CloudBudget(
                settings.data_dir / "openai-budget.sqlite3",
                policy,
                policy_path=settings.openai_budget_policy_file,
            )
        model = CloudOpenAI(
            model=settings.openai_model,
            api_key=cloud_key.get_secret_value(),
            timeout=timeout,
            max_output_tokens=settings.openai_max_output_tokens,
            budget=budget,
            client_factory=client_factory,
        )
    else:
        raise SettingsError("Set DESKBUDDY_MODEL_PROVIDER=local or openai for conversation")
    return DeskBuddyOrchestrator(
        model,
        system_prompt=settings.conversation_system_prompt,
        limits=CoreLimits(
            max_history_messages=settings.max_history_messages,
            max_history_chars=settings.max_history_chars,
            turn_timeout=timeout,
        ),
        transport=transport,
        embodiment=embodiment,
    )


class TranscriptReplyAdapter:
    """Bridge the existing acknowledged poll and existing reply speech command.

    No wire capability changes, no implicit camera/memory/tool/speech opt-ins in
    user turns. Only this explicit robot composition maps a committed reply to
    the existing speech command, once via publish, never via a second embodiment.
    """

    def __init__(
        self,
        next_transcript: Callable[[], Awaitable[str | None]],
        send_reply: Callable[[str], Awaitable[None]],
        *,
        stream: bool = False,
    ) -> None:
        self._next_transcript = next_transcript
        self._send_reply = send_reply
        self._stream = stream

    async def next_turn(self) -> TurnInput | None:
        text = await self._next_transcript()
        return None if text is None else TurnInput(text, stream=self._stream)

    async def publish(self, output: TransportReply) -> None:
        await self._send_reply(output.text)
