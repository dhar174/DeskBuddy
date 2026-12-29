"""Canonical conversation history normalization, bounding, and reply guards.

Stdlib-only helper module shared by the retained legacy ``BotCortex`` paths
and CPU-only contract tests so history shape, bounds, and empty-output rules
stay identical across local and cloud modes without importing heavy runtimes.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

Role = Literal["system", "user", "assistant"]
DEFAULT_MAX_HISTORY_MESSAGES = 20
DEFAULT_MAX_HISTORY_CHARS = 8000
DEFAULT_HISTORY_CHECKPOINT_TURNS = 10

_VALID_ROLES: frozenset[str] = frozenset({"system", "user", "assistant"})
_USER_PREFIXES = ("Human:", "User:", "You:")
_ASSISTANT_PREFIXES = ("Cooper:",)
_SPEAKER_NAMES_LOWER = frozenset({"you", "human", "user", "cooper"})
_CLOUD_SPEAKER_MARKERS = ("Response:", "Cooper:", "Human:", "User:", "You:")
_CLOUD_TRANSCRIPT_ECHO = re.compile(r"^(?:Human|User|You):.*?(?<!\S)Cooper:\s*", re.DOTALL)


@dataclass(frozen=True, slots=True)
class HistoryEntry:
    """Single validated conversation message entry."""

    role: Role
    content: str

    def to_openai_message(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}

    def to_legacy_line(self) -> str:
        prefix = "Human" if self.role == "user" else "Cooper"
        return f"{prefix}: {self.content}"


def normalize_text(value: object) -> str | None:
    """Return stripped text when ``value`` is a non-blank string, else ``None``."""
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def parse_legacy_line(line: object) -> HistoryEntry | None:
    """Parse one legacy ``history`` string into a typed ``HistoryEntry``."""
    cleaned = normalize_text(line)
    if cleaned is None:
        return None
    for prefix in _USER_PREFIXES:
        if cleaned.startswith(prefix):
            body = normalize_text(cleaned[len(prefix) :])
            return HistoryEntry("user", body) if body is not None else None
    for prefix in _ASSISTANT_PREFIXES:
        if cleaned.startswith(prefix):
            body = normalize_text(cleaned[len(prefix) :])
            return HistoryEntry("assistant", body) if body is not None else None
    return HistoryEntry("user", cleaned)


def normalize_legacy_lines(lines: Iterable[object]) -> tuple[HistoryEntry, ...]:
    """Convert an iterable of legacy string entries into validated entries."""
    result: list[HistoryEntry] = []
    for line in lines:
        entry = parse_legacy_line(line)
        if entry is not None:
            result.append(entry)
    return tuple(result)


def normalize_openai_messages(
    messages: Iterable[object],
    *,
    system_prompt: str | None = None,
) -> tuple[HistoryEntry, ...]:
    """Normalize committed OpenAI-style history to complete user/assistant turns.

    Pin the first system prompt (or an explicit override). An unmatched user or
    assistant message is not a completed historical turn: discard it instead of
    letting it contaminate role ordering when the next prompt is appended.
    """
    pinned_system: HistoryEntry | None = None
    cleaned_system = normalize_text(system_prompt)
    if cleaned_system is not None:
        pinned_system = HistoryEntry("system", cleaned_system)

    conversation: list[HistoryEntry] = []
    pending_user: HistoryEntry | None = None
    for raw in messages:
        if not isinstance(raw, Mapping):
            continue
        role = raw.get("role")
        if not isinstance(role, str) or role not in _VALID_ROLES:
            continue
        content = normalize_text(raw.get("content"))
        if content is None:
            continue
        if role == "system":
            if pinned_system is None:
                pinned_system = HistoryEntry("system", content)
            continue
        if role == "user":
            # The most recent user message is the only adjacent candidate for
            # the next assistant reply; earlier unmatched prompts are dropped.
            pending_user = HistoryEntry("user", content)
        elif pending_user is not None:
            conversation.extend((pending_user, HistoryEntry("assistant", content)))
            pending_user = None

    if pinned_system is not None:
        return (pinned_system, *conversation)
    return tuple(conversation)


def bound_history(
    entries: Sequence[HistoryEntry],
    *,
    max_messages: int = DEFAULT_MAX_HISTORY_MESSAGES,
    max_chars: int = DEFAULT_MAX_HISTORY_CHARS,
) -> tuple[HistoryEntry, ...]:
    """Bound non-system entries by message count and character budget.

    Drops oldest complete ``(user, assistant)`` pairs first so the retained
    history does not start with an orphaned assistant reply. The newest pair
    (or newest single entry) is kept intact even if it alone exceeds
    ``max_chars`` so a just-committed turn is never silently erased.
    """
    if max_messages < 2:
        raise ValueError("max_messages must be at least 2")
    if max_chars < 1:
        raise ValueError("max_chars must be positive")

    system_entry: HistoryEntry | None = None
    conversation: list[HistoryEntry] = []
    for entry in entries:
        if entry.role == "system":
            if system_entry is None:
                system_entry = entry
            continue
        conversation.append(entry)

    def _char_count(items: Sequence[HistoryEntry]) -> int:
        return sum(len(item.content) for item in items)

    while len(conversation) > max_messages or _char_count(conversation) > max_chars:
        min_keep = (
            2
            if (
                len(conversation) >= 2
                and conversation[-2].role == "user"
                and conversation[-1].role == "assistant"
            )
            else 1
        )
        if len(conversation) <= min_keep:
            break
        if (
            len(conversation) - 2 >= min_keep
            and conversation[0].role == "user"
            and conversation[1].role == "assistant"
        ):
            del conversation[:2]
        else:
            del conversation[0]

    if system_entry is not None:
        return (system_entry, *conversation)
    return tuple(conversation)


def append_turn(
    entries: Sequence[HistoryEntry],
    user_text: str,
    assistant_reply: str,
    *,
    max_messages: int = DEFAULT_MAX_HISTORY_MESSAGES,
    max_chars: int = DEFAULT_MAX_HISTORY_CHARS,
) -> tuple[HistoryEntry, ...]:
    """Append a validated ``(user, assistant)`` pair and apply history bounds."""
    user_clean = normalize_text(user_text)
    reply_clean = normalize_text(assistant_reply)
    if user_clean is None or reply_clean is None:
        raise ValueError("Both user_text and assistant_reply must be non-blank strings")
    combined = (
        *entries,
        HistoryEntry("user", user_clean),
        HistoryEntry("assistant", reply_clean),
    )
    return bound_history(combined, max_messages=max_messages, max_chars=max_chars)


def project_legacy_lines(entries: Sequence[HistoryEntry]) -> list[str]:
    """Project non-system entries to legacy ``history: list[str]`` lines."""
    return [entry.to_legacy_line() for entry in entries if entry.role != "system"]


def project_openai_messages(
    entries: Sequence[HistoryEntry],
    *,
    system_message: Mapping[str, str] | None = None,
) -> list[dict[str, str]]:
    """Project entries to OpenAI dict messages with at most one leading system message."""
    system_content = (
        normalize_text(system_message.get("content")) if system_message is not None else None
    )
    normalized = normalize_openai_messages(
        (entry.to_openai_message() for entry in entries),
        system_prompt=system_content,
    )
    return [entry.to_openai_message() for entry in normalized]


def history_to_context_text(
    entries: Sequence[HistoryEntry],
    *,
    separator: str = "    ",
) -> str:
    """Format non-system entries for summarization, NER, and topic extraction."""
    return separator.join(project_legacy_lines(entries))


def clean_large_decoded_output(
    decoded: object,
    prompts: Sequence[str] = (),
    names: Sequence[str] = (),
) -> str:
    """Strip echoed prompts, newlines, and leading speaker prefixes safely."""
    if not isinstance(decoded, str):
        return ""
    text = decoded
    for prompt in prompts:
        if prompt:
            text = text.replace(prompt, "")
    text = text.strip()
    if not text:
        return ""
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    if not first_line:
        return ""
    colon = first_line.find(":")
    if colon != -1:
        speaker = first_line[:colon].strip()
        if speaker.lower() in _SPEAKER_NAMES_LOWER or speaker in names:
            first_line = first_line[colon + 1 :].strip()
    return first_line


def extract_openai_chat_content(response: object) -> str:
    """Safely extract non-blank chat completion content or return ``''``."""
    if not isinstance(response, Mapping):
        return ""
    choices = response.get("choices")
    if not isinstance(choices, Sequence) or isinstance(choices, (str, bytes)) or not choices:
        return ""
    first_choice = choices[0]
    if not isinstance(first_choice, Mapping):
        return ""
    message = first_choice.get("message")
    if not isinstance(message, Mapping):
        return ""
    return normalize_text(message.get("content")) or ""


def clean_cloud_reply(value: object) -> str:
    """Normalize cloud reply strings, stripping legacy wrapper prefixes safely."""
    text = normalize_text(value)
    if text is None:
        return ""
    # Strip a recognized outer response wrapper, then at most one speaker
    # envelope. Once the assistant delimiter has been consumed, leading
    # labels inside the actual reply are content rather than more delimiters.
    response_wrapper = text.startswith("Response:")
    if response_wrapper:
        text = text[len("Response:") :].strip()
    echo = _CLOUD_TRANSCRIPT_ECHO.match(text)
    if echo is not None:
        text = text[echo.end() :].strip()
    elif text.startswith("Cooper:"):
        text = text[len("Cooper:") :].strip()
    elif not response_wrapper:
        marker = next((prefix for prefix in _USER_PREFIXES if text.startswith(prefix)), None)
        if marker is not None:
            text = text[len(marker) :].strip()
    return "" if text in _CLOUD_SPEAKER_MARKERS else text
