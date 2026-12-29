"""Shared boundary for SDK environment options that bypass explicit settings."""

from __future__ import annotations

import os

AMBIENT_HEADER_ERROR = (
    "OPENAI_CUSTOM_HEADERS is unsupported; unset it before starting DeskBuddy conversation"
)


def ambient_headers_configured() -> bool:
    """Do not parse, copy, display or modify arbitrary ambient request headers.

    OpenAI SDK versions can merge this variable into default request headers
    after selecting the explicit key and endpoint. Reject it rather than send
    credentials or unrecognized private data to a different inference server.
    """
    return bool(os.environ.get("OPENAI_CUSTOM_HEADERS"))
