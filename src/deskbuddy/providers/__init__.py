"""Provider adapters with no SDK, model weights, or hardware imports at startup."""

from deskbuddy.providers.openai_compatible import CloudOpenAI, LocalOpenAICompatible

__all__ = ["CloudOpenAI", "LocalOpenAICompatible"]
