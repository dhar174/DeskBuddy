"""Explicit one-shot API diagnostic and worker-compatible legacy request adapter."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from deskbuddy.sdk_environment import AMBIENT_HEADER_ERROR, ambient_headers_configured
from deskbuddy.settings import Settings, SettingsError


class CloudRequestError(RuntimeError):
    """Redacted cloud capability/request failure, distinct from invalid settings."""


class LegacyCloudClient:
    """Lazy per-request synchronous SDK instance for retained LegacyWorker calls.

    The exact legacy model selection and classifier request shape are retained.
    Retired endpoint/model failures are explicit, not silently routed elsewhere.
    No mutable SDK globals, implicit retry, proxy or credential environment fallback.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def _request(self, *, chat: bool, **kwargs: Any) -> Any:
        if (
            self._settings.openai_budget_enabled
            or self._settings.openai_budget_policy_file is not None
        ):
            raise SettingsError(
                "Budget guard enabled: use modern conversation instead of legacy cloud requests"
            )
        if ambient_headers_configured():
            raise SettingsError(AMBIENT_HEADER_ERROR)
        key = self._settings.openai_api_key
        if key is None:
            raise SettingsError("OpenAI request requires OPENAI_API_KEY")
        try:
            sdk = import_module("openai")
        except ModuleNotFoundError as error:
            if error.name != "openai":
                raise
            raise CloudRequestError(
                "Install the OpenAI extra: uv sync --locked --extra cloud"
            ) from None
        if not hasattr(sdk, "OpenAI"):
            raise CloudRequestError(
                "Install the modern OpenAI extra: uv sync --locked --extra cloud"
            )
        httpx = import_module("httpx")
        if ambient_headers_configured():
            raise SettingsError(AMBIENT_HEADER_ERROR)
        try:
            with httpx.Client(trust_env=False, follow_redirects=False) as http_client:
                with sdk.OpenAI(
                    api_key=key.get_secret_value(),
                    base_url="https://api.openai.com/v1",
                    timeout=30,
                    max_retries=0,
                    organization="",
                    project="",
                    http_client=http_client,
                ) as client:
                    resource = client.chat.completions if chat else client.completions
                    result = resource.create(**kwargs)
                    dump = getattr(result, "model_dump", None)
                    return dump() if callable(dump) else result
        except Exception as error:
            # No SDK body, credentials, endpoint or private prompt echoed.
            raise CloudRequestError(
                f"OpenAI request failed ({type(error).__name__}); check credentials, model and network"
            ) from None

    def chat_create(self, **kwargs: Any) -> Any:
        return self._request(chat=True, **kwargs)

    def completion_create(self, **kwargs: Any) -> Any:
        return self._request(chat=False, **kwargs)


def _extract_content(response: Any) -> str:
    """Return a string chat reply, rejecting malformed SDK response shapes safely."""
    try:
        choices = response["choices"]
        if not isinstance(choices, list) or not choices:
            raise CloudRequestError("OpenAI returned an invalid chat completion response")
        message = choices[0]["message"]
        content = message["content"]
    except (KeyError, IndexError, TypeError):
        raise CloudRequestError("OpenAI returned an invalid chat completion response") from None

    if not isinstance(content, str):
        raise CloudRequestError("OpenAI returned an invalid chat completion response")
    return content


def request_reply(settings: Settings, prompt: str) -> str:
    """Explicit single API diagnostic; no history, classifiers or robot actions."""
    if settings.model_provider != "openai" or settings.openai_api_key is None:
        raise SettingsError("API diagnostic requires model_provider=openai and OPENAI_API_KEY")
    if not prompt.strip():
        raise SettingsError("API diagnostic prompt must not be blank")
    response = LegacyCloudClient(settings).chat_create(
        model=settings.openai_model,
        messages=[{"role": "user", "content": prompt}],
        max_completion_tokens=settings.openai_max_output_tokens,
    )
    return _extract_content(response)
