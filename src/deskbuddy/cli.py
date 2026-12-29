"""Offline configuration validation. Never imports the legacy application."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Sequence

from deskbuddy.settings import Settings, SettingsError, load_settings


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate DeskBuddy configuration without starting hardware or models"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--headless", action="store_true", help="offline bootstrap (the default)")
    parser.add_argument("--config", type=Path, help="TOML with a [deskbuddy] table")
    parser.add_argument("--env-file", type=Path, help="explicit dotenv file")
    mode.add_argument(
        "--prompt", help="explicitly send one OpenAI API diagnostic request (may incur API charges)"
    )
    mode.add_argument("--chat", help="one modern conversation turn using the selected provider")
    mode.add_argument("--conversation", action="store_true", help="interactive modern conversation")
    parser.add_argument(
        "--stream", action="store_true", help="buffer a modern provider stream until completion"
    )
    arguments = parser.parse_args(argv)
    if arguments.stream and arguments.chat is None and not arguments.conversation:
        parser.error("--stream requires --chat or --conversation")
    try:
        settings = load_settings(config_file=arguments.config, env_file=arguments.env_file)
    except SettingsError as error:
        print(f"Invalid DeskBuddy configuration: {error}", file=sys.stderr)
        return 2
    if arguments.chat is not None or arguments.conversation:
        from deskbuddy.core.types import ProviderError

        try:
            return asyncio.run(
                _conversation(settings, prompt=arguments.chat, stream=arguments.stream)
            )
        except (SettingsError, ValueError) as error:
            print(f"Invalid conversation input: {error}", file=sys.stderr)
            return 2
        except ProviderError as error:
            print(f"DeskBuddy conversation failed ({error.kind}): {error}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            return 130
    if arguments.prompt is not None:
        from deskbuddy.cloud import CloudRequestError, request_reply

        try:
            reply = request_reply(settings, arguments.prompt)
        except SettingsError as error:
            print(f"Invalid cloud diagnostic input: {error}", file=sys.stderr)
            return 2
        except CloudRequestError as error:
            print(f"DeskBuddy cloud diagnostic failed: {error}", file=sys.stderr)
            return 1
        print(reply)
        return 0
    installed: dict[str, str | None] = {}
    for capability, distribution in {
        "cloud": "openai",
        "local": "transformers",
        "speech": "openai-whisper",
        "vision": "opencv-python-headless",
        "picoh": "picoh",
    }.items():
        try:
            installed[capability] = version(distribution)
        except PackageNotFoundError:
            installed[capability] = None
    print(
        json.dumps(
            {
                "status": "configuration valid",
                "mode": "headless",
                "model_provider": settings.model_provider,
                "data_dir": str(settings.data_dir),
                "cache_dir": str(settings.cache_dir),
                "optional_distributions": installed,
            },
            indent=2,
        )
    )
    return 0


async def _conversation(settings: Settings, *, prompt: str | None, stream: bool) -> int:
    from deskbuddy.conversation import create_conversation
    from deskbuddy.core.types import ProviderError, TurnInput

    if prompt is not None and not prompt.strip():
        raise SettingsError("Conversation prompt must not be blank")
    core = create_conversation(settings)
    try:
        if prompt is not None:
            print((await core.process_turn(TurnInput(prompt, stream=stream))).response.text)
            return 0
        while True:
            try:
                text = input("You: ")
            except EOFError:
                return 0
            if text.strip() == "/quit":
                return 0
            if not text.strip():
                continue
            try:
                output = await core.process_turn(TurnInput(text, stream=stream))
                print(f"Cooper: {output.response.text}")
            except ProviderError as error:
                print(f"DeskBuddy conversation failed ({error.kind}): {error}", file=sys.stderr)
    finally:
        await core.aclose()
