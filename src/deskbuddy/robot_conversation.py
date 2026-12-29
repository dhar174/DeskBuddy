"""Opt-in robot conversation over the existing authenticated transcript channel."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Sequence

from deskbuddy.conversation import TranscriptReplyAdapter, create_conversation
from deskbuddy.core.types import ProviderError
from deskbuddy.settings import Settings, SettingsError, load_settings


async def run(settings: Settings, *, stream: bool = False) -> None:
    # Root transport module is available in the checked-out application. This
    # mode deliberately does not import legacy model/gui/microphone modules.
    import robot_client

    poller = robot_client.TranscriptPoller()
    transport = TranscriptReplyAdapter(
        poller.next_transcript, robot_client.send_reply, stream=stream
    )
    core = create_conversation(settings, transport=transport)
    try:
        while True:
            try:
                output = await core.poll_once()
                if output is None:
                    await asyncio.sleep(0.1)
                elif output.transport_delivery != "delivered":
                    print("Robot reply delivery uncertain; not resending.", file=sys.stderr)
            except ProviderError as error:
                print(f"Robot conversation failed ({error.kind}): {error}", file=sys.stderr)
                await asyncio.sleep(1)
    finally:
        try:
            await core.aclose()
        finally:
            await robot_client.close_client()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run modern DeskBuddy with existing robot transport"
    )
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--env-file", type=Path)
    arguments = parser.parse_args(argv)
    # robot_client reads transport settings itself from the environment. Require
    # the same explicit config, rather than permitting two different endpoints.
    if arguments.config is not None or arguments.env_file is not None:
        parser.error(
            "For robot mode set DESKBUDDY_CONFIG_FILE / DESKBUDDY_ENV_FILE in the environment"
        )
    try:
        asyncio.run(run(load_settings(), stream=arguments.stream))
    except (SettingsError, ValueError, ProviderError) as error:
        print(f"Robot conversation unavailable: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    return 0
