import sys

if "--robot-conversation" in sys.argv[1:]:
    from deskbuddy.robot_conversation import main as robot_main

    args = [arg for arg in sys.argv[1:] if arg != "--robot-conversation"]
    raise SystemExit(robot_main(args))

if any(flag in sys.argv[1:] for flag in ("--headless", "--chat", "--conversation", "--prompt")):
    from deskbuddy.cli import main as headless_main

    raise SystemExit(headless_main())

from deskbuddy.settings import SettingsError, load_settings

local_only = load_settings().model_provider != "openai"

import asyncio
import logging
from logging.handlers import RotatingFileHandler
import helpers
import time
from scipy.io.wavfile import write

# import sounddevice as sd
import keyboard
import whisper
from sys import byteorder
from array import array
from struct import pack

import wave

from random import *
import threading
import BotCortex

import tkinter as tk
from tkinter import messagebox

import robot_client as rc

button_text = ""

# async def button_clicked(text):
#     global button_text
#     # Store the button text as a string
#     button_text = text
#     print(button_text)
#     await BotCortex.load_all_models(button_text)

#     # Close the main window
#     root.destroy()
#     return


print("Select an option to start the bot \n")
# Create the main window
root = tk.Tk()

# Create a function that will be called when a button is clicked


# Create the four buttons


# Create global variables to enable movement and blinking to be turned on and off.
global moving, blinking

# Set these global variables to False for the time being.
moving = False
blinking = False

# Set a default eye shape.
defaultEyeshape = "Eyeball"

def chose_fast():
    global button_text
    button_text = "Fast"
    print(button_text)
    # Close the main window
    root.destroy()
    return


def chose_small():
    global button_text
    button_text = "Small"
    print(button_text)
    # Close the main window
    root.destroy()
    return


def chose_medium():
    global button_text
    button_text = "Medium"
    print(button_text)
    # Close the main window
    root.destroy()
    return


def chose_large():
    global button_text
    button_text = "Large"
    print(button_text)
    # Close the main window
    root.destroy()
    return


async def dispatch_reply(message, button_text, local_only, cortex=None):
    cortex = cortex or BotCortex
    if local_only:
        print("local only")
        if button_text == "Large":
            return await cortex.talk_history(message)
        elif button_text == "Small":
            return await cortex.talk_small(message)
        elif button_text == "Medium":
            return await cortex.talk_medium_with_history(message)
        else:
            return await cortex.talk_fast(message)
    else:
        print("not local only")
        if button_text == "Large":
            return await cortex.talk_history(message)
        elif button_text == "Small":
            return await cortex.talk_small(message)
        elif button_text == "Medium":
            return await cortex.talk_medium_API_with_history(message)
        else:
            return await cortex.talk_fast(message)


async def main(*, poller=None, max_turns=None):
    global local_only
    fast_button = tk.Button(root, text="Fast", command=lambda: chose_fast())
    small_button = tk.Button(root, text="Small", command=lambda: chose_small())
    medium_button = tk.Button(root, text="Medium", command=lambda: chose_medium())
    large_button = tk.Button(root, text="Large", command=lambda: chose_large())

    # Place the buttons in the main window
    fast_button.pack()
    small_button.pack()
    medium_button.pack()
    large_button.pack()

    local_only_tk = tk.BooleanVar()
    local_only_tk.set(local_only)
    local_only_checkbox = tk.Checkbutton(
        root, text="Local Only", variable=local_only_tk
    )
    local_only_checkbox.pack()

    workers_started = False
    try:
        root.mainloop()
        if not button_text:
            return
        local_only = local_only_tk.get()
        BotCortex.start_workers()
        workers_started = True
        await BotCortex.load_all_models(button_text, local_only)
        await helpers.load_models()

        transcript_poller = poller or rc.TranscriptPoller()
        backoff = 0.1
        last_poll_error = None
        handled_turns = 0
        while max_turns is None or handled_turns < max_turns:
            try:
                message = await transcript_poller.next_transcript()
            except Exception as exc:
                reason = type(exc).__name__
                detail = ""
                if isinstance(exc, rc.TransportError):
                    reason = getattr(exc.code, "value", exc.code)
                    if exc.message == rc.TRANSCRIPT_MODE_MISMATCH_MESSAGE:
                        detail = f" {exc.message}"
                elif isinstance(exc, rc.SettingsError):
                    detail = f" {exc}"
                unknown_command = (
                    exc.command if isinstance(exc, rc.ExecutionOutcomeUnknown) else None
                )
                error_key = (type(exc), reason, detail, unknown_command)
                if error_key != last_poll_error:
                    uncertain = (
                        " Transcript acknowledgement outcome is unknown."
                        if unknown_command == "ack_transcript"
                        else ""
                    )
                    print(
                        f"Transcript polling failed ({reason}).{detail}{uncertain} "
                        "Backing off before polling again."
                    )
                last_poll_error = error_key
                await asyncio.sleep(backoff)
                backoff = min(5.0, backoff * 2)
                continue

            backoff = 0.1
            last_poll_error = None
            if message is None:
                await asyncio.sleep(0.1)
                continue

            print("User: " + message)
            try:
                reply = await dispatch_reply(message, button_text, local_only)
            except Exception as exc:
                print(f"Could not generate a reply ({type(exc).__name__}); continuing to poll.")
            else:
                if not isinstance(reply, str):
                    print("Could not generate a text reply; continuing to poll.")
                    continue
                reply = reply.replace("\n", " ").strip()
                if reply:
                    print("Cooper: " + reply)
                    try:
                        await rc.send_reply(reply)
                    except rc.ExecutionOutcomeUnknown as exc:
                        print(
                            f"Ambiguous execution outcome for command '{exc.command}' "
                            f"(request_id={exc.request_id}): {exc}. "
                            "Will not automatically retry physical speech action."
                        )
                    except rc.TransportError as exc:
                        reason = getattr(exc.code, "value", exc.code)
                        print(f"Could not confirm speech delivery ({reason}); continuing to poll.")
                    except Exception as exc:
                        print(
                            f"Could not confirm speech delivery ({type(exc).__name__}); "
                            "continuing to poll."
                        )
            finally:
                handled_turns += 1
    finally:
        try:
            if workers_started:
                BotCortex.shutdown_workers()
        finally:
            await rc.close_client()



def configure_botcortex_logging():
    logger = logging.getLogger("BotCortex")
    logger.setLevel(logging.WARNING)
    logger.propagate = False
    if logger.handlers:
        return
    if sys.stderr is None:
        try:
            cache_dir = load_settings().cache_dir
            cache_dir.mkdir(parents=True, exist_ok=True)
            handler = RotatingFileHandler(
                cache_dir / "botcortex.log",
                maxBytes=256 * 1024,
                backupCount=1,
                encoding="utf-8",
            )
        except (OSError, SettingsError) as error:
            handler = logging.NullHandler()
            warning = (
                "Cannot load the settings for BotCortex diagnostics."
                if isinstance(error, SettingsError)
                else "Cannot write BotCortex diagnostics to the configured cache directory."
            )

            def show_logging_warning():
                try:
                    messagebox.showwarning(
                        "DeskBuddy diagnostics",
                        warning,
                        parent=root,
                    )
                except tk.TclError:
                    pass

            # Wait until the model chooser is running before showing a dialog.
            try:
                root.after_idle(show_logging_warning)
            except tk.TclError:
                pass
    else:
        handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    logger.addHandler(handler)


if __name__ == "__main__":
    configure_botcortex_logging()
    asyncio.run(main())
