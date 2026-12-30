"""Explicit local subprocess/bundle boundary for native-alignment speech.

Only trusted application composition can supply the fixed executable/arguments,
bundle root and voice pins. The request carries no model, path, shell or endpoint.
No network or device operation is implemented here.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from deskbuddy.aligned_speech import (
    HOP,
    MAX_SAMPLES,
    MAX_WAV_BYTES,
    RATE,
    AlignedSpeech,
    PhonemeSpan,
    SpeechError,
    SpeechRequest,
    require,
)
from deskbuddy.async_boundary import await_owned

SCHEMA = "deskbuddy.larynx.offline.v1"
MAX_JSON = 262144
_ROOT_LOCK = threading.Lock()
_ACTIVE_ROOTS: set[Path] = set()
_QUARANTINED_ROOTS: set[Path] = set()


def strict_json(data: bytes, limit: int = MAX_JSON) -> Any:
    require(len(data) <= limit, "Speech JSON too large")

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            require(key not in result, "Duplicate speech JSON field")
            result[key] = value
        return result

    def invalid(_: str) -> Any:
        raise SpeechError("invalid_bundle", "Nonfinite speech JSON")

    try:
        return json.loads(data, object_pairs_hook=pairs, parse_constant=invalid)
    except (ValueError, RecursionError):
        raise SpeechError("invalid_bundle", "Malformed speech JSON") from None


def fields(value: Any, names: set[str]) -> dict[str, Any]:
    require(type(value) is dict and set(value) == names, "Unexpected speech fields")
    return value


def integer(value: Any, lower: int, upper: int) -> int:
    require(type(value) is int and lower <= value <= upper, "Invalid speech integer")
    return value


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True, slots=True)
class VoicePins:
    voice: str
    provenance: tuple[tuple[str, str], ...]
    inventory: tuple[tuple[int, str, str], ...]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.voice, str)
            or not 0 < len(self.voice) <= 128
            or type(self.provenance) is not tuple
            or not 1 <= len(self.provenance) <= 16
            or type(self.inventory) is not tuple
            or not 1 <= len(self.inventory) <= 1024
        ):
            raise SpeechError("configuration", "Invalid voice pin configuration")
        keys: set[str] = set()
        for key, digest in self.provenance:
            if (
                not isinstance(key, str)
                or not key
                or key in keys
                or not isinstance(digest, str)
                or not re.fullmatch(r"[a-f0-9]{64}", digest)
            ):
                raise SpeechError("configuration", "Invalid voice provenance")
            keys.add(key)
        ids: set[int] = set()
        for index, symbol, kind in self.inventory:
            if (
                type(index) is not int
                or not 0 <= index <= 65535
                or index in ids
                or not isinstance(symbol, str)
                or not 0 < len(symbol) <= 32
                or kind not in ("phoneme", "nonlexical")
            ):
                raise SpeechError("configuration", "Invalid pinned phoneme inventory")
            ids.add(index)


def validate_bundle(
    request: SpeechRequest, pins: VoicePins, metadata: bytes, wav: bytes, marker: bytes
) -> AlignedSpeech:
    require(type(wav) is bytes and len(wav) <= MAX_WAV_BYTES, "Oversized speech WAV")
    done = fields(
        strict_json(marker, 4096),
        {"request_id", "response_sha256", "wav_sha256", "load_s", "generation_s"},
    )
    require(
        done["request_id"] == request.request_id
        and done["response_sha256"] == sha(metadata)
        and done["wav_sha256"] == sha(wav),
        "Missing or mismatched completion receipt",
    )
    for key in ("load_s", "generation_s"):
        require(type(done[key]) in (int, float) and 0 <= done[key] <= 120, "Invalid worker timing")
    meta = fields(
        strict_json(metadata),
        {"schema", "request_id", "text_sha256", "voice", "provenance", "audio", "sentences"},
    )
    text_hash = sha(request.text.encode())
    require(
        meta["schema"] == SCHEMA
        and meta["request_id"] == request.request_id
        and meta["text_sha256"] == text_hash
        and meta["voice"] == pins.voice
        and meta["provenance"] == dict(pins.provenance),
        "Speech identity mismatch",
    )
    audio = fields(
        meta["audio"],
        {"filename", "sample_rate", "channels", "sample_bytes", "samples", "bytes", "sha256"},
    )
    count = integer(audio["samples"], 1, MAX_SAMPLES)
    require(
        audio["filename"] == "speech.wav"
        and integer(audio["sample_rate"], RATE, RATE) == RATE
        and integer(audio["channels"], 1, 1) == 1
        and integer(audio["sample_bytes"], 2, 2) == 2
        and type(wav) is bytes
        and 0 < len(wav) <= MAX_WAV_BYTES
        and integer(audio["bytes"], 44, MAX_WAV_BYTES) == len(wav)
        and audio["sha256"] == sha(wav),
        "Invalid audio receipt",
    )
    sentences = meta["sentences"]
    require(type(sentences) is list and 1 <= len(sentences) <= 4, "Invalid sentence count")
    inventory = {i: (symbol, kind) for i, symbol, kind in pins.inventory}
    spans: list[PhonemeSpan] = []
    position = 0
    for index, row in enumerate(sentences):
        # Sentence text is descriptive output of the trusted phonemizer. The
        # request digest binds the bundle to the input, but no normalization or
        # lexical equivalence contract proves sentence text equals that input.
        sentence = fields(row, {"index", "text", "frames", "start_sample", "end_sample", "tokens"})
        end = integer(sentence["end_sample"], 1, count)
        frames = integer(sentence["frames"], 1, MAX_SAMPLES // HOP)
        require(
            integer(sentence["index"], index, index) == index
            and isinstance(sentence["text"], str)
            and 0 < len(sentence["text"]) <= 240
            and integer(sentence["start_sample"], position, position) == position
            and end == position + frames * HOP,
            "Invalid sentence extent",
        )
        tokens = sentence["tokens"]
        require(type(tokens) is list and 1 <= len(tokens) <= 160, "Invalid token count")
        for raw in tokens:
            token = fields(
                raw, {"phoneme_id", "symbol", "kind", "frames", "start_sample", "end_sample"}
            )
            phone = integer(token["phoneme_id"], 0, 65535)
            n = integer(token["frames"], 0, frames)
            next_sample = position + n * HOP
            require(
                inventory.get(phone) == (token["symbol"], token["kind"])
                and integer(token["start_sample"], position, position) == position
                and integer(token["end_sample"], next_sample, next_sample) == next_sample
                and next_sample <= end,
                "Invalid native token extent",
            )
            spans.append(
                PhonemeSpan(index, phone, token["symbol"], token["kind"], position, next_sample)
            )
            position = next_sample
        require(position == end, "Incomplete sentence timing")
    require(position == count, "Incomplete speech timing")
    return AlignedSpeech(request.request_id, text_hash, pins.voice, wav, count, tuple(spans))


class WorkerInvocation(Protocol):
    async def run(self, request: SpeechRequest) -> bytes: ...


async def _bounded_read(stream: asyncio.StreamReader, limit: int) -> bytes:
    result = bytearray()
    while piece := await stream.read(min(4096, limit + 1 - len(result))):
        result.extend(piece)
        if len(result) > limit:
            raise SpeechError("worker_failure", "Speech worker output exceeded limit")
    return bytes(result)


def worker_creation_flags() -> int:
    """Windows no-console flag; zero on other platforms with no such symbol."""
    return int(getattr(subprocess, "CREATE_NO_WINDOW", 0)) if sys.platform == "win32" else 0


class SubprocessInvocation:
    """Trusted fixed argv, bounded stdin/stdout, no shell or automatic replay."""

    def __init__(self, command: tuple[str, ...]) -> None:
        if (
            not command
            or not Path(command[0]).is_absolute()
            or not all(isinstance(v, str) and v for v in command)
        ):
            raise SpeechError("configuration", "Provide fixed absolute local worker executable")
        self._command = command

    async def run(self, request: SpeechRequest) -> bytes:
        process = await asyncio.create_subprocess_exec(
            *self._command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            creationflags=worker_creation_flags(),
        )
        assert (
            process.stdin is not None and process.stdout is not None and process.stderr is not None
        )
        tasks: list[asyncio.Task[bytes]] = []
        try:
            body = json.dumps(
                {"schema": SCHEMA, "request_id": request.request_id, "text": request.text}
            ).encode()
            process.stdin.write(body)
            await process.stdin.drain()
            process.stdin.close()
            tasks = [
                asyncio.create_task(_bounded_read(process.stdout, 4096)),
                asyncio.create_task(_bounded_read(process.stderr, 65536)),
            ]
            receipt, _ = await asyncio.gather(*tasks)
            if await process.wait() != 0:
                raise SpeechError("worker_failure", "Speech worker failed")
            return receipt
        finally:
            try:
                if process.returncode is None:
                    process.kill()
                    async with asyncio.timeout(5):
                        await process.wait()
            finally:
                for task in tasks:
                    task.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)


def _read_artifact(path: Path, limit: int) -> bytes:
    require(
        path.is_file() and not path.is_symlink() and path.resolve() == path,
        "Missing or redirected speech artifact",
    )
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    require(len(data) <= limit, "Oversized speech artifact")
    return data


class LocalBundleSpeechProvider:
    """One active request; ambiguous cancellation/timeout retires the provider.

    A Linux child may survive termination of its Windows launcher until the
    independently configured worker deadline. This provider is quarantined
    after ambiguous outcomes rather than letting a subsequent turn overlap it.
    Use a new provider only after the owner has verified the worker is stopped.
    """

    def __init__(
        self, *, bundles: Path, pins: VoicePins, invocation: WorkerInvocation, timeout: float = 95
    ) -> None:
        if not bundles.is_absolute() or not bundles.is_dir() or not 0 < timeout <= 120:
            raise SpeechError("configuration", "Invalid local speech provider configuration")
        self._bundles = bundles.resolve()
        self._pins, self._invocation, self._timeout = pins, invocation, timeout
        self._used: set[str] = set()
        self._active = False
        self._quarantined = False

    async def synthesize(self, request: SpeechRequest) -> AlignedSpeech:
        if not isinstance(request, SpeechRequest):
            raise SpeechError("invalid_request", "Invalid typed speech request")
        if self._quarantined:
            raise SpeechError("quarantined", "Speech worker outcome is uncertain")
        if self._active:
            raise SpeechError("busy", "Speech worker already active")
        folder = self._bundles / request.request_id
        if request.request_id in self._used or folder.exists() or folder.is_symlink():
            raise SpeechError("duplicate_request", "Speech request already attempted")
        if len(self._used) >= 4096:
            raise SpeechError("capacity", "Speech request session limit reached")
        with _ROOT_LOCK:
            if self._bundles in _QUARANTINED_ROOTS:
                raise SpeechError("quarantined", "Speech worker outcome is uncertain")
            if self._bundles in _ACTIVE_ROOTS:
                raise SpeechError("busy", "Speech bundle root already active")
            if len(_ACTIVE_ROOTS) + len(_QUARANTINED_ROOTS) >= 64:
                raise SpeechError("capacity", "Speech worker root limit reached")
            _ACTIVE_ROOTS.add(self._bundles)
            self._used.add(request.request_id)
            self._active = True
        try:
            result = await await_owned(self._invocation.run(request), self._timeout)
            receipt = fields(
                strict_json(result, 4096),
                {"request_id", "status", "samples", "sentences", "load_s", "generation_s"},
            )
            require(
                receipt["request_id"] == request.request_id and receipt["status"] == "ok",
                "Speech worker receipt mismatch",
            )
            require(
                folder.is_dir() and not folder.is_symlink() and folder.resolve() == folder,
                "Missing or redirected speech bundle",
            )
            meta = _read_artifact(folder / "response.json", MAX_JSON)
            wav = _read_artifact(folder / "speech.wav", MAX_WAV_BYTES)
            marker = _read_artifact(folder / "complete.json", 4096)
            speech = validate_bundle(request, self._pins, meta, wav, marker)
            require(
                integer(receipt["samples"], 1, MAX_SAMPLES) == speech.samples,
                "Worker sample count mismatch",
            )
            require(
                integer(receipt["sentences"], 1, 4) == speech.spans[-1].sentence_index + 1,
                "Worker sentence count mismatch",
            )
            done = strict_json(marker, 4096)
            require(
                all(
                    type(receipt[key]) in (int, float) and receipt[key] == done[key]
                    for key in ("load_s", "generation_s")
                ),
                "Worker timing receipt mismatch",
            )
            return speech
        except asyncio.CancelledError:
            self._quarantined = True
            raise
        except TimeoutError:
            self._quarantined = True
            raise SpeechError("timeout", "Local speech worker timed out") from None
        except SpeechError:
            self._quarantined = True
            raise
        except Exception:
            self._quarantined = True
            raise SpeechError("worker_failure", "Local speech worker failed") from None
        finally:
            with _ROOT_LOCK:
                _ACTIVE_ROOTS.discard(self._bundles)
                if self._quarantined:
                    _QUARANTINED_ROOTS.add(self._bundles)
                self._active = False
