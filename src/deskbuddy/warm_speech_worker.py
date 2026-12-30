"""Bounded, owner-configured persistent local speech-worker lifecycle.

This module chooses no device, model, executable, or network service. The
trusted application provides fixed local argv and a private worker identity;
requests carry only text and ID. No subprocess starts until prewarm/run.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from deskbuddy.aligned_speech import AlignedSpeech, SpeechError, SpeechRequest
from deskbuddy.local_speech_worker import (
    LocalBundleSpeechProvider,
    VoicePins,
    strict_json,
    worker_creation_flags,
)


def digest(path: Path) -> str:
    if not path.is_file() or path.is_symlink() or path.resolve() != path:
        raise SpeechError("configuration", "Warm worker pin missing or redirected")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok: bool, kind: str, message: str) -> None:
    if not ok:
        raise SpeechError(kind, message)


class WarmInvocation:
    """One process/session. No automatic reopen, retry or replay."""

    def __init__(
        self,
        *,
        command: tuple[str, ...],
        worker: Path,
        worker_sha256: str,
        profile_sha256: str,
        max_turns: int = 8,
        spawn: Callable[..., Awaitable[asyncio.subprocess.Process]] | None = None,
        timeout: float = 15.0,
    ) -> None:
        check(
            bool(command)
            and all(isinstance(v, str) and bool(v) for v in command)
            and Path(command[0]).is_absolute()
            and worker.is_absolute()
            and worker.resolve() == worker
            and isinstance(worker_sha256, str)
            and re.fullmatch(r"[a-f0-9]{64}", worker_sha256) is not None
            and isinstance(profile_sha256, str)
            and re.fullmatch(r"[a-f0-9]{64}", profile_sha256) is not None
            and type(max_turns) is int
            and 1 <= max_turns <= 8
            and type(timeout) in (float, int)
            and 0 < timeout <= 20,
            "configuration",
            "Warm worker configuration invalid",
        )
        self.command = command
        self.worker = worker
        self.worker_sha256 = worker_sha256
        self.profile_sha256 = profile_sha256
        self.max_turns = max_turns
        self._spawn = spawn or asyncio.create_subprocess_exec
        self.timeout = timeout
        self.proc: asyncio.subprocess.Process | None = None
        self.stderr_task: asyncio.Task[None] | None = None
        self.active = False
        self.opening = False
        self.closed = False
        self.closing = False
        self.quarantined = False
        self.cleanup_uncertain = False
        self.used: set[str] = set()
        self.ready: dict[str, Any] | None = None

    def _usable(self) -> None:
        check(
            not self.closed and not self.quarantined,
            "quarantined",
            "Warm worker retired",
        )
        check(
            not self.opening and not self.closing,
            "busy",
            "Warm worker opening or closing",
        )

    async def _stderr(self) -> None:
        assert self.proc is not None and self.proc.stderr is not None
        remaining = 65536
        while True:
            data = await self.proc.stderr.read(min(4096, remaining + 1))
            if not data:
                return
            remaining -= len(data)
            check(remaining >= 0, "worker_failure", "Warm worker stderr bound exceeded")

    def _stderr_check(self) -> None:
        if self.stderr_task is not None and self.stderr_task.done():
            check(
                not self.stderr_task.cancelled(),
                "worker_failure",
                "Warm worker stderr cancelled",
            )
            error = self.stderr_task.exception()
            check(error is None, "worker_failure", "Warm worker stderr overflow")

    async def _line(self) -> bytes:
        check(self.proc is not None, "worker_failure", "Warm worker unavailable")
        assert self.proc is not None and self.proc.stdout is not None
        raw = await self.proc.stdout.readline()
        check(
            0 < len(raw) <= 4096 and raw.endswith(b"\n"),
            "worker_failure",
            "Warm response missing or oversized",
        )
        self._stderr_check()
        return raw

    async def _write(self, obj: dict[str, Any]) -> None:
        frame = json.dumps(obj, separators=(",", ":")).encode() + b"\n"
        check(len(frame) <= 65536, "invalid_request", "Warm request too large")
        assert self.proc is not None and self.proc.stdin is not None
        self.proc.stdin.write(frame)
        await self.proc.stdin.drain()

    async def _start(self) -> None:
        self._usable()
        if self.proc is not None:
            check(
                self.proc.returncode is None,
                "worker_failure",
                "Warm worker exited; no reopen",
            )
            return
        self.opening = True
        try:
            check(
                digest(self.worker) == self.worker_sha256,
                "configuration",
                "Warm worker pin mismatch",
            )
            self.proc = await self._spawn(
                *self.command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=4096,
                creationflags=worker_creation_flags(),
            )
            check(
                self.proc.stdin is not None
                and self.proc.stdout is not None
                and self.proc.stderr is not None,
                "worker_failure",
                "Warm worker pipes missing",
            )
            self.stderr_task = asyncio.create_task(self._stderr())
            ready = strict_json(await self._line(), 4096)
            check(
                type(ready) is dict
                and set(ready)
                == {
                    "status",
                    "worker_variant",
                    "synthesis_profile",
                    "max_turns",
                    "load_s",
                }
                and ready["status"] == "ready"
                and ready["worker_variant"] == self.worker_sha256
                and ready["synthesis_profile"] == self.profile_sha256
                and ready["max_turns"] == self.max_turns
                and type(ready["load_s"]) in (float, int)
                and 0 <= ready["load_s"] <= 100,
                "worker_failure",
                "Warm worker ready pin mismatch",
            )
            self.ready = ready
        finally:
            self.opening = False

    async def _retire(self) -> None:
        self.quarantined = True
        self.closed = True
        try:
            if self.proc is not None and self.proc.returncode is None:
                # Mark uncertainty before attempting termination. A launcher
                # kill (successful or not) cannot prove a WSL child stopped.
                self.cleanup_uncertain = True
                try:
                    self.proc.kill()
                except ProcessLookupError:
                    pass
                except BaseException:
                    # Never replace the original worker failure or cancellation.
                    pass
                try:
                    async with asyncio.timeout(5):
                        await self.proc.wait()
                except BaseException:
                    pass
        finally:
            if self.stderr_task is not None:
                self.stderr_task.cancel()
                with contextlib.suppress(BaseException):
                    await self.stderr_task

    async def prewarm(self) -> None:
        self._usable()
        check(not self.active, "busy", "Warm worker active")
        try:
            async with asyncio.timeout(self.timeout):
                await self._start()
        except BaseException:
            await self._retire()
            raise

    async def run(self, request: SpeechRequest) -> bytes:
        self._usable()
        check(
            isinstance(request, SpeechRequest),
            "invalid_request",
            "Expected typed speech request",
        )
        check(not self.active, "busy", "Warm worker active")
        check(
            request.request_id not in self.used and len(self.used) < self.max_turns,
            "duplicate_request",
            "Warm session capacity or duplicate",
        )
        self.used.add(request.request_id)
        self.active = True
        try:
            async with asyncio.timeout(self.timeout):
                await self._start()
                await self._write(
                    {
                        "op": "synthesize",
                        "request": {
                            "schema": "deskbuddy.larynx.offline.v1",
                            "request_id": request.request_id,
                            "text": request.text,
                        },
                    }
                )
                raw = await self._line()
                row = strict_json(raw, 4096)
                check(
                    type(row) is dict
                    and set(row)
                    == {
                        "request_id",
                        "status",
                        "samples",
                        "sentences",
                        "load_s",
                        "generation_s",
                    }
                    and row["request_id"] == request.request_id
                    and row["status"] == "ok",
                    "worker_failure",
                    "Warm receipt mismatch",
                )
                return raw
        except BaseException:
            await self._retire()
            raise
        finally:
            self.active = False

    async def aclose(self) -> None:
        if self.closed:
            return
        check(
            not self.active and not self.opening and not self.closing,
            "busy",
            "Warm worker active or closing; cancel first",
        )
        self.closing = True
        try:
            if self.proc is not None:
                async with asyncio.timeout(5):
                    if self.proc.returncode is None and len(self.used) < self.max_turns:
                        await self._write({"op": "close"})
                        check(
                            strict_json(await self._line(), 4096) == {"status": "closed"},
                            "worker_failure",
                            "Warm close receipt mismatch",
                        )
                    check(
                        await self.proc.wait() == 0,
                        "worker_failure",
                        "Warm worker close failed",
                    )
                self._stderr_check()
            self.closed = True
        except BaseException:
            await self._retire()
            raise
        finally:
            self.closing = False
            if self.stderr_task is not None:
                self.stderr_task.cancel()
                with contextlib.suppress(BaseException):
                    await self.stderr_task


class WarmSpeechSession:
    """Single owner of the warm invocation AND bundle validation lifecycle."""

    def __init__(self, *, bundles: Path, pins: VoicePins, invocation: WarmInvocation) -> None:
        self.invocation = invocation
        self._active = False
        self._closing = False
        self._closed = False
        self.provider = LocalBundleSpeechProvider(
            bundles=bundles, pins=pins, invocation=invocation, timeout=20
        )

    def _reserve(self) -> None:
        check(
            not self._closed and not self.invocation.closed and not self.invocation.quarantined,
            "quarantined",
            "Warm speech session retired",
        )
        check(
            not self._active and not self._closing,
            "busy",
            "Warm speech session already active or closing",
        )
        self._active = True

    async def prewarm(self) -> None:
        self._reserve()
        try:
            await self.invocation.prewarm()
        finally:
            self._active = False

    async def synthesize(self, request: SpeechRequest) -> AlignedSpeech:
        self._reserve()
        try:
            return await self.provider.synthesize(request)
        except BaseException:
            # Validation can fail after a successful worker receipt. Retire the
            # owned session rather than leaving a warm child or enabling replay.
            with contextlib.suppress(BaseException):
                await self.invocation.aclose()
            raise
        finally:
            self._active = False

    async def aclose(self) -> None:
        if self._closed:
            return
        # Reserve at the session level before the invocation child starts
        # or the bundle provider releases its already-admitted operation.
        check(
            not self._active and not self._closing,
            "busy",
            "Warm speech session active or closing; cancel first",
        )
        self._closing = True
        try:
            await self.invocation.aclose()
        finally:
            self._closing = False
            self._closed = True
