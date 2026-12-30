"""Typed speech synthesis and sample-clock planning, without device I/O."""

from __future__ import annotations

import asyncio
import hashlib
import re
import struct
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal, Protocol

RATE = 22050
HOP = 256
MAX_SAMPLES = RATE * 20
MAX_WAV_BYTES = 44 + MAX_SAMPLES * 2
_CLEANUP_TIMEOUT = 2.0


class SpeechError(RuntimeError):
    def __init__(self, kind: str, message: str) -> None:
        self.kind = kind
        super().__init__(message)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SpeechError("invalid_bundle", message)


@dataclass(frozen=True, slots=True)
class SpeechRequest:
    request_id: str
    text: str

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not re.fullmatch(
            r"[a-f0-9]{32}", self.request_id
        ):
            raise SpeechError("invalid_request", "Invalid speech request identity")
        if (
            not isinstance(self.text, str)
            or not self.text.strip()
            or len(self.text) > 240
            or any(ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF for c in self.text)
        ):
            raise SpeechError("invalid_request", "Speech text exceeds the supported input scope")


@dataclass(frozen=True, slots=True)
class PhonemeSpan:
    sentence_index: int
    phoneme_id: int
    symbol: str
    kind: Literal["phoneme", "nonlexical"]
    start_sample: int
    end_sample: int

    def __post_init__(self) -> None:
        require(
            type(self.sentence_index) is int
            and 0 <= self.sentence_index < 4
            and type(self.phoneme_id) is int
            and 0 <= self.phoneme_id <= 65535
            and isinstance(self.symbol, str)
            and 0 < len(self.symbol) <= 32
            and self.kind in ("phoneme", "nonlexical")
            and type(self.start_sample) is int
            and type(self.end_sample) is int
            and 0 <= self.start_sample <= self.end_sample <= MAX_SAMPLES
            and self.start_sample % HOP == 0
            and self.end_sample % HOP == 0,
            "Invalid native phoneme span",
        )


@dataclass(frozen=True, slots=True)
class AlignedSpeech:
    request_id: str
    text_sha256: str
    voice: str
    wav: bytes
    samples: int
    spans: tuple[PhonemeSpan, ...]

    def __post_init__(self) -> None:
        require(
            isinstance(self.request_id, str)
            and re.fullmatch(r"[a-f0-9]{32}", self.request_id) is not None
            and isinstance(self.text_sha256, str)
            and re.fullmatch(r"[a-f0-9]{64}", self.text_sha256) is not None
            and isinstance(self.voice, str)
            and 0 < len(self.voice) <= 128
            and type(self.samples) is int
            and 0 < self.samples <= MAX_SAMPLES
            and type(self.wav) is bytes
            and len(self.wav) == 44 + 2 * self.samples
            and type(self.spans) is tuple
            and 0 < len(self.spans) <= 640,
            "Invalid aligned speech",
        )
        # The bounded worker contract uses canonical RIFF PCM16 mono, no extra
        # chunks, extensible headers or trailing bytes.
        expected = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            len(self.wav) - 8,
            b"WAVE",
            b"fmt ",
            16,
            1,
            1,
            RATE,
            RATE * 2,
            2,
            16,
            b"data",
            self.samples * 2,
        )
        require(self.wav[:44] == expected, "Invalid PCM header")
        position = 0
        sentence = 0
        count = 0
        for span in self.spans:
            require(isinstance(span, PhonemeSpan), "Invalid typed span")
            require(span.start_sample == position, "Native span gap or overlap")
            require(span.sentence_index in (sentence, sentence + 1), "Invalid sentence order")
            if span.sentence_index != sentence:
                require(count > 0, "Missing sentence")
                sentence += 1
                count = 0
            count += 1
            require(count <= 160, "Too many native spans")
            position = span.end_sample
        require(position == self.samples, "Native timing does not cover audio")


class AlignedSpeechProvider(Protocol):
    async def synthesize(self, request: SpeechRequest) -> AlignedSpeech: ...


class SamplePlayback(Protocol):
    """Playback clock measured in rendered samples, not sleeps or wall estimates."""

    async def start(self, speech: AlignedSpeech) -> None: ...
    async def wait_until(self, sample: int) -> int: ...
    async def stop(self) -> None: ...


@dataclass(frozen=True, slots=True)
class HistoricalMouthPose:
    """Historical lookup values only, NOT calibrated physical actuator commands."""

    top: int
    bottom: int

    def __post_init__(self) -> None:
        require(
            type(self.top) is int
            and type(self.bottom) is int
            and 0 <= self.top <= 10
            and 0 <= self.bottom <= 10,
            "Invalid historical mouth lookup",
        )


@dataclass(frozen=True, slots=True)
class VisemeFrame:
    span: PhonemeSpan
    pose: HistoricalMouthPose | None
    mapping_status: Literal["mapped", "historical_fallback", "nonlexical"]


@dataclass(frozen=True, slots=True)
class HistoricalVisemeMap:
    """Application-supplied private lookup, not exported or inferred."""

    entries: tuple[tuple[str, HistoricalMouthPose], ...]
    fallback: HistoricalMouthPose | None = None

    def __post_init__(self) -> None:
        require(
            type(self.entries) is tuple and 0 < len(self.entries) <= 1024, "Invalid viseme lookup"
        )
        require(
            self.fallback is None or isinstance(self.fallback, HistoricalMouthPose),
            "Invalid historical fallback",
        )
        keys = set()
        for symbol, pose in self.entries:
            require(
                isinstance(symbol, str)
                and 0 < len(symbol) <= 32
                and symbol not in keys
                and isinstance(pose, HistoricalMouthPose),
                "Invalid viseme entry",
            )
            keys.add(symbol)

    def plan(self, speech: AlignedSpeech) -> tuple[VisemeFrame, ...]:
        lookup = dict(self.entries)
        frames = []
        for span in speech.spans:
            # Keep nonlexical time separate. An unmapped lexical token can
            # only use an explicit historical fallback, labeled as such;
            # it is never counted as an exact lookup match.
            if span.kind == "nonlexical":
                frames.append(VisemeFrame(span, None, "nonlexical"))
            elif (pose := lookup.get(span.symbol)) is not None:
                frames.append(VisemeFrame(span, pose, "mapped"))
            else:
                require(self.fallback is not None, "Unmapped lexical phoneme")
                frames.append(VisemeFrame(span, self.fallback, "historical_fallback"))
        return tuple(frames)


class VisemeSink(Protocol):
    """A rehearsal sink; this slice defines no physical motor commands."""

    async def accept(self, frame: VisemeFrame, sample: int) -> None: ...
    async def rest(self) -> None: ...


class AlignedSpeechRehearsal:
    """Explicit opt-in embodiment for fake/sample-clock validation only.

    It never chooses a speaker or actuator and never retries. Nonlexical spans
    retain their timing and kind; they are not automatically classified as
    silence or turned into physical mouth positions.
    """

    def __init__(
        self,
        provider: AlignedSpeechProvider,
        playback: SamplePlayback,
        sink: VisemeSink,
        mapping: HistoricalVisemeMap,
    ) -> None:
        self._provider = provider
        self._playback = playback
        self._sink = sink
        self._mapping = mapping
        self._active = False
        self._quarantined = False

    async def _bounded_cleanup(self, action: Callable[[], Awaitable[None]]) -> None:
        task = asyncio.current_task()
        prior_cancels = task.cancelling() if task is not None else 0
        async with asyncio.timeout(_CLEANUP_TIMEOUT) as deadline:
            await action()
        # Cooperative adapters can catch the timeout/cancellation and return.
        # Neither situation is proof that playback stopped or the sink rested.
        if task is not None and task.cancelling() > prior_cancels:
            raise asyncio.CancelledError()
        if deadline.expired():
            raise TimeoutError()

    async def _cleanup(self) -> None:
        failures: list[BaseException] = []
        # Always attempt rest once even when stop fails or is cancelled.
        for action in (self._playback.stop, self._sink.rest):
            try:
                await self._bounded_cleanup(action)
            except BaseException as error:
                self._quarantined = True
                failures.append(error)
        # Cancellation must remain cancellation, even when the other operation
        # also failed. Do not leak dependency exception messages or retry.
        for failure in failures:
            if not isinstance(failure, Exception):
                raise failure
        if failures:
            raise SpeechError("cleanup_failure", "Speech rehearsal cleanup is uncertain") from None

    async def speak(self, text: str) -> None:
        if self._quarantined:
            raise SpeechError("quarantined", "Speech rehearsal outcome is uncertain")
        if self._active:
            raise SpeechError("busy", "Speech rehearsal already active")
        self._active = True
        started = False
        operation_error: BaseException | None = None
        try:
            request = SpeechRequest(uuid.uuid4().hex, text)
            speech = await self._provider.synthesize(request)
            require(
                speech.request_id == request.request_id
                and speech.text_sha256 == hashlib.sha256(text.encode()).hexdigest(),
                "Speech request mismatch",
            )
            plan = self._mapping.plan(speech)
            started = True
            await self._playback.start(speech)
            clock = 0
            for frame in plan:
                span = frame.span
                if span.start_sample == span.end_sample:
                    continue
                sample = await self._playback.wait_until(span.start_sample)
                require(
                    type(sample) is int
                    and clock <= sample <= speech.samples
                    and sample >= span.start_sample,
                    "Invalid playback clock",
                )
                clock = sample
                # Late intervals have expired. Never issue a burst of stale
                # mouth events or normalize away native blank/stress duration.
                if sample < span.end_sample:
                    await self._sink.accept(frame, sample)
            final = await self._playback.wait_until(speech.samples)
            require(type(final) is int and final == speech.samples, "Playback did not finish")
        except BaseException as error:
            # Cleanup success cannot undo an already delivered or uncertain
            # partial operation. Retire the composition on every failure,
            # including cancellation; no implicit retry even before playback.
            self._quarantined = True
            operation_error = error
            raise
        finally:
            try:
                if started:
                    try:
                        await self._cleanup()
                    except BaseException as cleanup_error:
                        # Never replace the original cancellation or error with
                        # a cleanup error. A new cancellation during cleanup
                        # still propagates when the original error was ordinary.
                        if operation_error is None or (
                            isinstance(operation_error, Exception)
                            and not isinstance(cleanup_error, Exception)
                        ):
                            raise
            finally:
                self._active = False
