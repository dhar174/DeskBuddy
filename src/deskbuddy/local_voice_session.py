"""Explicit operator-led local voice conversation composition; no devices selected."""

from __future__ import annotations

import hashlib
import re
import time
import uuid
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlsplit

from deskbuddy.aligned_speech import AlignedSpeech, SpeechError, SpeechRequest
from deskbuddy.async_boundary import await_owned
from deskbuddy.conversation import create_conversation
from deskbuddy.core.orchestrator import DeskBuddyOrchestrator
from deskbuddy.core.types import GenerationOptions, TurnInput
from deskbuddy.providers.openai_compatible import ClientFactory
from deskbuddy.render_clock import map_sample
from deskbuddy.settings import Settings
from deskbuddy.speech_envelope import MonitorWakeEnvelope

CAPTURE_TIMEOUT = 185.0
SYNTHESIS_TIMEOUT = 20.0
PLAYBACK_TIMEOUT = 25.0


def _bounded_text(value: str, limit: int) -> str:
    if (
        not isinstance(value, str)
        or not 0 < len(value) <= limit
        or any((ord(c) < 32 and c not in "\r\n\t") or 0xD800 <= ord(c) <= 0xDFFF for c in value)
    ):
        raise SpeechError("invalid_request", "Invalid voice text")
    text = " ".join(value.split())
    if not text:
        raise SpeechError("invalid_request", "Empty voice text")
    return text


@dataclass(frozen=True, slots=True)
class CapturedUtterance:
    """In-memory transcript only; application capture adapter owns mic lifecycle."""

    transcript: str
    samples: int
    rate: int

    def __post_init__(self) -> None:
        _bounded_text(self.transcript, 240)
        if (
            type(self.samples) is not int
            or type(self.rate) is not int
            or not 8_000 <= self.rate <= 192_000
            or not self.rate * 3 <= self.samples <= self.rate * 12
        ):
            raise SpeechError("invalid_request", "Capture duration outside bounds")


class OwnerCapture(Protocol):
    async def capture(self) -> CapturedUtterance: ...


class OwnedSpeechProvider(Protocol):
    async def synthesize(self, request: SpeechRequest) -> AlignedSpeech: ...
    async def aclose(self) -> None: ...


@dataclass(frozen=True, slots=True)
class PlaybackResult:
    request_id: str
    envelope_sha256: str
    rendered_frames: int
    render_rate: int
    audio_drained: bool
    cleanup_confirmed: bool
    motion_fault: bool = False

    def __post_init__(self) -> None:
        if (
            type(self.rendered_frames) is not int
            or self.rendered_frames < 0
            or type(self.render_rate) is not int
            or not 8000 <= self.render_rate <= 192000
            or type(self.audio_drained) is not bool
            or type(self.cleanup_confirmed) is not bool
            or type(self.motion_fault) is not bool
        ):
            raise SpeechError("invalid_bundle", "Invalid playback receipt")


class AlignedPlayback(Protocol):
    async def play(self, envelope: MonitorWakeEnvelope) -> PlaybackResult: ...


class VoiceEmbodiment:
    """One validated bundle and one explicit playback delivery per spoken turn."""

    def __init__(self, provider: OwnedSpeechProvider, playback: AlignedPlayback) -> None:
        self.provider = provider
        self.playback = playback
        self.receipt: PlaybackResult | None = None
        self.stage = "idle"
        self.synthesis_ms: int | None = None
        self._active = False
        self.quarantined = False

    async def speak(self, text: str) -> None:
        if self._active or self.quarantined:
            raise SpeechError("quarantined", "Voice delivery unavailable")
        self._active = True
        self.receipt = None
        self.synthesis_ms = None
        self.stage = "reply_admission"
        try:
            text = _bounded_text(text, 160)
            if len(re.findall(r"[.!?]+(?=\s+\S)", text)) >= 4:
                text = re.sub(r"[.!?]+(?=\s+\S)", ";", text)
            request = SpeechRequest(uuid.uuid4().hex, text)
            self.stage = "synthesis"
            start = time.perf_counter()
            speech = await await_owned(self.provider.synthesize(request), SYNTHESIS_TIMEOUT)
            self.synthesis_ms = round((time.perf_counter() - start) * 1000)
            if (
                speech.request_id != request.request_id
                or speech.text_sha256 != hashlib.sha256(text.encode()).hexdigest()
                or speech.samples > 22050 * 12
            ):
                raise SpeechError("invalid_bundle", "Voice bundle identity or duration mismatch")
            self.stage = "playback"
            envelope = MonitorWakeEnvelope(speech)
            result = await await_owned(self.playback.play(envelope), PLAYBACK_TIMEOUT)
            if (
                not isinstance(result, PlaybackResult)
                or result.request_id != request.request_id
                or result.envelope_sha256 != hashlib.sha256(envelope.wav).hexdigest()
                or result.rendered_frames != map_sample(envelope.samples, result.render_rate)
                or not result.audio_drained
                or not result.cleanup_confirmed
            ):
                raise SpeechError("worker_failure", "Voice delivery incomplete")
            self.receipt = result
            self.stage = "completed"
        except BaseException:
            self.quarantined = True
            raise
        finally:
            self._active = False


class LocalVoiceSession:
    """Explicit single-owner, local-only voice turns with no automatic replay.

    The caller owns the capture Start/Finish UI and real-device adapters. This
    composition retains transcript only in the modern core's in-memory history;
    its public result contains no transcript or synthesized answer content.
    """

    def __init__(
        self,
        *,
        settings: Settings,
        capture: OwnerCapture,
        provider: OwnedSpeechProvider,
        playback: AlignedPlayback,
        client_factory: ClientFactory | None = None,
    ) -> None:
        if settings.model_provider != "local":
            raise SpeechError("configuration", "Voice session requires explicit local provider")
        endpoint = urlsplit(str(settings.local_model_endpoint))
        if (
            endpoint.scheme != "http"
            or endpoint.hostname not in ("127.0.0.1", "::1", "localhost")
            or endpoint.username is not None
            or endpoint.password is not None
        ):
            raise SpeechError(
                "configuration", "Voice capture requires explicit loopback model route"
            )
        self.capture = capture
        self.provider = provider
        self.embodiment = VoiceEmbodiment(provider, playback)
        prompt = (
            settings.conversation_system_prompt
            + " Reply in one short plain English sentence, maximum 12 words. No markdown or emoji."
        )
        if len(prompt) > 8000:
            raise SpeechError("configuration", "Voice persona exceeds prompt limit")
        compact = settings.model_copy(
            update={
                "conversation_system_prompt": prompt,
                "conversation_timeout_seconds": min(settings.conversation_timeout_seconds, 30),
            }
        )
        self.core: DeskBuddyOrchestrator = create_conversation(
            compact, client_factory=client_factory, embodiment=self.embodiment
        )
        self._active = False
        self._closed = False
        self._quarantined = False

    async def run_once(self) -> dict[str, object]:
        if (
            self._active
            or self._closed
            or self._quarantined
            or self.core.state.committed_turns >= 8
        ):
            raise SpeechError("busy", "Voice session unavailable")
        self._active = True
        try:
            # UI/capture adapter remains responsible for a finite owner readiness
            # deadline and release of its own stream on cancellation.
            utterance = await await_owned(self.capture.capture(), CAPTURE_TIMEOUT)
            if not isinstance(utterance, CapturedUtterance):
                raise SpeechError("invalid_request", "Capture receipt invalid")
            start = time.perf_counter()
            result = await self.core.process_turn(
                TurnInput(
                    _bounded_text(utterance.transcript, 240),
                    speak=True,
                    stream=False,
                    options=GenerationOptions(max_output_tokens=32, temperature=0.3, timeout=25),
                )
            )
            receipt = self.embodiment.receipt
            delivered = result.speech_delivery == "delivered"
            if not delivered:
                self._quarantined = True
            return {
                "committed_turns": self.core.state.committed_turns,
                "speech_delivery": result.speech_delivery,
                "stage": self.embodiment.stage,
                "capture_samples": utterance.samples,
                "capture_rate": utterance.rate,
                "synthesis_ms": self.embodiment.synthesis_ms,
                "turn_ms": round((time.perf_counter() - start) * 1000),
                "rendered_frames": receipt.rendered_frames
                if isinstance(receipt, PlaybackResult)
                else 0,
                "audio_drained": receipt.audio_drained
                if isinstance(receipt, PlaybackResult)
                else False,
                "motion_fault": receipt.motion_fault
                if isinstance(receipt, PlaybackResult)
                else None,
                "physical_acoustic_output_verified": False,
                "physical_lip_sync_verified": False,
                "raw_audio_retained_by_composition": False,
                "transcript_written_by_composition": False,
            }
        except BaseException:
            self._quarantined = True
            raise
        finally:
            self._active = False

    async def aclose(self) -> None:
        if self._closed:
            return
        if self._active:
            raise SpeechError("busy", "Cancel active voice turn before close")
        self._closed = True
        try:
            await self.core.aclose()
        finally:
            await self.provider.aclose()
