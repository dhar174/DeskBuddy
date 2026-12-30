"""Immutable playback-only envelope and native speech clock conversion.

This module performs no I/O. The cue and tail are not model alignment frames.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass, field
from typing import Literal

from deskbuddy.aligned_speech import (
    RATE,
    AlignedSpeech,
    HistoricalVisemeMap,
    VisemeFrame,
    require,
)

LEAD_SAMPLES = 17640
TONE_SAMPLES = 11025
QUIET_SAMPLES = 6615
TAIL_SAMPLES = 22050
TONE_FREQUENCY_HZ = 440
TONE_PEAK = 0.04
TONE_RAMP_SAMPLES = 1103
Phase = Literal["pre_roll", "speech", "tail", "complete"]


@dataclass(frozen=True, slots=True)
class LarynxSynthesisProfile:
    """Explicit worker profile identity; defaults are original rate, not tuned rate.

    Milliscales avoid cross-language floating point JSON ambiguity. A worker
    must demonstrably implement the profile and return its pinned digest;
    defining this object alone does not change synthesis behavior.
    """

    length_milli: int = 1000
    noise_milli: int = 667
    denoiser_milli: int = 2

    def __post_init__(self) -> None:
        require(
            type(self.length_milli) is int
            and 500 <= self.length_milli <= 2000
            and type(self.noise_milli) is int
            and 0 <= self.noise_milli <= 2000
            and type(self.denoiser_milli) is int
            and 0 <= self.denoiser_milli <= 1000,
            "Invalid explicit synthesis profile",
        )

    def canonical_bytes(self) -> bytes:
        return json.dumps(
            {
                "schema": "deskbuddy.larynx.profile.v1",
                "length_milli": self.length_milli,
                "noise_milli": self.noise_milli,
                "denoiser_milli": self.denoiser_milli,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()


def _tone_pcm() -> bytes:
    result = bytearray()
    for n in range(TONE_SAMPLES):
        edge = min(n, TONE_SAMPLES - 1 - n, TONE_RAMP_SAMPLES)
        ramp = 0.5 - 0.5 * math.cos(math.pi * edge / TONE_RAMP_SAMPLES)
        value = round(
            32767 * TONE_PEAK * ramp * math.sin(2 * math.pi * TONE_FREQUENCY_HZ * n / RATE)
        )
        result.extend(struct.pack("<h", value))
    return bytes(result)


@dataclass(frozen=True, slots=True)
class MonitorWakeEnvelope:
    """User-qualified monitor wake profile, separate from native synthesis.

    The source WAV object and native spans are unchanged. Only the playback
    buffer is prefixed/suffixed. Construction yields canonical PCM16 mono WAV.
    """

    source: AlignedSpeech
    wav: bytes = field(init=False, repr=False)

    def __post_init__(self) -> None:
        require(isinstance(self.source, AlignedSpeech), "Invalid envelope speech source")
        require(TONE_SAMPLES + QUIET_SAMPLES == LEAD_SAMPLES, "Invalid cue extent")
        pcm = (
            _tone_pcm() + bytes(QUIET_SAMPLES * 2) + self.source.wav[44:] + bytes(TAIL_SAMPLES * 2)
        )
        header = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            36 + len(pcm),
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
            len(pcm),
        )
        object.__setattr__(self, "wav", header + pcm)

    @property
    def speech_start_sample(self) -> int:
        return LEAD_SAMPLES

    @property
    def speech_end_sample(self) -> int:
        """Exclusive boundary, at which tail begins."""
        return LEAD_SAMPLES + self.source.samples

    @property
    def samples(self) -> int:
        return self.speech_end_sample + TAIL_SAMPLES

    def phase(self, rendered_sample: int) -> Phase:
        require(
            type(rendered_sample) is int and 0 <= rendered_sample <= self.samples,
            "Invalid envelope playback clock",
        )
        if rendered_sample < self.speech_start_sample:
            return "pre_roll"
        if rendered_sample < self.speech_end_sample:
            return "speech"
        if rendered_sample < self.samples:
            return "tail"
        return "complete"

    def native_sample(self, rendered_sample: int) -> int | None:
        if self.phase(rendered_sample) != "speech":
            return None
        return rendered_sample - self.speech_start_sample

    def playback_sample(self, native_sample: int) -> int:
        """Map a native boundary (including its final exclusive endpoint)."""
        require(
            type(native_sample) is int and 0 <= native_sample <= self.source.samples,
            "Invalid native speech boundary",
        )
        return self.speech_start_sample + native_sample


@dataclass(frozen=True, slots=True)
class PlannedEnvelopeViseme:
    frame: VisemeFrame
    start_playback_sample: int
    end_playback_sample: int


class EnvelopeVisemePlan:
    """Pure clock contract; no physical sink, no audio-clock claim.

    A future playback controller must rest before starting the envelope and
    at the exclusive speech_end_sample boundary, using its qualified rendered
    sample clock. Pre-roll, tail and expired spans never authorize a viseme
    dispatch. This plan cannot assert hardware timing or calibrate motors.
    """

    def __init__(self, envelope: MonitorWakeEnvelope, mapping: HistoricalVisemeMap) -> None:
        self.envelope = envelope
        self.frames = tuple(
            PlannedEnvelopeViseme(
                frame,
                envelope.playback_sample(frame.span.start_sample),
                envelope.playback_sample(frame.span.end_sample),
            )
            for frame in mapping.plan(envelope.source)
        )

    def active(self, rendered_sample: int) -> PlannedEnvelopeViseme | None:
        if self.envelope.native_sample(rendered_sample) is None:
            return None
        for item in self.frames:
            # Zero-duration spans cannot be active. Nonlexical spans are
            # time-only, not authorization for a physical motion target.
            if (
                item.start_playback_sample <= rendered_sample < item.end_playback_sample
                and item.frame.pose is not None
            ):
                return item
        return None
