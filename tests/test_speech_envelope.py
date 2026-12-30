"""Playback envelope/sample phase contracts; no audio device or model I/O."""

import hashlib
import struct

import pytest

from deskbuddy.aligned_speech import (
    RATE,
    AlignedSpeech,
    HistoricalMouthPose,
    HistoricalVisemeMap,
    PhonemeSpan,
    SpeechError,
)
from deskbuddy.speech_envelope import (
    LEAD_SAMPLES,
    QUIET_SAMPLES,
    TAIL_SAMPLES,
    TONE_SAMPLES,
    EnvelopeVisemePlan,
    LarynxSynthesisProfile,
    MonitorWakeEnvelope,
)


def fixture_speech():
    samples = 768
    pcm = struct.pack("<" + "h" * samples, *([1, -100, 123] * 256))
    wav = (
        struct.pack(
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
        + pcm
    )
    return AlignedSpeech(
        "a" * 32,
        hashlib.sha256(b"hello").hexdigest(),
        "fixture",
        wav,
        samples,
        (
            PhonemeSpan(0, 0, "#", "nonlexical", 0, 256),
            PhonemeSpan(0, 1, "a", "phoneme", 256, 512),
            PhonemeSpan(0, 2, "b", "phoneme", 512, 512),
            PhonemeSpan(0, 3, "c", "phoneme", 512, 768),
        ),
    )


def test_envelope_exact_original_pcm_and_guarded_tone():
    speech = fixture_speech()
    before = speech.wav
    envelope = MonitorWakeEnvelope(speech)
    pcm = envelope.wav[44:]
    assert envelope.samples == LEAD_SAMPLES + speech.samples + TAIL_SAMPLES
    assert len(pcm) == envelope.samples * 2
    assert pcm[LEAD_SAMPLES * 2 : (LEAD_SAMPLES + speech.samples) * 2] == speech.wav[44:]
    assert speech.wav is before
    assert pcm[TONE_SAMPLES * 2 : LEAD_SAMPLES * 2] == bytes(QUIET_SAMPLES * 2)
    assert pcm[(LEAD_SAMPLES + speech.samples) * 2 :] == bytes(TAIL_SAMPLES * 2)
    tone = struct.unpack("<" + "h" * TONE_SAMPLES, pcm[: TONE_SAMPLES * 2])
    assert tone[0] == tone[-1] == 0
    assert 1000 < max(map(abs, tone)) <= 1311
    assert envelope.wav[:4] == b"RIFF"
    assert struct.unpack("<I", envelope.wav[40:44])[0] == len(pcm)


def test_absolute_clock_maps_only_inside_body():
    envelope = MonitorWakeEnvelope(fixture_speech())
    assert envelope.phase(0) == "pre_roll"
    assert envelope.native_sample(LEAD_SAMPLES - 1) is None
    assert envelope.native_sample(LEAD_SAMPLES) == 0
    assert envelope.native_sample(envelope.speech_end_sample - 1) == 767
    assert envelope.phase(envelope.speech_end_sample) == "tail"
    assert envelope.native_sample(envelope.speech_end_sample) is None
    assert envelope.phase(envelope.samples) == "complete"
    assert envelope.playback_sample(768) == envelope.speech_end_sample
    for invalid in (True, -1, envelope.samples + 1):
        with pytest.raises(SpeechError):
            envelope.phase(invalid)


def test_fake_viseme_sink_never_receives_pre_roll_tail_or_zero_width():
    speech = fixture_speech()
    envelope = MonitorWakeEnvelope(speech)
    mapping = HistoricalVisemeMap(tuple((s, HistoricalMouthPose(4, 5)) for s in ("a", "b", "c")))
    plan = EnvelopeVisemePlan(envelope, mapping)
    sink = []
    for sample in (
        0,
        TONE_SAMPLES,
        LEAD_SAMPLES - 1,
        LEAD_SAMPLES,
        LEAD_SAMPLES + 255,
        LEAD_SAMPLES + 256,
        LEAD_SAMPLES + 511,
        LEAD_SAMPLES + 512,
        envelope.speech_end_sample,
        envelope.samples - 1,
        envelope.samples,
    ):
        result = plan.active(sample)
        if result is not None:
            sink.append((sample, result.frame.span.symbol))
    assert sink == [(LEAD_SAMPLES + 256, "a"), (LEAD_SAMPLES + 511, "a"), (LEAD_SAMPLES + 512, "c")]
    assert all(LEAD_SAMPLES <= sample < envelope.speech_end_sample for sample, _ in sink)
    assert all(
        frame.start_playback_sample == LEAD_SAMPLES + frame.frame.span.start_sample
        for frame in plan.frames
    )


def test_profile_digest_canonical_and_original_default_unchanged():
    original = LarynxSynthesisProfile()
    selected = LarynxSynthesisProfile(length_milli=1350)
    assert original.length_milli == 1000
    assert selected.noise_milli == 667 and selected.denoiser_milli == 2
    assert (
        selected.canonical_bytes()
        == b'{"denoiser_milli":2,"length_milli":1350,"noise_milli":667,"schema":"deskbuddy.larynx.profile.v1"}'
    )
    assert selected.digest == hashlib.sha256(selected.canonical_bytes()).hexdigest()
    assert selected.digest != original.digest
    for invalid in (True, 0, 2001):
        with pytest.raises(SpeechError):
            LarynxSynthesisProfile(length_milli=invalid)
