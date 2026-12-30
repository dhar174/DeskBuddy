"""Synthetic clock and calibration controls; no device imports."""

import struct

import pytest

from deskbuddy.aligned_speech import (
    AlignedSpeech,
    HistoricalMouthPose,
    HistoricalVisemeMap,
    PhonemeSpan,
    SpeechError,
)
from deskbuddy.render_clock import (
    LipCalibration,
    LipScheduler,
    PeakSummary,
    RenderClockGuard,
    RenderLipPlan,
    RenderObservation,
    map_sample,
)
from deskbuddy.speech_envelope import MonitorWakeEnvelope


def plan():
    import hashlib

    samples = 5120
    pcm = bytes(samples * 2)
    wave = (
        struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            36 + len(pcm),
            b"WAVE",
            b"fmt ",
            16,
            1,
            1,
            22050,
            44100,
            2,
            16,
            b"data",
            len(pcm),
        )
        + pcm
    )
    spans = (
        PhonemeSpan(0, 1, "a", "phoneme", 0, 2560),
        PhonemeSpan(0, 2, "b", "phoneme", 2560, 5120),
    )
    speech = AlignedSpeech(
        "a" * 32, hashlib.sha256(b"synthetic").hexdigest(), "fixture", wave, samples, spans
    )
    mapping = HistoricalVisemeMap(
        (("a", HistoricalMouthPose(5, 8)), ("b", HistoricalMouthPose(5, 3)))
    )
    return RenderLipPlan(MonitorWakeEnvelope(speech), mapping, LipCalibration(20, 140, True, 5, 9))


def test_calibrated_native_windows_and_stale_skip():
    p = plan()
    assert p.speech_start == 38400
    assert p.speech_end == map_sample(17640 + 5120, 48000)
    assert p.active(0, 100, p.total) is None
    first, second = p.windows
    assert first.angle == 44 and second.angle == 92
    assert p.active(first.start, first.start + 1, p.total) == first
    assert p.active(first.end - 1, first.end, p.total) is None
    assert p.active(first.end, first.end, p.total) == second
    assert p.active(p.speech_end, p.speech_end, p.total) is None


def test_motion_requires_ack_and_bounded_current_pose():
    p = plan()
    s = LipScheduler(p)
    a, b = p.windows
    assert s.propose(a.start, a.start, p.total) == a.angle
    with pytest.raises(SpeechError):
        s.propose(a.start, a.start, p.total)
    s.acknowledge(full_write=True)
    assert s.propose(b.start, b.start, p.total) == b.angle
    s.acknowledge(full_write=True)
    assert s.propose(p.speech_end, p.speech_end, p.total) == p.calibration.rest
    s.acknowledge(full_write=False)
    with pytest.raises(SpeechError):
        s.propose(p.speech_end, p.speech_end, p.total)


def obs(sample, stamp, host=None, submitted=10000, padding=100):
    return RenderObservation(
        sample * 8, stamp, host if host is not None else stamp, sample, submitted, padding
    )


def test_native_guard_distinguishes_tighter_motion_from_audio():
    g = RenderClockGuard(frequency=384000, rate=48000, total=20000, capacity=1056)
    assert g.observe(obs(480, 1000000)) == 480
    # 30ms residual: independent audio tolerance 40ms, motion tighter 20ms.
    assert g.observe(obs(960, 1400000)) is None
    assert g.motion_failed and not g.audio_failed
    with pytest.raises(SpeechError):
        g.observe(obs(1440, 2000000))
    assert g.audio_failed
    with pytest.raises(SpeechError):
        g.observe(obs(1920, 2100000))


def test_guard_padding_and_position_integrity():
    g = RenderClockGuard(frequency=384000, rate=48000, total=20000, capacity=1056)
    with pytest.raises(SpeechError):
        g.observe(obs(480, 1000000, padding=0))
    h = RenderClockGuard(frequency=384000, rate=48000, total=20000, capacity=1056)
    with pytest.raises(SpeechError):
        h.observe(RenderObservation(8, 1000000, 1000000, 2, 10000, 100))


def test_peak_summary_no_acoustic_claim():
    p = PeakSummary()
    p.add("own_session", "speech", 0.5)
    p.add("own_session", "speech", 0.0)
    row = p.report()
    assert row["peaks"]["own_session"]["speech"] == {"count": 2, "nonzero_count": 1, "max": 0.5}
    assert row["audio_recorded"] is False and row["acoustic_output_proven_by_meter"] is False
    with pytest.raises(SpeechError):
        p.add("own_session", "speech", float("nan"))
