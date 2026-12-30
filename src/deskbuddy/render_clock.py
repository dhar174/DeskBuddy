"""Portable calibrated lower-lip planning and measured render-clock guards.

Pure calculation only. Physical actuator ownership and measured device clock
must be supplied by an independently qualified adapter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from deskbuddy.aligned_speech import RATE, HistoricalVisemeMap, SpeechError, require
from deskbuddy.speech_envelope import MonitorWakeEnvelope

TICKS_PER_SECOND = 10_000_000


def map_sample(sample: int, rate: int) -> int:
    require(
        type(sample) is int and sample >= 0 and type(rate) is int and 8_000 <= rate <= 192_000,
        "Invalid sample conversion",
    )
    return (sample * rate + RATE - 1) // RATE


@dataclass(frozen=True, slots=True)
class LipCalibration:
    """Owner-supplied generic degree range, not a device discovery or command."""

    minimum: int
    maximum: int
    reverse: bool
    rest_logical: int
    max_logical: int
    compress_below_rest: bool = True

    def __post_init__(self) -> None:
        require(
            type(self.minimum) is int
            and type(self.maximum) is int
            and 0 <= self.minimum < self.maximum <= 180
            and type(self.reverse) is bool
            and type(self.rest_logical) is int
            and 0 <= self.rest_logical <= 10
            and type(self.max_logical) is int
            and self.rest_logical <= self.max_logical <= 10
            and type(self.compress_below_rest) is bool,
            "Invalid lip calibration",
        )

    def angle(self, logical: int) -> int:
        require(type(logical) is int and 0 <= logical <= 10, "Invalid logical lip pose")
        pos = float(min(logical, self.max_logical))
        if self.compress_below_rest and pos < self.rest_logical:
            pos = self.rest_logical - (self.rest_logical - pos) / 2
        if self.reverse:
            pos = 10 - pos
        return int(self.minimum + (self.maximum - self.minimum) * pos / 10)

    @property
    def rest(self) -> int:
        return self.angle(self.rest_logical)


@dataclass(frozen=True, slots=True)
class MotionWindow:
    start: int
    end: int
    angle: int


class RenderLipPlan:
    """Maps exact source boundaries once; never emits deferred/stale poses."""

    def __init__(
        self,
        envelope: MonitorWakeEnvelope,
        mapping: HistoricalVisemeMap,
        calibration: LipCalibration,
        render_rate: int = 48000,
    ) -> None:
        self.calibration = calibration
        self.rate = render_rate
        self.speech_start = map_sample(envelope.speech_start_sample, render_rate)
        self.speech_end = map_sample(envelope.speech_end_sample, render_rate)
        self.total = map_sample(envelope.samples, render_rate)
        windows: list[MotionWindow] = []
        for frame in mapping.plan(envelope.source):
            span = frame.span
            if span.start_sample == span.end_sample:
                continue
            a = map_sample(envelope.playback_sample(span.start_sample), render_rate)
            b = map_sample(envelope.playback_sample(span.end_sample), render_rate)
            target = (
                calibration.rest if frame.pose is None else calibration.angle(frame.pose.bottom)
            )
            if windows and windows[-1].end == a and windows[-1].angle == target:
                windows[-1] = MotionWindow(windows[-1].start, b, target)
            else:
                windows.append(MotionWindow(a, b, target))
        require(
            bool(windows)
            and windows[0].start == self.speech_start
            and windows[-1].end == self.speech_end,
            "Incomplete lip timeline",
        )
        self.windows = tuple(windows)

    def active(self, sample: int, latest: int, submitted: int) -> MotionWindow | None:
        require(
            type(sample) is int
            and type(latest) is int
            and type(submitted) is int
            and 0 <= sample <= latest
            and 0 <= submitted <= self.total,
            "Invalid motion observation",
        )
        if not self.speech_start <= sample <= latest < self.speech_end or latest >= submitted:
            return None
        return next((w for w in self.windows if w.start <= sample <= latest < w.end), None)


@dataclass(frozen=True, slots=True)
class RenderObservation:
    position: int
    stamp_100ns: int
    host_100ns: int
    sample: int
    submitted: int
    padding: int


class RenderClockGuard:
    """Independent native audio continuity vs tighter motion eligibility.

    A native audio fault invalidates both. A tighter motion-only fault
    permanently disables motion but can allow an independently valid audio
    engine to drain. Caller must stop/rest/detach instead of replaying.
    """

    def __init__(self, *, frequency: int, rate: int, total: int, capacity: int) -> None:
        require(
            all(type(v) is int and v > 0 for v in (frequency, rate, total, capacity)),
            "Invalid render geometry",
        )
        self.frequency, self.rate, self.total, self.capacity = frequency, rate, total, capacity
        self.previous: RenderObservation | None = None
        self.anchor: tuple[int, int] | None = None
        self.last_advance: int | None = None
        self.max_residual = 0
        self.max_age = 0
        self.audio_failed = False
        self.motion_failed = False

    def observe(self, row: RenderObservation) -> int | None:
        if self.audio_failed:
            raise SpeechError("audio_clock", "Render clock quarantined")
        try:
            return self._observe(row)
        except SpeechError:
            self.audio_failed = self.motion_failed = True
            raise

    def _observe(self, row: RenderObservation) -> int | None:
        values = (
            row.position,
            row.stamp_100ns,
            row.host_100ns,
            row.sample,
            row.submitted,
            row.padding,
        )
        require(all(type(v) is int and v >= 0 for v in values), "Invalid render observation")
        age = row.host_100ns - row.stamp_100ns
        require(
            -20_000 <= age <= 400_000
            and row.stamp_100ns > 0
            and row.sample == row.position * self.rate // self.frequency
            and 0 <= row.submitted <= self.total
            and row.sample <= row.submitted + self.capacity
            and 0 <= row.padding <= self.capacity
            and (row.submitted == self.total or row.padding > 0),
            "Native audio clock age, buffer or underrun",
        )
        previous = self.previous
        if previous is not None:
            require(
                row.position >= previous.position
                and row.stamp_100ns >= previous.stamp_100ns
                and row.host_100ns >= previous.host_100ns
                and row.sample >= previous.sample
                and row.submitted >= previous.submitted
                and (row.position == previous.position or row.stamp_100ns > previous.stamp_100ns),
                "Native audio clock moved backwards",
            )
        if previous is None or row.sample > previous.sample:
            self.last_advance = row.host_100ns
        else:
            require(
                self.last_advance is not None and row.host_100ns - self.last_advance <= 800_000,
                "Native audio clock stalled",
            )
        residual = 0
        if row.position > 0:
            if self.anchor is None:
                self.anchor = (row.position, row.stamp_100ns)
            pos, stamp = self.anchor
            residual = abs(
                (row.position - pos) * TICKS_PER_SECOND // self.frequency
                - (row.stamp_100ns - stamp)
            )
            require(residual <= 400_000, "Native audio clock residual exceeds bound")
        self.max_residual = max(self.max_residual, residual)
        self.max_age = max(self.max_age, age)
        self.previous = row
        if (
            age > 250_000
            or residual > 200_000
            or (previous is not None and row.host_100ns - previous.host_100ns > 500_000)
        ):
            self.motion_failed = True
        if self.motion_failed or age < 0:
            return None
        return row.sample + math.ceil(age * self.rate / TICKS_PER_SECOND)


class PeakSummary:
    """Numeric peak aggregation only; not recording or acoustic proof."""

    def __init__(self) -> None:
        self._rows: dict[tuple[str, str], tuple[int, int, float]] = {}

    def add(self, source: str, phase: str, value: float) -> None:
        require(
            source in ("own_session", "endpoint_aggregate")
            and phase in ("preroll", "speech", "tail")
            and type(value) in (float, int)
            and math.isfinite(value)
            and 0 <= value <= 1,
            "Invalid peak observation",
        )
        count, nonzero, peak = self._rows.get((source, phase), (0, 0, 0.0))
        self._rows[(source, phase)] = (count + 1, nonzero + int(value > 1e-5), max(peak, value))

    def report(self) -> dict[str, object]:
        sources: dict[str, dict[str, dict[str, int | float]]] = {}
        for (source, phase), (count, nonzero, peak) in self._rows.items():
            sources.setdefault(source, {})[phase] = {
                "count": count,
                "nonzero_count": nonzero,
                "max": round(peak, 6),
            }
        return {
            "peaks": sources,
            "endpoint_peak_is_aggregate_pre_volume": True,
            "audio_recorded": False,
            "acoustic_output_proven_by_meter": False,
        }


class LipScheduler:
    """Return at most one current target; acknowledgement must follow a full write.

    This class holds no actuator or device. Fault quarantine and cleanup policy
    are explicit obligations of the single physical adapter owner.
    """

    def __init__(self, plan: RenderLipPlan, min_interval_ms: int = 100) -> None:
        require(
            type(min_interval_ms) is int and 100 <= min_interval_ms <= 1000,
            "Invalid motion update interval",
        )
        self.plan = plan
        self.min_interval = math.ceil(plan.rate * min_interval_ms / 1000)
        self.angle = plan.calibration.rest
        self.last_write: int | None = None
        self.pending: tuple[int, int] | None = None
        self.quarantined = False

    def propose(self, sample: int, latest: int, submitted: int) -> int | None:
        require(not self.quarantined and self.pending is None, "Motion scheduler unavailable")
        candidate = self.plan.active(sample, latest, submitted)
        target = (
            self.plan.calibration.rest
            if sample >= self.plan.speech_end
            else (self.angle if candidate is None else candidate.angle)
        )
        # Rest at speech end is a cleanup target, not a deferred lexical pose.
        if target == self.angle or (
            sample < self.plan.speech_end
            and self.last_write is not None
            and sample - self.last_write < self.min_interval
        ):
            return None
        self.pending = (sample, target)
        return target

    def acknowledge(self, *, full_write: bool) -> None:
        require(type(full_write) is bool and self.pending is not None, "No pending motion target")
        if not full_write:
            self.quarantined = True
        else:
            assert self.pending is not None
            self.last_write, self.angle = self.pending
        self.pending = None

    def quarantine(self) -> None:
        self.quarantined = True
        self.pending = None
