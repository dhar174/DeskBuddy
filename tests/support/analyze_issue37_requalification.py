"""Analyze the raw, matched Issue 37 responsiveness trials.

The input directory is the revision-named evidence directory.  This program
rejects an incomplete trial matrix before writing reports.  Times in the raw
records are absolute perf_counter seconds, so correlations do not depend on
the event loop's clock resolution.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REVISIONS = ("b7faf381", "corrected")
INTERPRETERS = ("python311", "python312")
DIAGNOSTICS = ("clock-alignment", "pcm-isolation")
SCENARIOS = ("alone", "auth", "rootidle", "idle", "root", "w1", "b2")
CAPTURE_SCENARIOS = ("root", "w1", "b2")
LAG_LIMIT_MS = 20.0
GAP_LIMIT_MS = 50.0
WINDOW_SECONDS = 0.025
EXPECTED_CONFIGURATION = {
    "audio_read_delay_ms": 1,
    "heartbeat_ms": 5,
    "idle_window_ms": 250,
    "probe_ms": 20,
    "repetitions": 20,
    "settle_ms": 10,
    "sleep_ms": 310,
    "stall_ms": 250,
    "warmups": 3,
    "whisper_delay_ms": 10,
}
CAPTURE_STAGES = (
    "capture_pcm",
    "audio_terminate",
    "stop_stream",
    "stream_close",
    "normalization",
    "trimming",
    "padding",
    "tempfile_create",
    "write_wav",
    "whisper",
    "unlink",
    "picoh_wait",
    "send_response",
    "listener_shutdown",
)


@dataclass
class Trial:
    kind: str
    revision: str
    interpreter: str
    scenario: str
    number: int
    path: Path
    data: dict[str, Any]
    callbacks: list[dict[str, Any]]
    probes: list[dict[str, Any]]
    spans: dict[str, list[tuple[float, float]]]


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    return sorted(values)[max(0, math.ceil(len(values) * fraction) - 1)]


def rate(count: int, total: int) -> float | None:
    return 1000.0 * count / total if total else None


def duration(start: Any, end: Any) -> float | None:
    if start is None or end is None:
        return None
    return (float(end) - float(start)) * 1000.0


def number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def event_spans(events: list[dict[str, Any]]) -> dict[str, list[tuple[float, float]]]:
    """Pair stage starts and ends, rejecting ambiguous or incomplete spans."""
    active: dict[str, float] = {}
    spans: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for event in sorted(events, key=lambda item: item["timestamp"]):
        timestamp = number(event["timestamp"], "event timestamp")
        stage = event["stage"]
        phase = event["phase"]
        if phase == "instant":
            continue
        if phase == "start":
            if stage in active:
                raise ValueError(f"overlapping {stage} events")
            active[stage] = timestamp
        elif phase == "end":
            if stage not in active:
                raise ValueError(f"end without start for {stage}")
            start = active.pop(stage)
            if timestamp < start:
                raise ValueError(f"negative duration for {stage}")
            spans[stage].append((start, timestamp))
        else:
            raise ValueError(f"unknown event phase {phase!r}")
    if active:
        raise ValueError(f"stages without an end: {sorted(active)}")

    terminations = spans.get("audio_terminate", [])
    captures = spans.get("capture_pcm", [])
    if terminations or captures:
        if len(terminations) != len(captures):
            raise ValueError("audio termination and capture counts differ")
        processing = []
        for (_, termination), (start, end) in zip(terminations, captures, strict=True):
            if not start <= termination <= end:
                raise ValueError("audio termination does not fall inside its capture")
            processing.append((termination, end))
        spans["post_termination_processing"] = processing
        spans["post_termination_25ms_window"] = [
            (termination, termination + WINDOW_SECONDS) for _, termination in terminations
        ]
    return dict(spans)


def prepare_trial(
    path: Path, kind: str, revision: str, interpreter: str, scenario: str, trial_number: int
) -> Trial:
    data = json.loads(path.read_text(encoding="utf-8"))
    metadata = data["metadata"]
    if metadata["revision"] != revision or metadata["scenario"] != scenario:
        raise ValueError(f"metadata disagrees with path: {path}")
    if len(data.get("heartbeats", [])) < 2:
        raise ValueError(f"fewer than two heartbeats: {path}")
    if data.get("result", {}).get("status") != "ok":
        raise ValueError(f"trial did not report success: {path}")
    if not isinstance(data.get("events"), list) or not isinstance(data.get("probes"), list):
        raise ValueError(f"missing event or probe list: {path}")
    callbacks = []
    previous_observed = None
    previous_error = None
    for sample in data["heartbeats"]:
        scheduled = number(sample["scheduled"], "heartbeat scheduled")
        observed = number(sample["observed"], "heartbeat observed")
        error = (observed - scheduled) * 1000.0
        interval = duration(previous_observed, observed)
        if interval is not None and interval < 0:
            raise ValueError(f"heartbeat observations out of order: {path}")
        skipped = int(sample["skipped_periods"])
        if skipped < 0:
            raise ValueError(f"negative skipped periods: {path}")
        callbacks.append(
            {
                "scheduled": scheduled,
                "observed": observed,
                "signed_error_ms": error,
                "previous_signed_error_ms": previous_error,
                "interval_ms": interval,
                "skipped_periods": skipped,
                "overlapping_stages": set(),
                "successful_probe_responses": 0,
            }
        )
        previous_observed, previous_error = observed, error

    probes = []
    callback_times = [row["observed"] for row in callbacks]
    for sample in data["probes"]:
        scheduled = number(sample["scheduled"], "probe scheduled")
        start = number(sample["request_start"], "probe request_start")
        response = number(sample["response"], "probe response")
        if response < start:
            raise ValueError(f"probe response precedes request: {path}")
        row = {
            "scheduled": scheduled,
            "request_start": start,
            "response": response,
            "ping_start": sample.get("ping_start"),
            "ping_response": sample.get("ping_response"),
            "poll_start": sample.get("poll_start"),
            "poll_response": sample.get("poll_response"),
            "ack_start": sample.get("ack_start"),
            "ack_response": sample.get("ack_response"),
            "start_delay_ms": duration(scheduled, start),
            "elapsed_ms": duration(start, response),
            "due_to_response_ms": duration(scheduled, response),
            "ping_rtt_ms": duration(sample.get("ping_start"), sample.get("ping_response")),
            "poll_rtt_ms": duration(sample.get("poll_start"), sample.get("poll_response")),
            "ack_rtt_ms": duration(sample.get("ack_start"), sample.get("ack_response")),
            "skipped_periods": int(sample["skipped_periods"]),
            "outcome": sample["outcome"],
            "inside_gap_gt50": False,
        }
        if row["skipped_periods"] < 0:
            raise ValueError(f"negative skipped probe periods: {path}")
        index = bisect.bisect_left(callback_times, response)
        if index > 0 and index < len(callbacks):
            callback = callbacks[index]
            if callback["interval_ms"] > GAP_LIMIT_MS and row["outcome"] == "ok":
                row["inside_gap_gt50"] = True
                callback["successful_probe_responses"] += 1
        probes.append(row)

    spans = event_spans(data["events"])
    # Associate interval overlaps with the later callback.  This retains the
    # actual callback interval even when the callback was scheduled early.
    for stage, stage_spans in spans.items():
        for start, end in stage_spans:
            first = max(1, bisect.bisect_right(callback_times, start))
            last = bisect.bisect_left(callback_times, end)
            for index in range(first, min(last + 1, len(callbacks))):
                if callback_times[index - 1] < end and callback_times[index] > start:
                    callbacks[index]["overlapping_stages"].add(stage)

    return Trial(
        kind, revision, interpreter, scenario, trial_number, path, data, callbacks, probes, spans
    )


def summarize(trials: list[Trial]) -> dict[str, Any]:
    callbacks = [row for trial in trials for row in trial.callbacks]
    probes = [row for trial in trials for row in trial.probes]
    errors = [row["signed_error_ms"] for row in callbacks]
    lags = [max(0.0, error) for error in errors]
    intervals = [row["interval_ms"] for row in callbacks if row["interval_ms"] is not None]
    early = sum(error < 0 for error in errors)
    transitions = sum(
        row["previous_signed_error_ms"] is not None
        and row["previous_signed_error_ms"] < 0
        and row["signed_error_ms"] >= LAG_LIMIT_MS
        for row in callbacks
    )
    late = sum(error >= LAG_LIMIT_MS for error in errors)
    long_gaps = [
        row
        for row in callbacks
        if row["interval_ms"] is not None and row["interval_ms"] > GAP_LIMIT_MS
    ]
    result: dict[str, Any] = {
        "trials": len(trials),
        "heartbeat_count": len(callbacks),
        "early_count": early,
        "early_to_late_count": transitions,
        "early_to_late_per_1000_early": rate(transitions, early),
        "signed_error_min_ms": min(errors) if errors else None,
        "signed_error_max_ms": max(errors) if errors else None,
        "lag_p50_ms": percentile(lags, 0.5),
        "lag_p95_ms": percentile(lags, 0.95),
        "lag_p99_ms": percentile(lags, 0.99),
        "lag_max_ms": max(lags) if lags else None,
        "lag_ge20_count": late,
        "lag_ge20_per_1000": rate(late, len(callbacks)),
        "heartbeat_skipped_periods": sum(row["skipped_periods"] for row in callbacks),
        "interval_p50_ms": percentile(intervals, 0.5),
        "interval_p95_ms": percentile(intervals, 0.95),
        "interval_p99_ms": percentile(intervals, 0.99),
        "interval_max_ms": max(intervals) if intervals else None,
        "interval_gt50_count": len(long_gaps),
        "interval_gt50_per_1000": rate(len(long_gaps), len(intervals)),
        "long_intervals_with_successful_probe": sum(
            row["successful_probe_responses"] > 0 for row in long_gaps
        ),
        "successful_probes_inside_long_intervals": sum(
            row["successful_probe_responses"] for row in long_gaps
        ),
        "probe_count": len(probes),
        "probe_ok_count": sum(row["outcome"] == "ok" for row in probes),
        "probe_non_ok_count": sum(row["outcome"] != "ok" for row in probes),
        "probe_skipped_periods": sum(row["skipped_periods"] for row in probes),
    }
    for field in (
        "start_delay_ms",
        "elapsed_ms",
        "due_to_response_ms",
        "ping_rtt_ms",
        "poll_rtt_ms",
        "ack_rtt_ms",
    ):
        values = [row[field] for row in probes if row[field] is not None]
        for fraction, label in ((0.5, "p50"), (0.95, "p95"), (0.99, "p99")):
            result[f"probe_{field}_{label}"] = percentile(values, fraction)
        result[f"probe_{field}_max"] = max(values) if values else None
    for field in ("operation_ms", "turn_ms", "shutdown_ms"):
        values = [
            number(value, f"raw timing {field}")
            for trial in trials
            for value in trial.data.get("result", {}).get("raw_timings_ms", {}).get(field, [])
            if value is not None
        ]
        result[f"{field}_count"] = len(values)
        for fraction, label in ((0.5, "p50"), (0.95, "p95"), (0.99, "p99")):
            result[f"{field}_{label}"] = percentile(values, fraction)
        result[f"{field}_max"] = max(values) if values else None
    return result


def stage_summary(trials: list[Trial], stage: str) -> dict[str, Any]:
    durations = []
    late_spans = 0
    long_gap_spans = 0
    observable_spans = 0
    window_probes = []
    overlapping_intervals = []
    for trial in trials:
        callbacks = trial.callbacks
        times = [row["observed"] for row in callbacks]
        for start, end in trial.spans.get(stage, []):
            durations.append((end - start) * 1000.0)
            observable = times[0] <= start and end <= times[-1]
            if stage == "post_termination_25ms_window" and not observable:
                continue
            observable_spans += observable
            first = max(1, bisect.bisect_right(times, start))
            last = bisect.bisect_left(times, end)
            overlapping = [
                callbacks[index]
                for index in range(first, min(last + 1, len(callbacks)))
                if times[index - 1] < end and times[index] > start
            ]
            late_spans += any(row["signed_error_ms"] >= LAG_LIMIT_MS for row in overlapping)
            long_gap_spans += any(row["interval_ms"] > GAP_LIMIT_MS for row in overlapping)
            overlapping_intervals.extend(row["interval_ms"] for row in overlapping)
            if stage == "post_termination_25ms_window":
                window_probes.extend(row for row in trial.probes if start <= row["scheduled"] < end)
    return {
        "stage": stage,
        "span_count": len(durations),
        "duration_p50_ms": percentile(durations, 0.5),
        "duration_p95_ms": percentile(durations, 0.95),
        "duration_p99_ms": percentile(durations, 0.99),
        "duration_max_ms": max(durations) if durations else None,
        "fully_observed_span_count": observable_spans,
        "partially_observed_span_count": len(durations) - observable_spans,
        "spans_overlapping_late": late_spans,
        "late_spans_per_1000": rate(
            late_spans,
            observable_spans if stage == "post_termination_25ms_window" else len(durations),
        ),
        "spans_overlapping_gap_gt50": long_gap_spans,
        "overlap_interval_p95_ms": percentile(overlapping_intervals, 0.95),
        "window_scheduled_probes": len(window_probes),
        "window_probe_start_delay_p95_ms": percentile(
            [row["start_delay_ms"] for row in window_probes], 0.95
        ),
        "window_probe_elapsed_p95_ms": percentile(
            [row["elapsed_ms"] for row in window_probes], 0.95
        ),
        "window_probe_due_to_response_p95_ms": percentile(
            [row["due_to_response_ms"] for row in window_probes], 0.95
        ),
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    with path.open(encoding="utf-8", newline="") as stream:
        if sum(1 for _ in csv.DictReader(stream)) != len(rows):
            raise RuntimeError(f"CSV verification failed: {path}")


def receipt_output_relative(recorded: str, expected: set[str]) -> str:
    """Match portable paths and archived absolute paths to the trial matrix.

    The first qualification stored Windows absolute paths.  Match those only
    by a complete expected trial suffix. The metadata, order and digest checks
    below still establish which recorded trial occupies that location.
    """
    if not isinstance(recorded, str) or not recorded:
        raise ValueError("empty or invalid trial receipt output path")
    normalized = recorded.replace("\\", "/")
    if any(part in (".", "..") for part in normalized.split("/")):
        raise ValueError("trial receipt output path contains traversal")
    absolute = normalized.startswith("/") or (
        len(normalized) >= 3 and normalized[0].isalpha() and normalized[1:3] == ":/"
    )
    matches = [
        path
        for path in expected
        if normalized == path or (absolute and normalized.endswith("/" + path))
    ]
    if len(matches) != 1:
        raise ValueError("trial receipt paths do not match the required trial matrix")
    return matches[0]


def load_trials(root: Path) -> list[Trial]:
    """Require every specified trial and verify identity before analysis."""
    expected: list[tuple[Path, str, str, str, str, int]] = []
    for revision in REVISIONS:
        for interpreter in INTERPRETERS:
            for scenario in SCENARIOS:
                for index in range(1, 4):
                    path = (
                        root / "standard" / revision / interpreter / f"{scenario}-trial{index}.json"
                    )
                    expected.append((path, "standard", revision, interpreter, scenario, index))
            for diagnostic in DIAGNOSTICS:
                path = root / "diagnostics" / diagnostic / revision / f"{interpreter}.json"
                scenario = "auth" if diagnostic == "clock-alignment" else "b2"
                expected.append((path, diagnostic, revision, interpreter, scenario, 1))
    missing = [str(path) for path, *_ in expected if not path.is_file()]
    if missing:
        raise ValueError(f"incomplete trial matrix, {len(missing)} missing: " + ", ".join(missing))

    checkpoint_path = root / "qualification-checkpoint.json"
    if not checkpoint_path.is_file():
        raise ValueError("incomplete trial matrix: qualification checkpoint missing")
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    completed = checkpoint["completed"]
    if set(completed) != {str(i) for i in range(1, 93)}:
        raise ValueError("incomplete trial matrix: checkpoint does not contain 92 completed trials")
    expected_paths = {path.relative_to(root).as_posix() for path, *_ in expected}
    receipts: dict[str, dict[str, Any]] = {}
    for order_text, receipt in completed.items():
        order = int(order_text)
        if receipt["order"] != order or receipt["exit_code"] != 0 or receipt["stderr"]:
            raise ValueError(f"trial {order} has no successful exit receipt")
        receipt_path = root / "receipts" / f"{order:03d}-attempt{receipt['attempt']}.json"
        if (
            not receipt_path.is_file()
            or json.loads(receipt_path.read_text(encoding="utf-8")) != receipt
        ):
            raise ValueError(f"trial {order} receipt missing or disagrees with checkpoint")
        output_path = receipt_output_relative(receipt["output"], expected_paths)
        relative_output = receipt.get("output_relative")
        if relative_output is not None and (
            relative_output not in expected_paths or relative_output != output_path
        ):
            raise ValueError(f"trial {order} portable output disagrees with its receipt")
        if output_path in receipts:
            raise ValueError(f"multiple trial receipts reference {output_path}")
        receipts[output_path] = receipt
    if set(receipts) != expected_paths:
        raise ValueError("trial receipt paths do not match the required trial matrix")

    trials = []
    commits: dict[str, set[str]] = defaultdict(set)
    runner_hashes: set[str] = set()
    benchmark_hashes: set[str] = set()
    for path, kind, revision, interpreter, scenario, trial_number in expected:
        receipt = receipts[path.relative_to(root).as_posix()]
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != receipt["sha256"]:
            raise ValueError(f"trial file digest differs from its receipt: {path}")
        trial = prepare_trial(path, kind, revision, interpreter, scenario, trial_number)
        metadata = trial.data["metadata"]
        if int(metadata["order"]) != receipt["order"]:
            raise ValueError(f"trial order disagrees with receipt: {path}")
        if str(metadata["interpreter"]) != interpreter.removeprefix("python"):
            raise ValueError(f"incorrect interpreter in {path}")
        expected_python = "3.11.0 " if interpreter == "python311" else "3.12.2 "
        if not metadata["python"].startswith(expected_python):
            raise ValueError(f"unexpected Python version in {path}")
        if metadata["configuration"] != EXPECTED_CONFIGURATION:
            raise ValueError(f"unexpected trial configuration in {path}")
        if int(metadata["trial"]) != trial_number:
            raise ValueError(f"incorrect trial number in {path}")
        diagnostic = None if kind == "standard" else kind
        if metadata.get("diagnostic") != diagnostic:
            raise ValueError(f"incorrect diagnostic identity in {path}")
        commit = metadata["commit"]
        if (
            not isinstance(commit, str)
            or len(commit) != 40
            or any(c not in "0123456789abcdef" for c in commit)
        ):
            raise ValueError(f"missing full commit SHA in {path}")
        commits[revision].add(commit)
        runner_hashes.add(metadata["runner_sha256"])
        benchmark_hashes.add(metadata["benchmark_sha256"])
        if scenario != "alone" and not trial.probes:
            raise ValueError(f"authenticated trial contains no probes: {path}")
        timings = trial.data["result"].get("raw_timings_ms", {})
        if len(timings.get("operation_ms", [])) != 20:
            raise ValueError(f"trial does not have 20 measured operation timings: {path}")
        if scenario in CAPTURE_SCENARIOS and (
            len(timings.get("turn_ms", [])) != 20 or len(timings.get("shutdown_ms", [])) != 20
        ):
            raise ValueError(
                f"capture trial does not have 20 measured turn and shutdown timings: {path}"
            )
        trials.append(trial)
    if commits["b7faf381"] != {"b7faf381e10bf7c3d6ea480b784b1a16c2239c48"}:
        raise ValueError("reviewed trials do not match pinned source")
    if len(commits["corrected"]) != 1 or commits["corrected"] == commits["b7faf381"]:
        raise ValueError("corrected trials must have one distinct source revision")
    if len(runner_hashes) != 1 or len(benchmark_hashes) != 1:
        raise ValueError("runner or benchmark hash changed across trials")
    return trials


def identity(trial: Trial, root: Path) -> dict[str, Any]:
    return {
        "kind": trial.kind,
        "revision": trial.revision,
        "interpreter": trial.interpreter,
        "scenario": trial.scenario,
        "trial": trial.number,
        "source_file": str(trial.path.relative_to(root)),
    }


def groups(trials: list[Trial]) -> list[tuple[dict[str, Any], list[Trial]]]:
    grouped: dict[tuple[str, str, str, str], list[Trial]] = defaultdict(list)
    result = []
    for trial in trials:
        key = (trial.kind, trial.revision, trial.interpreter, trial.scenario)
        grouped[key].append(trial)
        result.append(
            (
                {
                    "kind": trial.kind,
                    "revision": trial.revision,
                    "interpreter": trial.interpreter,
                    "scenario": trial.scenario,
                    "trial": str(trial.number),
                },
                [trial],
            )
        )
    for (kind, revision, interpreter, scenario), items in sorted(grouped.items()):
        result.append(
            (
                {
                    "kind": kind,
                    "revision": revision,
                    "interpreter": interpreter,
                    "scenario": scenario,
                    "trial": "aggregate",
                },
                items,
            )
        )
    return result


def format_value(value: Any) -> str:
    if value is None:
        return "unavailable"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def acceptance_report(trials: list[Trial]) -> str:
    corrected = [
        trial for trial in trials if trial.kind == "standard" and trial.revision == "corrected"
    ]
    all_summary = summarize(corrected)
    missing_stages = []
    for trial in trials:
        if trial.kind != "standard" or trial.scenario not in CAPTURE_SCENARIOS:
            continue
        for stage in CAPTURE_STAGES:
            count = len(trial.spans.get(stage, []))
            if count != 23:
                missing_stages.append(f"{trial.path.name} {stage}={count}")
        if len(trial.spans.get("audio_read", [])) < 23:
            missing_stages.append(f"{trial.path.name} audio_read<23")
    lag_status = "MET" if all_summary["lag_ge20_count"] == 0 else "UNMET"
    gap_status = "MET" if all_summary["interval_gt50_count"] == 0 else "UNMET"
    lines = [
        "# Issue 37 independent responsiveness qualification",
        "",
        "All raw heartbeat observations, including those during warmups, are included. "
        "Lag percentiles use nonnegative lag and the nearest-rank method. "
        "Signed-error ranges retain early callbacks. A window is late when an observed "
        "heartbeat interval overlapping it ends with a signed error of at least 20 ms. "
        "Rates use pooled event counts and sample counts, never an average of trial rates.",
        "",
        f"- Corrected strict lag below 20 ms: **{lag_status}**, "
        f"{all_summary['lag_ge20_count']} of {all_summary['heartbeat_count']} callbacks at or above 20 ms.",
        f"- Corrected intervals at most 50 ms: **{gap_status}**, "
        f"{all_summary['interval_gt50_count']} intervals above 50 ms.",
        f"- Authenticated probe outcomes: {all_summary['probe_ok_count']} successful, "
        f"{all_summary['probe_non_ok_count']} non-successful.",
        f"- Required capture instrumentation: **{'UNAVAILABLE' if missing_stages else 'PRESENT'}**, "
        f"{len(missing_stages)} stage-count discrepancies across the standard capture trials.",
        "- Cancellation and physical-execution outcomes require the deterministic regression receipts.",
        "",
        "## Per-interpreter and scenario comparison",
        "",
        "| Python | Scenario | Revision | Samples | Early | >=20 ms / 1,000 | >50 ms gaps | p99 lag ms | p95 turn ms | p95 probe due-to-response ms |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    by_key = {(t.interpreter, t.scenario, t.revision): [] for t in trials if t.kind == "standard"}
    for trial in trials:
        if trial.kind == "standard":
            by_key[trial.interpreter, trial.scenario, trial.revision].append(trial)
    for interpreter in INTERPRETERS:
        for scenario in SCENARIOS:
            for revision in REVISIONS:
                item = summarize(by_key[interpreter, scenario, revision])
                values = [
                    interpreter,
                    scenario,
                    revision,
                    item["heartbeat_count"],
                    item["early_count"],
                    item["lag_ge20_per_1000"],
                    item["interval_gt50_count"],
                    item["lag_p99_ms"],
                    item["turn_ms_p95"],
                    item["probe_due_to_response_ms_p95"],
                ]
                lines.append("| " + " | ".join(format_value(value) for value in values) + " |")
    lines += [
        "",
        "## PCM processing and equal post-termination windows",
        "",
        "| Python | Revision | Processing spans | Processing median ms | 25 ms windows | Late windows | Late windows / 1,000 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    decisions = []
    for interpreter in INTERPRETERS:
        comparisons = []
        for revision in REVISIONS:
            selected = by_key[interpreter, "b2", revision]
            processing = stage_summary(selected, "post_termination_processing")
            windows = stage_summary(selected, "post_termination_25ms_window")
            comparisons.append((processing, windows))
            values = [
                interpreter,
                revision,
                processing["span_count"],
                processing["duration_p50_ms"],
                windows["span_count"],
                windows["spans_overlapping_late"],
                windows["late_spans_per_1000"],
            ]
            lines.append("| " + " | ".join(format_value(value) for value in values) + " |")
        before, after = comparisons
        if (
            before[0]["span_count"] != 69
            or after[0]["span_count"] != 69
            or before[1]["fully_observed_span_count"] != 69
            or after[1]["fully_observed_span_count"] != 69
        ):
            decision = (
                "UNAVAILABLE — expected 69 processing spans and fully observed windows per revision"
            )
        elif (
            before[0]["duration_p50_ms"] > after[0]["duration_p50_ms"]
            and before[1]["late_spans_per_1000"] > after[1]["late_spans_per_1000"]
        ):
            decision = "MET — both median processing time and late-window incidence decreased"
        else:
            decision = "UNMET — reduction in both median processing time and late-window incidence was not demonstrated"
        decisions.append(decision)
        lines += ["", f"- {interpreter} buddy2 PCM improvement: **{decision}**."]
    lines += [
        "",
        "The stage-comparison CSV contains all three adapters and equal 25 ms windows. "
        "The summary CSV contains the control and diagnostic trials and per-trial results. "
        "Review the other adapter turn and probe timings for reproducible regressions. "
        "Control misses remain in workload totals and are never subtracted.",
        "",
        "The timing criteria and PCM comparison do not establish the cancellation matrix, "
        "hardware outcomes, full benchmark or physical-device behavior. Those require "
        "their separate receipts.",
        "",
    ]
    if missing_stages:
        lines.extend(["Instrumentation gaps include " + ", ".join(missing_stages), ""])
    return "\n".join(lines)


def analyze(root: Path) -> None:
    trials = load_trials(root)
    output = root / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    trial_groups = groups(trials)
    summaries = [{**key, **summarize(items)} for key, items in trial_groups]
    write_csv(output / "summary.csv", summaries, list(summaries[0]))

    callbacks = []
    probes = []
    for trial in trials:
        label = identity(trial, root)
        for index, row in enumerate(trial.callbacks):
            callbacks.append(
                {
                    **label,
                    "sample": index + 1,
                    **row,
                    "overlapping_stages": ";".join(sorted(row["overlapping_stages"])),
                }
            )
        for index, row in enumerate(trial.probes):
            probes.append({**label, "sample": index + 1, **row})
    write_csv(output / "callbacks.csv", callbacks, list(callbacks[0]))
    outliers = [
        row
        for row in callbacks
        if row["signed_error_ms"] >= LAG_LIMIT_MS
        or row["interval_ms"] is not None
        and row["interval_ms"] > GAP_LIMIT_MS
    ]
    write_csv(output / "outliers.csv", outliers, list(callbacks[0]))
    if not probes:
        raise ValueError("authenticated probe records missing")
    write_csv(output / "authenticated-probes.csv", probes, list(probes[0]))

    stage_names = sorted({stage for trial in trials for stage in trial.spans})
    stages = [
        {**key, **stage_summary(items, stage)}
        for key, items in trial_groups
        for stage in stage_names
    ]
    if not stages:
        raise ValueError("stage records missing")
    write_csv(output / "stage-comparison.csv", stages, list(stages[0]))
    report = acceptance_report(trials)
    report_path = output / "acceptance.md"
    report_path.write_text(report, encoding="utf-8")
    if report_path.read_text(encoding="utf-8") != report:
        raise RuntimeError("acceptance report verification failed")
    print(
        f"Analyzed {len(trials)} trials, {len(callbacks)} heartbeats and {len(probes)} probes into {output}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence_dir", type=Path)
    args = parser.parse_args()
    analyze(args.evidence_dir.resolve(strict=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
