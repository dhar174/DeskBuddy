"""Contracts for portable Issue 37 evidence and qualification instrumentation."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import shutil
import textwrap
from array import array
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from deskbuddy import legacy_audio
from tests.support import analyze_issue37_requalification as analysis
from tests.support import issue37_qualification as qualification


def create_trial_matrix(root: Path, path_style: str) -> None:
    completed = {}
    for trial in qualification.plan_trials():
        output = qualification.trial_output(root, trial)
        scenario = trial["scenario"]
        revision = trial["revision"]
        python = "3.11.0" if trial["interpreter"] == "311" else "3.12.2"
        relative = output.relative_to(root).as_posix()
        if path_style in ("windows", "dual"):
            recorded_path = "C:\\original-evidence\\" + relative.replace("/", "\\")
        elif path_style == "posix":
            recorded_path = "/original-evidence/" + relative
        else:
            recorded_path = relative
        probes = []
        if scenario != "alone":
            probes = [
                {
                    "scheduled": 0.01,
                    "request_start": 0.011,
                    "response": 0.012,
                    "skipped_periods": 0,
                    "outcome": "ok",
                }
            ]
        data = {
            "metadata": {
                **trial,
                "commit": qualification.REVIEWED_SHA if revision == "b7faf381" else "a" * 40,
                "python": python + " synthetic",
                "configuration": analysis.EXPECTED_CONFIGURATION,
                "runner_sha256": "b" * 64,
                "benchmark_sha256": "c" * 64,
            },
            "heartbeats": [
                {"scheduled": 0.005, "observed": 0.004, "skipped_periods": 0},
                {"scheduled": 0.010, "observed": 0.035, "skipped_periods": 4},
            ],
            "probes": probes,
            "events": [],
            "result": {
                "status": "ok",
                "raw_timings_ms": {
                    "operation_ms": [5.0] * 20,
                    "turn_ms": [5.0] * 20,
                    "shutdown_ms": [1.0] * 20,
                },
            },
        }
        qualification.save_json(output, data)
        receipt = {
            "order": trial["order"],
            "attempt": 1,
            "exit_code": 0,
            "stderr": "",
            "output": recorded_path,
            "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        }
        if path_style == "dual":
            receipt["output_relative"] = relative
        completed[str(trial["order"])] = receipt
        qualification.save_json(root / "receipts" / f"{trial['order']:03d}-attempt1.json", receipt)
    qualification.save_json(root / "qualification-checkpoint.json", {"completed": completed})


@pytest.mark.parametrize("path_style", ["relative", "windows", "posix", "dual"])
def test_analysis_accepts_relocated_receipts_and_checks_digests(
    tmp_path: Path, path_style: str
) -> None:
    original = tmp_path / "original"
    relocated = tmp_path / "relocated"
    create_trial_matrix(original, path_style)
    shutil.copytree(original, relocated)

    trials = analysis.load_trials(relocated)
    assert len(trials) == 92
    assert all(trial.path.is_relative_to(relocated) for trial in trials)
    assert analysis.summarize(trials)["lag_ge20_count"] == 92

    # The matched path cannot authorize changed bytes, even after relocation.
    sample = qualification.trial_output(relocated, qualification.plan_trials()[0])
    sample.write_bytes(sample.read_bytes() + b" ")
    with pytest.raises(ValueError, match="digest differs"):
        analysis.load_trials(relocated)


@pytest.mark.parametrize(
    "recorded",
    [
        "standard/b7faf381/python311/../python311/alone-trial1.json",
        "C:standard/b7faf381/python311/alone-trial1.json",
        "elsewhere/standard/b7faf381/python311/alone-trial1.json",
        "C:/original/standard/b7faf381/python311/alone-trial2.json",
        "",
    ],
)
def test_receipt_paths_reject_traversal_and_unmatched_outputs(recorded: str) -> None:
    expected = {"standard/b7faf381/python311/alone-trial1.json"}
    with pytest.raises(ValueError):
        analysis.receipt_output_relative(recorded, expected)


def test_analysis_rejects_disagreeing_portable_output(tmp_path: Path) -> None:
    create_trial_matrix(tmp_path, "dual")
    checkpoint_path = tmp_path / "qualification-checkpoint.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    receipt = checkpoint["completed"]["1"]
    receipt["output_relative"] = checkpoint["completed"]["2"]["output_relative"]
    qualification.save_json(checkpoint_path, checkpoint)
    qualification.save_json(tmp_path / "receipts/001-attempt1.json", receipt)
    with pytest.raises(ValueError, match="portable output disagrees"):
        analysis.load_trials(tmp_path)


def test_controller_records_evidence_relative_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corrected_sha = "a" * 40
    root = tmp_path / corrected_sha
    reviewed = tmp_path / "reviewed"
    corrected = tmp_path / "corrected"
    reviewed.mkdir()
    corrected.mkdir()
    py311, py312 = tmp_path / "python311", tmp_path / "python312"
    py311.write_text("", encoding="utf-8")
    py312.write_text("", encoding="utf-8")
    trial = qualification.plan_trials()[0]
    monkeypatch.setattr(qualification, "plan_trials", lambda: [trial])
    monkeypatch.setattr(qualification, "assert_checkout", lambda *args: None)

    def run(command: list[str], **kwargs: Any) -> SimpleNamespace:
        if "-c" in command:
            version = "3.11.0" if command[0] == str(py311) else "3.12.2"
            return SimpleNamespace(stdout=version, stderr="")
        output = Path(command[command.index("--output") + 1])
        qualification.save_json(output, {"metadata": {"order": trial["order"]}})
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(qualification.subprocess, "run", run)
    args = SimpleNamespace(
        evidence=str(root),
        reviewed=str(reviewed),
        corrected=str(corrected),
        corrected_sha=corrected_sha,
        python311=str(py311),
        python312=str(py312),
        retry_failed=False,
        watchdog_seconds=10,
    )
    qualification.run_controller(args)
    checkpoint = json.loads((root / "qualification-checkpoint.json").read_text(encoding="utf-8"))
    receipt = checkpoint["completed"]["1"]
    assert receipt["output"] == str(qualification.trial_output(root, trial))
    assert (
        receipt["output_relative"]
        == qualification.trial_output(root, trial).relative_to(root).as_posix()
    )
    assert json.loads((root / "receipts/001-attempt1.json").read_text(encoding="utf-8")) == receipt


async def test_benchmark_instrumentation_marks_warmup_and_measured_operations() -> None:
    events: list[tuple[str, str, dict[str, Any]]] = []
    bench = qualification.instrumented_benchmark(
        lambda stage, phase, **kwargs: events.append((stage, phase, kwargs))
    )

    async def operation() -> dict[str, Any]:
        await asyncio.sleep(0)
        return {}

    result = await bench._collect_samples(
        operation=operation, warmups=1, repetitions=2, heartbeat_ms=5, settle_ms=0
    )
    assert result["timings_ms"]["operation_ms"]["count"] == 2
    assert events == [
        ("operation", phase, {"iteration": iteration, "measured": iteration >= 1})
        for iteration in range(3)
        for phase in ("start", "end")
    ]


def test_padding_anchors_cover_historical_and_current_capture() -> None:
    # The tail of the reviewed revision is stable evidence for its anchor.
    historical = """def capture_pcm():
    normalized = _normalize(samples)
    trimmed = _trim(normalized, threshold)
    padding = array("h", [0]) * int(0.5 * rate)
    result = array("h", padding)
    result.extend(trimmed)
    result.extend(padding)
    _raise_if_stopped(stop)
    return sample_width, result
"""
    current = textwrap.dedent(inspect.getsource(legacy_audio.capture_pcm))
    for source in (historical, current):
        instrumented = qualification.instrument_capture_source(source)
        compile(instrumented, "capture.py", "exec")
        assert instrumented.index('_issue37_mark("padding", "start")') < instrumented.index(
            'padding = array("h", [0])'
        )
        assert instrumented.index('_issue37_mark("padding", "end")') > instrumented.index(
            "result.extend(padding)"
        )

    events: list[tuple[str, str]] = []
    namespace = {
        "array": array,
        "samples": array("h", [5]),
        "threshold": 500,
        "rate": 2,
        "stop": None,
        "sample_width": 2,
        "_normalize": lambda samples: samples,
        "_trim": lambda samples, threshold: samples,
        "_raise_if_stopped": lambda stop: None,
        "_issue37_mark": lambda stage, phase: events.append((stage, phase)),
    }
    exec(
        compile(qualification.instrument_capture_source(historical), "capture.py", "exec"),
        namespace,
    )
    width, padded = namespace["capture_pcm"]()
    assert width == 2 and padded.tolist() == [0, 5, 0]
    assert events == [("padding", "start"), ("padding", "end")]


@pytest.mark.parametrize("source", ["no match", "anchor anchor"])
def test_instrumentation_anchor_changes_fail_closed(source: str) -> None:
    with pytest.raises(RuntimeError, match="Instrumentation anchor occurs"):
        qualification.replace_once(source, "anchor", "mark")
