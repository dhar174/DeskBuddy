"""Sequential, resumable Issue 37 timing qualification with raw timestamps.

The controller launches one isolated child per trial. Each child loads the same
benchmark support module from this checkout and production code from its target
checkout. The optional diagnostic loop policy is confined to its own child.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import functools
import hashlib
import importlib.util
import inspect
import json
import os
import platform
import subprocess
import sys
import tempfile
import textwrap
import time
from array import array
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REVIEWED_SHA = "b7faf381e10bf7c3d6ea480b784b1a16c2239c48"
SCENARIOS = ("alone", "auth", "rootidle", "idle", "root", "w1", "b2")
VARIANTS = {
    "rootidle": "buddy1",
    "idle": "windows.buddy2",
    "root": "buddy1",
    "w1": "windows.buddy1",
    "b2": "windows.buddy2",
}
CONFIG = {
    "warmups": 3,
    "repetitions": 20,
    "heartbeat_ms": 5,
    "probe_ms": 20,
    "settle_ms": 10,
    "sleep_ms": 310,
    "idle_window_ms": 250,
    "audio_read_delay_ms": 1,
    "whisper_delay_ms": 10,
    "stall_ms": 250,
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    if json.loads(path.read_text(encoding="utf-8")) != value:
        raise RuntimeError(f"JSON readback mismatch: {path}")


def git(target: Path, *arguments: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(target), *arguments], capture_output=True, text=True, check=True
    )
    if completed.stderr.strip():
        raise RuntimeError(f"git emitted stderr: {completed.stderr.strip()}")
    return completed.stdout.strip()


def assert_checkout(target: Path, expected: str) -> None:
    actual = git(target, "rev-parse", "HEAD")
    if actual != expected:
        raise RuntimeError(f"Unexpected checkout head for {target}: {actual}, expected {expected}")
    status = git(target, "status", "--porcelain", "--untracked-files=all")
    if status:
        raise RuntimeError(f"Checkout must be clean during qualification: {target}\n{status}")


def replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise RuntimeError(f"Instrumentation anchor occurs {source.count(old)} times: {old!r}")
    return source.replace(old, new, 1)


def instrument_benchmark_source(source: str) -> str:
    """Add measurements to the frozen benchmark's explicit source anchors.

    These anchors retain the reviewed workload semantics. A changed or
    duplicated anchor aborts the qualification instead of silently collecting
    a different measurement.
    """
    source = replace_once(
        source,
        "            started = time.perf_counter()\n            outcome = await operation()",
        "            mark('operation', 'start', iteration=index, measured=index >= warmups)\n"
        "            started = time.perf_counter()\n            outcome = await operation()\n"
        "            mark('operation', 'end', iteration=index, measured=index >= warmups)",
    )
    source = replace_once(
        source,
        "        shutdown_started = time.perf_counter()\n        if stop_event is not None:",
        "        mark('listener_shutdown', 'start')\n"
        "        shutdown_started = time.perf_counter()\n        if stop_event is not None:",
    )
    source = replace_once(
        source,
        "        shutdown_ms = (time.perf_counter() - shutdown_started) * 1000.0\n"
        "        module.MyFunctions.send_response = base_send_response",
        "        shutdown_ms = (time.perf_counter() - shutdown_started) * 1000.0\n"
        "        mark('listener_shutdown', 'end')\n"
        "        module.MyFunctions.send_response = base_send_response",
    )
    return source


def instrumented_benchmark(mark: Any) -> Any:
    benchmark_path = Path(__file__).with_name("measure_legacy_responsiveness.py")
    source = instrument_benchmark_source(benchmark_path.read_text(encoding="utf-8"))
    spec = importlib.util.spec_from_loader("issue37_benchmark_runtime", loader=None)
    if spec is None:
        raise RuntimeError("could not create benchmark module")
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(benchmark_path)
    module.mark = mark
    sys.modules[spec.name] = module
    exec(compile(source, str(benchmark_path), "exec"), vars(module))
    return module


def install_probes(
    bench: Any, heartbeats: list[dict[str, Any]], probes: list[dict[str, Any]]
) -> None:
    async def heartbeat(self: Any, stop: asyncio.Event) -> None:
        self.origin = time.perf_counter()
        interval = self.interval_s
        due = self.origin + interval
        previous_observed = None
        previous_error = None
        while not stop.is_set():
            await asyncio.sleep(max(0.0, due - time.perf_counter()))
            if stop.is_set():
                break
            observed = time.perf_counter()
            skipped = max(0, int((observed - due) // interval))
            error = (observed - due) * 1000.0
            self.missed_probes += skipped
            heartbeats.append(
                {
                    "scheduled": due,
                    "observed": observed,
                    "signed_error_ms": error,
                    "previous_signed_error_ms": previous_error,
                    "interval_ms": (observed - previous_observed) * 1000.0
                    if previous_observed is not None
                    else None,
                    "skipped_periods": skipped,
                }
            )
            self.samples.append(
                {
                    "scheduled_ms": (due - self.origin) * 1000.0,
                    "observed_ms": (observed - self.origin) * 1000.0,
                    "lag_ms": max(0.0, error),
                    "missed_before_sample": skipped,
                }
            )
            previous_observed = observed
            previous_error = error
            due += (skipped + 1) * interval

    async def authenticated(self: Any) -> None:
        due = self.origin
        while not self.stop_event.is_set():
            await asyncio.sleep(max(0.0, due - time.perf_counter()))
            if self.stop_event.is_set():
                break
            request_start = time.perf_counter()
            skipped = max(0, int((request_start - due) // self.interval_s))
            self.missed_probes += skipped
            raw: dict[str, Any] = {
                "scheduled": due,
                "request_start": request_start,
                "response": None,
                "ping_start": None,
                "ping_response": None,
                "poll_start": None,
                "poll_response": None,
                "ack_start": None,
                "ack_response": None,
                "skipped_periods": skipped,
                "outcome": "ok",
            }
            sample: dict[str, Any] = {
                "scheduled_ms": (due - self.origin) * 1000.0,
                "request_started_ms": (request_start - self.origin) * 1000.0,
                "missed_before_probe": skipped,
                "status": "ok",
            }
            try:
                raw["ping_start"] = time.perf_counter()
                ping = await self._request("ping")
                raw["ping_response"] = time.perf_counter()
                if not ping.ok:
                    raise RuntimeError(f"ping failed: {ping.error}")
                raw["poll_start"] = time.perf_counter()
                poll = await self._request("poll_transcript")
                raw["poll_response"] = time.perf_counter()
                if not poll.ok:
                    raise RuntimeError(f"poll failed: {poll.error}")
                if isinstance(poll.result, dict) and isinstance(poll.result.get("id"), str):
                    raw["ack_start"] = time.perf_counter()
                    ack = await self._request("ack_transcript", {"id": poll.result["id"]})
                    raw["ack_response"] = time.perf_counter()
                    if not ack.ok or ack.result is not True:
                        raise RuntimeError(f"ack failed: {ack.error}")
                sample["ping_rtt_ms"] = (raw["ping_response"] - raw["ping_start"]) * 1000.0
                sample["poll_rtt_ms"] = (raw["poll_response"] - raw["poll_start"]) * 1000.0
                sample["ack_rtt_ms"] = (
                    (raw["ack_response"] - raw["ack_start"]) * 1000.0
                    if raw["ack_response"] is not None
                    else None
                )
            except TimeoutError:
                self.timeouts += 1
                raw["outcome"] = sample["status"] = "timeout"
            except Exception as error:
                error_text = f"{type(error).__name__}: {error}"
                self.errors.append(error_text)
                raw["outcome"] = sample["status"] = "error"
                raw["error"] = sample["error"] = error_text
            raw["response"] = time.perf_counter()
            sample["response_ms"] = (raw["response"] - self.origin) * 1000.0
            sample["due_to_response_ms"] = max(0.0, raw["response"] - due) * 1000.0
            self.samples.append(sample)
            probes.append(raw)
            due += (skipped + 1) * self.interval_s

    bench.LoopProbe.run = heartbeat
    bench.AuthenticatedLoopbackProber._run = authenticated


def wrap_stage(owner: Any, attribute: str, stage: str, mark: Any, *, static: bool = False) -> None:
    original = getattr(owner, attribute)
    if inspect.iscoroutinefunction(original):

        @functools.wraps(original)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            mark(stage, "start")
            try:
                return await original(*args, **kwargs)
            finally:
                mark(stage, "end")

        wrapped = async_wrapper
    else:

        @functools.wraps(original)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            mark(stage, "start")
            try:
                return original(*args, **kwargs)
            finally:
                mark(stage, "end")

        wrapped = sync_wrapper
    setattr(owner, attribute, staticmethod(wrapped) if static else wrapped)


def instrument_capture_source(source: str) -> str:
    """Add padding timestamps to both reviewed and corrected capture code."""
    source = replace_once(
        source,
        '    padding = array("h", [0]) * int(0.5 * rate)',
        '    _issue37_mark("padding", "start")\n    padding = array("h", [0]) * int(0.5 * rate)',
    )
    source = replace_once(
        source,
        "    _raise_if_stopped(stop)\n    return sample_width, result",
        '    _issue37_mark("padding", "end")\n'
        "    _raise_if_stopped(stop)\n    return sample_width, result",
    )
    return source


def instrument_capture_padding(audio: Any, mark: Any) -> None:
    source = instrument_capture_source(textwrap.dedent(inspect.getsource(audio.capture_pcm)))
    audio._issue37_mark = mark
    exec(compile(source, audio.__file__, "exec"), vars(audio))


def instrument_robot(bench: Any, module: Any, mark: Any, diagnostic: str | None) -> None:
    import deskbuddy.legacy_audio as audio

    instrument_capture_padding(audio, mark)
    if diagnostic == "pcm-isolation":
        # Verify every diagnostic call receives the identical review fixture.
        fixture = array("h", [1200]) * 1024 + array("h", [0]) * (81 * 1024)
        normalized = array("h", (int(sample * (16384.0 / 1200)) for sample in fixture))
        trimmed = normalized[:1024]

        if hasattr(audio, "_trim_bounds"):

            def precomputed_bounds(
                samples: array, extrema: Any, multiplier: float, threshold: int, stop: Any
            ) -> tuple[int, int]:
                if samples.tobytes() != fixture.tobytes() or threshold != 500:
                    raise AssertionError("unexpected PCM isolation fixture")
                if multiplier != 16384.0 / 1200 or len(extrema) != 82:
                    raise AssertionError("unexpected PCM isolation statistics")
                return 0, 1024

            def precomputed_range(
                samples: array, start: int, end: int, multiplier: float, stop: Any
            ) -> array:
                if samples.tobytes() != fixture.tobytes() or (start, end) != (0, 1024):
                    raise AssertionError("unexpected PCM isolation boundaries")
                if multiplier != 16384.0 / 1200:
                    raise AssertionError("unexpected PCM isolation multiplier")
                return trimmed[:]

            audio._trim_bounds = precomputed_bounds
            audio._normalize_range = precomputed_range
        else:

            def precomputed_normalize(samples: array) -> array:
                if samples.tobytes() != fixture.tobytes():
                    raise AssertionError("unexpected PCM isolation fixture")
                return normalized[:]

            def precomputed_trim(samples: array, threshold: int) -> array:
                if threshold != 500 or samples.tobytes() != normalized.tobytes():
                    raise AssertionError("unexpected PCM isolation normalization")
                return trimmed[:]

            audio._normalize = precomputed_normalize
            audio._trim = precomputed_trim

    for attribute, stage in (
        ("_normalize", "normalization"),
        ("_trim", "trimming"),
        ("_normalize_range", "normalization"),
        ("_trim_bounds", "trimming"),
        ("capture_pcm", "capture_pcm"),
        ("write_wav", "write_wav"),
    ):
        if hasattr(audio, attribute):
            wrap_stage(audio, attribute, stage, mark)
    wrap_stage(tempfile, "mkstemp", "tempfile_create", mark)
    wrap_stage(Path, "unlink", "unlink", mark)
    wrap_stage(bench._FakeAudioStream, "read", "audio_read", mark)
    wrap_stage(bench._FakeAudioStream, "stop_stream", "stop_stream", mark)
    wrap_stage(bench._FakeAudioStream, "close", "stream_close", mark)
    wrap_stage(bench._FakeWhisper, "transcribe", "whisper", mark)
    original_audio_factory = bench._FakeAudioBackend.PyAudio

    def audio_factory(self: Any) -> Any:
        backend = original_audio_factory(self)
        wrap_stage(backend, "terminate", "audio_terminate", mark)
        return backend

    bench._FakeAudioBackend.PyAudio = audio_factory
    wrap_stage(module.MyFunctions, "picoh_wait", "picoh_wait", mark, static=True)
    wrap_stage(module.MyFunctions, "send_response", "send_response", mark, static=True)


def install_clock_alignment() -> None:
    if sys.platform != "win32":
        raise RuntimeError("clock-alignment diagnostic requires Windows ProactorEventLoop")

    class DiagnosticLoop(asyncio.ProactorEventLoop):
        def __init__(self) -> None:
            super().__init__()
            self._clock_resolution = time.get_clock_info("perf_counter").resolution

        def time(self) -> float:
            return time.perf_counter()

    class Policy(asyncio.WindowsProactorEventLoopPolicy):
        _loop_factory = DiagnosticLoop

    asyncio.set_event_loop_policy(Policy())


def run_child(args: argparse.Namespace) -> None:
    target = Path(args.target).resolve(strict=True)
    scenario = args.scenario
    diagnostic = args.diagnostic
    events: list[dict[str, Any]] = []
    heartbeats: list[dict[str, Any]] = []
    probes: list[dict[str, Any]] = []
    raw_timings: dict[str, Any] = {}

    def mark(stage: str, phase: str, **extra: Any) -> None:
        events.append({"timestamp": time.perf_counter(), "stage": stage, "phase": phase, **extra})

    bench = instrumented_benchmark(mark)
    install_probes(bench, heartbeats, probes)
    original_metric_summary = bench._metric_summary

    def record_metric_samples(samples: dict[str, list[float]]) -> Any:
        raw_timings.update({name: values[:] for name, values in samples.items()})
        return original_metric_summary(samples)

    bench._metric_summary = record_metric_samples
    if diagnostic == "clock-alignment":
        install_clock_alignment()

    async def main(profile: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        bench._configure_offline_environment(profile)
        bench._install_target_imports(target)
        loop_info = {
            "class": type(asyncio.get_running_loop()).__qualname__,
            "resolution": asyncio.get_running_loop()._clock_resolution,
        }
        if scenario in ("alone", "auth"):
            server = prober = None
            if scenario == "auth":
                _, server, prober, _ = await bench._open_authenticated_probe(
                    target=target, variant="windows.buddy2"
                )

            async def sleep_workload() -> None:
                await asyncio.sleep(CONFIG["sleep_ms"] / 1000.0)

            try:
                result = await bench._collect_samples(
                    operation=sleep_workload,
                    warmups=CONFIG["warmups"],
                    repetitions=CONFIG["repetitions"],
                    heartbeat_ms=CONFIG["heartbeat_ms"],
                    settle_ms=CONFIG["settle_ms"],
                )
            finally:
                if prober is not None:
                    await prober.stop()
                    await server.stop()
            if prober is not None:
                result["authenticated_probe"] = prober.report()
            result["status"] = "ok"
        else:
            robot = __import__(VARIANTS[scenario], fromlist=["MyFunctions"])
            instrument_robot(bench, robot, mark, diagnostic)
            result = await bench._run_robot_listener_case(
                target=target,
                variant=VARIANTS[scenario],
                mode="idle" if scenario in ("rootidle", "idle") else "capture",
                profile=profile,
                warmups=CONFIG["warmups"],
                repetitions=CONFIG["repetitions"],
                heartbeat_ms=CONFIG["heartbeat_ms"],
                settle_ms=CONFIG["settle_ms"],
                idle_window_ms=CONFIG["idle_window_ms"],
                audio_read_delay_ms=CONFIG["audio_read_delay_ms"],
                whisper_delay_ms=CONFIG["whisper_delay_ms"],
                stall_ms=CONFIG["stall_ms"],
            )
        result["raw_timings_ms"] = raw_timings
        return result, loop_info

    with tempfile.TemporaryDirectory(prefix="deskbuddy-issue37-qualified-") as temporary:
        with contextlib.redirect_stdout(bench.QuietStream()):
            result, loop_info = asyncio.run(main(Path(temporary)))
    if not heartbeats or result.get("status") != "ok":
        raise RuntimeError("trial did not produce successful heartbeat measurements")
    if scenario != "alone" and not probes:
        raise RuntimeError("authenticated probe produced no samples")
    if scenario in ("root", "w1", "b2"):
        calls = result["calls"]
        expected = CONFIG["warmups"] + CONFIG["repetitions"]
        if calls["whisper_calls"] != expected or calls["transcript_enqueues"] != expected:
            raise RuntimeError(f"capture call count mismatch: {calls}")
        if result["targeted_fake_stall_injections"] != CONFIG["repetitions"]:
            raise RuntimeError("not every measured capture received its target stall")
    clocks = {}
    for name in ("perf_counter", "monotonic"):
        info = time.get_clock_info(name)
        clocks[name] = {
            "implementation": info.implementation,
            "resolution": info.resolution,
            "monotonic": info.monotonic,
            "adjustable": info.adjustable,
        }
    report = {
        "schema_version": 1,
        "metadata": {
            "revision": args.revision,
            "commit": args.commit,
            "interpreter": args.interpreter,
            "scenario": scenario,
            "trial": args.trial,
            "diagnostic": diagnostic,
            "order": args.order,
            "target_checkout": str(target),
            "runner_sha256": file_hash(Path(__file__)),
            "benchmark_sha256": file_hash(
                Path(__file__).with_name("measure_legacy_responsiveness.py")
            ),
            "python": sys.version,
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "clock": clocks,
            "loop": loop_info,
            "configuration": CONFIG,
        },
        "heartbeats": heartbeats,
        "probes": probes,
        "events": events,
        "result": result,
    }
    save_json(Path(args.output), report)
    print(f"Wrote {args.output}: {len(heartbeats)} heartbeats, {len(probes)} probes")


def plan_trials() -> list[dict[str, Any]]:
    plan = []
    pair = 0
    for interpreter in ("311", "312"):
        for scenario in SCENARIOS:
            for trial in (1, 2, 3):
                revisions = (
                    ("b7faf381", "corrected") if pair % 2 == 0 else ("corrected", "b7faf381")
                )
                for revision in revisions:
                    plan.append(
                        {
                            "interpreter": interpreter,
                            "scenario": scenario,
                            "trial": trial,
                            "revision": revision,
                            "diagnostic": None,
                        }
                    )
                pair += 1
    for diagnostic, scenario in (("clock-alignment", "auth"), ("pcm-isolation", "b2")):
        for interpreter in ("311", "312"):
            revisions = ("b7faf381", "corrected") if pair % 2 == 0 else ("corrected", "b7faf381")
            for revision in revisions:
                plan.append(
                    {
                        "interpreter": interpreter,
                        "scenario": scenario,
                        "trial": 1,
                        "revision": revision,
                        "diagnostic": diagnostic,
                    }
                )
            pair += 1
    for order, trial in enumerate(plan, start=1):
        trial["order"] = order
    return plan


def trial_output(root: Path, trial: dict[str, Any]) -> Path:
    if trial["diagnostic"]:
        return (
            root
            / "diagnostics"
            / trial["diagnostic"]
            / trial["revision"]
            / f"python{trial['interpreter']}.json"
        )
    return (
        root
        / "standard"
        / trial["revision"]
        / f"python{trial['interpreter']}"
        / f"{trial['scenario']}-trial{trial['trial']}.json"
    )


@contextlib.contextmanager
def controller_lock(path: Path) -> Any:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            if lock.read(1) == b"":
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == "nt":
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock, fcntl.LOCK_UN)


def run_controller(args: argparse.Namespace) -> None:
    root = Path(args.evidence).resolve()
    targets = {
        "b7faf381": Path(args.reviewed).resolve(strict=True),
        "corrected": Path(args.corrected).resolve(strict=True),
    }
    commits = {"b7faf381": REVIEWED_SHA, "corrected": args.corrected_sha}
    interpreters = {
        "311": Path(args.python311).resolve(strict=True),
        "312": Path(args.python312).resolve(strict=True),
    }
    if root.name != args.corrected_sha:
        raise RuntimeError("evidence directory name must equal corrected source SHA")
    if len(args.corrected_sha) != 40 or args.corrected_sha == REVIEWED_SHA:
        raise RuntimeError("expected distinct, full corrected source SHA")
    plan = plan_trials()
    config = {
        "targets": {key: str(value) for key, value in targets.items()},
        "commits": commits,
        "interpreters": {key: str(value) for key, value in interpreters.items()},
        "runner_sha256": file_hash(Path(__file__)),
        "benchmark_sha256": file_hash(Path(__file__).with_name("measure_legacy_responsiveness.py")),
        "plan": plan,
    }
    checkpoint_path = root / "qualification-checkpoint.json"
    with controller_lock(root / "qualification.lock"):
        for revision, target in targets.items():
            assert_checkout(target, commits[revision])
        for version, interpreter in interpreters.items():
            result = subprocess.run(
                [
                    str(interpreter),
                    "-c",
                    "import sys; print('.'.join(map(str, sys.version_info[:3])))",
                ],
                check=True,
                text=True,
                capture_output=True,
            )
            if result.stderr.strip():
                raise RuntimeError(f"interpreter emitted stderr: {result.stderr}")
            expected = {"311": "3.11.0", "312": "3.12.2"}[version]
            if result.stdout.strip() != expected:
                raise RuntimeError(f"expected Python {expected}, got {result.stdout.strip()}")
        if checkpoint_path.exists():
            checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            if checkpoint["configuration"] != config:
                raise RuntimeError("checkpoint configuration differs from current inputs")
        else:
            checkpoint = {
                "configuration": config,
                "created_utc": utc_now(),
                "completed": {},
                "failures": [],
            }
            save_json(checkpoint_path, checkpoint)
        for trial in plan:
            key = str(trial["order"])
            output = trial_output(root, trial)
            if key in checkpoint["completed"]:
                if (
                    not output.is_file()
                    or file_hash(output) != checkpoint["completed"][key]["sha256"]
                ):
                    raise RuntimeError(f"completed trial missing or changed: {output}")
                continue
            if output.exists():
                raise RuntimeError(f"uncheckpointed output requires inspection: {output}")
            if (
                checkpoint["failures"]
                and checkpoint["failures"][-1]["order"] == trial["order"]
                and not args.retry_failed
            ):
                raise RuntimeError(
                    "last trial failed; inspect receipt and explicitly use --retry-failed"
                )
            assert_checkout(targets[trial["revision"]], commits[trial["revision"]])
            # An interrupted controller may have left its previous child alive.
            # That child owns this separate lock until its workload exits.
            with controller_lock(root / "qualification-child.lock"):
                pass
            command = [
                str(interpreters[trial["interpreter"]]),
                str(Path(__file__).resolve()),
                "--child",
                "--target",
                str(targets[trial["revision"]]),
                "--output",
                str(output),
                "--revision",
                trial["revision"],
                "--commit",
                commits[trial["revision"]],
                "--interpreter",
                trial["interpreter"],
                "--scenario",
                trial["scenario"],
                "--trial",
                str(trial["trial"]),
                "--order",
                str(trial["order"]),
                "--child-lock",
                str(root / "qualification-child.lock"),
            ]
            if trial["diagnostic"]:
                command.extend(("--diagnostic", trial["diagnostic"]))
            started = utc_now()
            try:
                result = subprocess.run(
                    command,
                    cwd=targets[trial["revision"]],
                    capture_output=True,
                    text=True,
                    timeout=args.watchdog_seconds,
                    check=False,
                )
                exit_code, stdout, stderr = result.returncode, result.stdout, result.stderr
            except subprocess.TimeoutExpired as error:
                exit_code = None
                stdout = str(error.stdout or "")
                stderr = f"watchdog timeout: {error}"
            except KeyboardInterrupt:
                exit_code = None
                stdout = ""
                stderr = "controller interrupted while child was running"
            attempt = 1 + sum(
                failure["order"] == trial["order"] for failure in checkpoint["failures"]
            )
            receipt = {
                "order": trial["order"],
                "attempt": attempt,
                "command": command,
                "started_utc": started,
                "finished_utc": utc_now(),
                "exit_code": exit_code,
                "stdout": stdout,
                "stderr": stderr,
                # Preserve the historical field for existing manifest tools and
                # also include a portable reference for relocated evidence.
                "output": str(output),
                "output_relative": output.relative_to(root).as_posix(),
            }
            if exit_code == 0 and not stderr.strip() and output.is_file():
                data = json.loads(output.read_text(encoding="utf-8"))
                if data["metadata"]["order"] != trial["order"]:
                    raise RuntimeError(f"trial identity mismatch: {output}")
                receipt["sha256"] = file_hash(output)
                checkpoint["completed"][key] = receipt
            else:
                checkpoint["failures"].append(receipt)
            save_json(root / "receipts" / f"{trial['order']:03d}-attempt{attempt}.json", receipt)
            save_json(checkpoint_path, checkpoint)
            if key not in checkpoint["completed"]:
                raise RuntimeError(f"trial failed, inspect receipt for order {trial['order']}")
            print(f"completed {trial['order']}/{len(plan)}: {output}", flush=True)
        checkpoint["finished_utc"] = utc_now()
        save_json(checkpoint_path, checkpoint)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--child-lock")
    parser.add_argument("--reviewed")
    parser.add_argument("--corrected")
    parser.add_argument("--corrected-sha")
    parser.add_argument("--python311")
    parser.add_argument("--python312")
    parser.add_argument("--evidence")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--watchdog-seconds", type=float, default=180.0)
    parser.add_argument("--target")
    parser.add_argument("--output")
    parser.add_argument("--revision", choices=("b7faf381", "corrected"))
    parser.add_argument("--commit")
    parser.add_argument("--interpreter", choices=("311", "312"))
    parser.add_argument("--scenario", choices=SCENARIOS)
    parser.add_argument("--trial", type=int)
    parser.add_argument("--order", type=int)
    parser.add_argument("--diagnostic", choices=("clock-alignment", "pcm-isolation"))
    args = parser.parse_args()
    required = (
        ("target", "output", "revision", "commit", "interpreter", "scenario", "trial", "order")
        if args.child
        else ("reviewed", "corrected", "corrected_sha", "python311", "python312", "evidence")
    )
    missing = [name for name in required if getattr(args, name) is None]
    if missing:
        parser.error(f"missing arguments: {', '.join(missing)}")
    if args.watchdog_seconds <= 0:
        parser.error("watchdog must be positive")
    if args.child:
        if args.child_lock:
            with controller_lock(Path(args.child_lock)):
                run_child(args)
        else:
            run_child(args)
    else:
        run_controller(args)


if __name__ == "__main__":
    main()
