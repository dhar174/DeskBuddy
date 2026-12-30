import asyncio
import hashlib
import json
import sys
from pathlib import Path

import pytest

from deskbuddy import warm_speech_worker as w

WORKER_SHA = hashlib.sha256(b"synthetic worker").hexdigest()
PROFILE_SHA = "b" * 64
COMMAND = (str(Path(sys.executable).resolve()), "synthetic-worker")
CONFIG = {}


@pytest.fixture(autouse=True)
def config(tmp_path):
    worker = tmp_path.resolve() / "worker.py"
    worker.write_bytes(b"synthetic worker")
    CONFIG.clear()
    CONFIG.update(
        command=COMMAND, worker=worker, worker_sha256=WORKER_SHA, profile_sha256=PROFILE_SHA
    )
    return tmp_path.resolve()


def new_inv(**kwargs):
    return w.WarmInvocation(**CONFIG, **kwargs)


class Reader:
    def __init__(self):
        self.q = asyncio.Queue()

    async def readline(self):
        return await self.q.get()

    async def read(self, _n):
        return b""

    def put(self, row):
        self.q.put_nowait(json.dumps(row).encode() + b"\n")


class Stdin:
    def __init__(self, proc):
        self.proc = proc

    def write(self, data):
        frame = json.loads(data)
        self.proc.frames.append(frame)
        if frame["op"] == "close":
            self.proc.stdout.put({"status": "closed"})
            self.proc.returncode = 0
        elif not self.proc.stall:
            req = frame["request"]
            self.proc.stdout.put(
                {
                    "request_id": ("wrong" if self.proc.wrong else req["request_id"]),
                    "status": "ok",
                    "samples": 56832,
                    "sentences": 1,
                    "load_s": 0,
                    "generation_s": 0.85,
                }
            )

    async def drain(self):
        pass


class Proc:
    def __init__(self, stall=False, wrong=False, wrong_ready=False):
        self.stdout = Reader()
        self.stderr = Reader()
        self.stdin = Stdin(self)
        self.frames = []
        self.returncode = None
        self.killed = False
        self.stall = stall
        self.wrong = wrong
        self.stdout.put(
            {
                "status": "ready",
                "worker_variant": ("wrong" if wrong_ready else WORKER_SHA),
                "synthesis_profile": PROFILE_SHA,
                "max_turns": 8,
                "load_s": 2.4,
            }
        )

    async def wait(self):
        return self.returncode

    def kill(self):
        self.killed = True
        self.returncode = -1


def factory(proc):
    calls = []

    async def spawn(*args, **kwargs):
        calls.append(args)
        assert args == COMMAND and kwargs["limit"] == 4096
        return proc

    return spawn, calls


def req(i):
    return w.SpeechRequest(f"{i:032x}", "The sky is usually a nice blue!")


def test_prewarm_three_serial_requests_one_process_and_explicit_close():
    async def test():
        proc = Proc()
        spawn, calls = factory(proc)
        inv = new_inv(spawn=spawn)
        await inv.prewarm()
        for i in (1, 2, 3):
            row = json.loads(await inv.run(req(i)))
            assert row["request_id"] == req(i).request_id
        await inv.aclose()
        assert len(calls) == 1 and len(proc.frames) == 4 and proc.frames[-1] == {"op": "close"}
        assert inv.closed and not inv.quarantined and not proc.killed

    asyncio.run(test())


def test_duplicate_rejected_no_replay():
    async def test():
        proc = Proc()
        spawn, _ = factory(proc)
        inv = new_inv(spawn=spawn)
        await inv.run(req(1))
        with pytest.raises(w.SpeechError):
            await inv.run(req(1))
        assert len(proc.frames) == 1
        await inv.aclose()

    asyncio.run(test())


def test_concurrent_request_and_cancellation_quarantines():
    async def test():
        proc = Proc(stall=True)
        spawn, calls = factory(proc)
        inv = new_inv(spawn=spawn)
        await inv.prewarm()
        task = asyncio.create_task(inv.run(req(1)))
        while not proc.frames:
            await asyncio.sleep(0)
        with pytest.raises(w.SpeechError):
            await inv.run(req(2))
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert proc.killed and inv.quarantined and inv.cleanup_uncertain
        with pytest.raises(w.SpeechError):
            await inv.run(req(3))
        assert len(calls) == 1

    asyncio.run(test())


def test_wrong_receipt_quarantines_no_restart():
    async def test():
        proc = Proc(wrong=True)
        spawn, calls = factory(proc)
        inv = new_inv(spawn=spawn)
        with pytest.raises(w.SpeechError):
            await inv.run(req(1))
        assert proc.killed and inv.quarantined
        with pytest.raises(w.SpeechError):
            await inv.run(req(2))
        assert len(calls) == 1

    asyncio.run(test())


def test_bad_ready_pin_no_request():
    async def test():
        proc = Proc(wrong_ready=True)
        spawn, _ = factory(proc)
        inv = new_inv(spawn=spawn)
        with pytest.raises(w.SpeechError):
            await inv.prewarm()
        assert not proc.frames and proc.killed

    asyncio.run(test())


def test_worker_exits_no_auto_reopen():
    async def test():
        proc = Proc()
        spawn, calls = factory(proc)
        inv = new_inv(spawn=spawn)
        await inv.prewarm()
        proc.returncode = 0
        with pytest.raises(w.SpeechError):
            await inv.run(req(1))
        assert len(calls) == 1 and inv.quarantined

    asyncio.run(test())


def test_timeout_quarantines():
    async def test():
        proc = Proc(stall=True)
        spawn, calls = factory(proc)
        inv = new_inv(spawn=spawn, timeout=0.05)
        await inv.prewarm()
        with pytest.raises(TimeoutError):
            await inv.run(req(1))
        assert inv.quarantined and proc.killed and len(calls) == 1

    asyncio.run(test())


def test_provider_composition_no_process(config):
    inv = new_inv()
    pins = w.VoicePins("test-voice", (("variant", WORKER_SHA),), ((1, "a", "phoneme"),))
    session = w.WarmSpeechSession(bundles=config, pins=pins, invocation=inv)
    assert inv.proc is None and not inv.active
    assert session.provider._bundles == config


def test_closing_reservation_blocks_run_and_second_close():
    async def test():
        proc = Proc()

        class SlowClose(Stdin):
            def write(self, data):
                frame = json.loads(data)
                if frame["op"] == "close":
                    self.proc.frames.append(frame)
                else:
                    super().write(data)

        proc.stdin = SlowClose(proc)
        spawn, calls = factory(proc)
        inv = new_inv(spawn=spawn)
        await inv.prewarm()
        close = asyncio.create_task(inv.aclose())
        while not proc.frames:
            await asyncio.sleep(0)
        with pytest.raises(w.SpeechError):
            await inv.run(req(1))
        with pytest.raises(w.SpeechError):
            await inv.aclose()
        proc.stdout.put({"status": "closed"})
        proc.returncode = 0
        await close
        assert inv.closed and len(calls) == 1 and proc.frames == [{"op": "close"}]

    asyncio.run(test())


def test_bundle_validation_failure_closes_successfully_started_session(config):
    async def test():
        proc = Proc()
        spawn, calls = factory(proc)
        inv = new_inv(spawn=spawn)
        pins = w.VoicePins("test-voice", (("variant", WORKER_SHA),), ((1, "a", "phoneme"),))
        session = w.WarmSpeechSession(bundles=config, pins=pins, invocation=inv)
        await session.prewarm()
        # Mock worker receipt claims success but bundle does not exist.
        with pytest.raises(w.SpeechError):
            await session.synthesize(req(1))
        assert inv.closed and len(calls) == 1 and proc.frames[-1] == {"op": "close"}

    asyncio.run(test())


def test_worker_creation_flags_are_platform_safe(monkeypatch):
    import subprocess
    import sys

    from deskbuddy.local_speech_worker import worker_creation_flags

    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    assert worker_creation_flags() == 0
    monkeypatch.setattr(sys, "platform", "win32")
    assert worker_creation_flags() == 0x08000000
    monkeypatch.delattr(subprocess, "CREATE_NO_WINDOW", raising=False)
    assert worker_creation_flags() == 0


def test_kill_failure_marks_cleanup_uncertain_and_preserves_cancel():
    async def test():
        proc = Proc(stall=True)

        def fail_kill():
            raise PermissionError("synthetic kill failure")

        proc.kill = fail_kill
        spawn, calls = factory(proc)
        inv = new_inv(spawn=spawn)
        await inv.prewarm()
        task = asyncio.create_task(inv.run(req(1)))
        while not proc.frames:
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert inv.closed and inv.quarantined and inv.cleanup_uncertain
        with pytest.raises(w.SpeechError):
            await inv.run(req(2))
        assert len(calls) == 1

    asyncio.run(test())


def test_kill_failure_preserves_original_worker_failure():
    async def test():
        proc = Proc(wrong=True)

        def fail_kill():
            raise PermissionError("synthetic kill failure")

        proc.kill = fail_kill
        spawn, calls = factory(proc)
        inv = new_inv(spawn=spawn)
        with pytest.raises(w.SpeechError) as error:
            await inv.run(req(1))
        assert error.value.kind == "worker_failure"
        assert inv.closed and inv.quarantined and inv.cleanup_uncertain
        assert len(calls) == 1

    asyncio.run(test())


def test_session_close_cannot_overtake_admitted_synthesis(config):
    from test_aligned_speech import PINS, bundle

    async def test():
        proc = Proc()

        class BundlingStdin(Stdin):
            def write(self, data):
                frame = json.loads(data)
                if frame["op"] == "close":
                    super().write(data)
                    return
                self.proc.frames.append(frame)
                request = frame["request"]
                raw = bundle(config, w.SpeechRequest(request["request_id"], request["text"]))
                self.proc.stdout.q.put_nowait(raw + b"\n")

        proc.stdin = BundlingStdin(proc)
        spawn, calls = factory(proc)
        inv = new_inv(spawn=spawn)
        session = w.WarmSpeechSession(bundles=config, pins=PINS, invocation=inv)
        # Delay invocation entry to exercise already-reserved bundle provider.
        entered = asyncio.Event()
        release = asyncio.Event()
        original = inv.run

        async def delayed(request):
            entered.set()
            await release.wait()
            return await original(request)

        inv.run = delayed
        task = asyncio.create_task(session.synthesize(req(1)))
        await entered.wait()
        assert not inv.active and session._active
        with pytest.raises(w.SpeechError) as error:
            await session.aclose()
        assert error.value.kind == "busy" and not inv.closed
        release.set()
        result = await task
        assert result.request_id == req(1).request_id and result.samples == 768
        # The root is still usable for another request; no early retirement.
        second = await session.synthesize(req(2))
        assert second.request_id == req(2).request_id
        assert len(calls) == 1 and [f["op"] for f in proc.frames] == ["synthesize", "synthesize"]
        await session.aclose()
        assert proc.frames[-1] == {"op": "close"} and inv.closed

    asyncio.run(test())


def test_session_closing_reservation_refuses_new_synthesis(config):
    async def test():
        proc = Proc()
        spawn, calls = factory(proc)
        inv = new_inv(spawn=spawn)
        pins = w.VoicePins("test-voice", (("variant", WORKER_SHA),), ((1, "a", "phoneme"),))
        session = w.WarmSpeechSession(bundles=config, pins=pins, invocation=inv)
        entered = asyncio.Event()
        release = asyncio.Event()
        original = inv.aclose

        async def delayed_close():
            entered.set()
            await release.wait()
            await original()

        inv.aclose = delayed_close
        task = asyncio.create_task(session.aclose())
        await entered.wait()
        with pytest.raises(w.SpeechError) as error:
            await session.synthesize(req(1))
        assert error.value.kind == "busy" and not calls
        release.set()
        await task
        with pytest.raises(w.SpeechError) as error:
            await session.synthesize(req(2))
        assert error.value.kind == "quarantined" and not calls

    asyncio.run(test())
