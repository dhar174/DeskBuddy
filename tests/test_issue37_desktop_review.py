"""Regression coverage for cancellation and desktop conversation state."""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import pytest

from deskbuddy.legacy_worker import LegacyWorker, WorkerBusyError, WorkerClosedError
from tests.support.fakes import FakeNLIClassifier, FakeNLP, FakeOpenAISDK, nli_routes
from tests.support.legacy_runtime import load_botcortex_runtime
from tests.test_review_legacy_regressions import _vqa_runtime


@pytest.mark.parametrize("turn", ("find_names", "talk_history", "talk_medium_with_history"))
async def test_person_names_append_in_order_without_rebinding(turn: str) -> None:
    cortex, recorder = load_botcortex_runtime(is_question=False)
    cortex["nlp"] = FakeNLP(
        recorder,
        entities=[
            ("Alice", "PERSON"),
            ("Alice", "PERSON"),
            ("Earlier", "PERSON"),
            ("Bob", "PERSON"),
            ("Paris", "GPE"),
        ],
    )
    original = cortex["named_entities"]
    original.extend(["Earlier", "Other"])
    cortex["start_workers"]()
    try:
        result = await cortex[turn]("Alice and Bob")
        if turn == "find_names":
            assert result == ["Alice", "Alice", "Earlier", "Bob"]
        assert cortex["named_entities"] is original
        assert original == ["Earlier", "Other", "Alice", "Bob"]
    finally:
        cortex["shutdown_workers"]()


async def test_speculative_names_do_not_mutate_existing_state() -> None:
    cortex, recorder = load_botcortex_runtime(is_question=False)
    cortex["nlp"] = FakeNLP(recorder, entities=[("Alice", "PERSON"), ("Alice", "PERSON")])
    names = cortex["named_entities"]
    names.append("Earlier")
    cortex["start_workers"]()
    try:
        raw = await cortex["find_names"]("Alice", commit=False)
        assert raw == ["Alice", "Alice"]
        assert cortex["named_entities"] is names and names == ["Earlier"]
        _summary, staged, _topics = await cortex["get_list_of_list_of_strings"]("Alice")
        assert staged == ["Earlier", "Alice"]
        assert cortex["named_entities"] is names and names == ["Earlier"]
    finally:
        cortex["shutdown_workers"]()


@pytest.mark.parametrize("turn", ("talk_history", "talk_medium_with_history"))
async def test_turn_preserves_names_added_while_model_runs(turn: str) -> None:
    cortex, recorder = load_botcortex_runtime(is_question=False)
    cortex["nlp"] = FakeNLP(recorder, entities=[("Alice", "PERSON")])
    names = cortex["named_entities"]
    names.append("Earlier")
    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    model = cortex["model"]
    original_generate = model.generate

    def generate(*args: Any, **kwargs: Any) -> Any:
        loop.call_soon_threadsafe(entered.set)
        if not release.wait(5):
            raise TimeoutError("conversation model gate was not released")
        return original_generate(*args, **kwargs)

    model.generate = generate
    cortex["start_workers"]()
    task = asyncio.create_task(cortex[turn]("Hello"))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        names.append("While running")
        release.set()
        assert await asyncio.wait_for(task, 5)
        assert cortex["named_entities"] is names
        assert names == ["Earlier", "While running", "Alice"]
    finally:
        release.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        cortex["shutdown_workers"]()


async def test_blank_follow_up_does_not_commit_empty_exchange() -> None:
    sdk = FakeOpenAISDK(
        chat_reply=lambda kwargs: (
            ""
            if any("Ask a followup question" in str(message) for message in kwargs["messages"])
            else "Cooper: Good to hear."
        ),
        completion_reply="False",
    )
    cortex, _ = load_botcortex_runtime(
        local_only_mode=False,
        is_question=False,
        nli_classifier=FakeNLIClassifier(routes=nli_routes(follow_up=True)),
        openai_sdk=sdk,
    )
    history = cortex["history_nonlocal"]
    before = [dict(entry) for entry in history]
    cortex["start_workers"]()
    try:
        question = await cortex["get_follow_up_question"]("Hello", list(before))
        assert question == "" and history == before
        answer = await cortex["talk_medium_API_with_history"]("Hello")
        assert answer == "Good to hear."
        assert cortex["history_nonlocal"] is history
        assert history[0]["role"] == "system"
        assert history[1 : len(before)] == before[1:]
        assert len(history) == len(before) + 2
        assert history[-2] == {"role": "user", "content": "Hello"}
        assert history[-1] == {"role": "assistant", "content": answer}
    finally:
        cortex["shutdown_workers"]()


async def test_cancelled_vision_stops_before_loading_next_model_and_recovers() -> None:
    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    processor_calls: list[str] = []
    model_calls: list[str] = []
    namespace, _ = _vqa_runtime()
    original_processor = namespace["GitProcessor"].from_pretrained
    original_model = namespace["GitForCausalLM"].from_pretrained
    namespace["_legacy_workers"] = {}

    def processor(model_id: str) -> Any:
        processor_calls.append(model_id)
        if len(processor_calls) == 1:
            loop.call_soon_threadsafe(entered.set)
            if not release.wait(5):
                raise TimeoutError("vision loader gate was not released")
        return original_processor(model_id)

    def model(model_id: str) -> Any:
        model_calls.append(model_id)
        return original_model(model_id)

    namespace["GitProcessor"].from_pretrained = processor
    namespace["GitForCausalLM"].from_pretrained = model
    task = asyncio.create_task(namespace["answer_visual_question"]("What is shown?"))
    worker = None
    try:
        await asyncio.wait_for(entered.wait(), 5)
        worker = namespace["_legacy_workers"]["vision"]
        job = worker._active
        assert job is not None
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert job.stop is not None and job.stop.is_set()
        assert not worker._use_default_executor
        release.set()
        await asyncio.wait_for(asyncio.wrap_future(job.result), 5)
        assert namespace["visionQA_processor"] is None
        assert namespace["visionQA_model"] is None
        assert model_calls == []
        assert await namespace["answer_visual_question"]("What is shown?") == "I think it is a cat"
        assert len(processor_calls) == 2 and len(model_calls) == 1
    finally:
        release.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if worker is not None:
            worker.shutdown()


@pytest.mark.parametrize("stage", ("image", "processor", "model", "model-to", "generate"))
async def test_cancelled_vision_stops_between_blocking_stages(stage: str) -> None:
    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    calls: list[str] = []
    namespace, _ = _vqa_runtime()
    namespace["_legacy_workers"] = {}
    original_image = namespace["cv"].imread
    original_processor = namespace["GitProcessor"].from_pretrained
    original_model = namespace["GitForCausalLM"].from_pretrained

    def mark(name: str) -> None:
        calls.append(name)
        if stage == name:
            loop.call_soon_threadsafe(entered.set)
            if not release.wait(5):
                raise TimeoutError("vision stage gate was not released")

    def image(path: str) -> Any:
        mark("image")
        return original_image(path)

    def processor(model_id: str) -> Any:
        mark("processor")
        instance = original_processor(model_id)
        original_decode = instance.batch_decode

        def decode(*args: Any, **kwargs: Any) -> Any:
            mark("decode")
            return original_decode(*args, **kwargs)

        instance.batch_decode = decode
        return instance

    def model(model_id: str) -> Any:
        mark("model")
        instance = original_model(model_id)
        original_to = instance.to
        original_generate = instance.generate

        def to(*args: Any, **kwargs: Any) -> Any:
            mark("model-to")
            return original_to(*args, **kwargs)

        def generate(*args: Any, **kwargs: Any) -> Any:
            mark("generate")
            return original_generate(*args, **kwargs)

        instance.to = to
        instance.generate = generate
        return instance

    namespace["cv"].imread = image
    namespace["GitProcessor"].from_pretrained = processor
    namespace["GitForCausalLM"].from_pretrained = model
    task = asyncio.create_task(namespace["answer_visual_question"]("What is shown?"))
    worker = None
    try:
        await asyncio.wait_for(entered.wait(), 5)
        worker = namespace["_legacy_workers"]["vision"]
        job = worker._active
        assert job is not None
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert job.stop is not None and job.stop.is_set()
        release.set()
        await asyncio.wait_for(asyncio.wrap_future(job.result), 5)
        assert calls[-1] == stage
        if stage != "generate":
            assert namespace["visionQA_processor"] is None
            assert namespace["visionQA_model"] is None
        else:
            assert namespace["visionQA_processor"] is not None
            assert namespace["visionQA_model"] is not None
    finally:
        release.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if worker is not None:
            worker.shutdown()


async def test_cancelled_camera_warmup_releases_capture_without_reading() -> None:
    entered = asyncio.Event()
    released = threading.Event()
    loop = asyncio.get_running_loop()
    reads: list[bool] = []
    namespace, _ = _vqa_runtime(camera_source=0)
    namespace["_legacy_workers"] = {}

    class Camera:
        def read(self) -> tuple[bool, object]:
            reads.append(True)
            return True, object()

        def release(self) -> None:
            released.set()

    def open_camera(source: Any) -> Camera:
        loop.call_soon_threadsafe(entered.set)
        return Camera()

    namespace["cv"].VideoCapture = open_camera
    task = asyncio.create_task(namespace["answer_visual_question"]("What is shown?"))
    worker = None
    try:
        await asyncio.wait_for(entered.wait(), 5)
        worker = namespace["_legacy_workers"]["vision"]
        job = worker._active
        assert job is not None
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert job.stop is not None and job.stop.is_set()
        await asyncio.wait_for(asyncio.wrap_future(job.result), 5)
        assert released.is_set() and reads == []
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if worker is not None:
            worker.shutdown()


async def test_vision_shutdown_retains_ownership_until_blocked_loader_finishes() -> None:
    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    model_calls: list[str] = []
    namespace, _ = _vqa_runtime()
    namespace["_legacy_workers"] = {}
    original_processor = namespace["GitProcessor"].from_pretrained
    original_model = namespace["GitForCausalLM"].from_pretrained

    def processor(model_id: str) -> Any:
        if not entered.is_set():
            loop.call_soon_threadsafe(entered.set)
            if not release.wait(5):
                raise TimeoutError("vision loader gate was not released")
        return original_processor(model_id)

    def model(model_id: str) -> Any:
        model_calls.append(model_id)
        return original_model(model_id)

    namespace["GitProcessor"].from_pretrained = processor
    namespace["GitForCausalLM"].from_pretrained = model
    task = asyncio.create_task(namespace["answer_visual_question"]("What is shown?"))
    worker = None
    try:
        await asyncio.wait_for(entered.wait(), 5)
        worker = namespace["_legacy_workers"]["vision"]
        job = worker._active
        assert job is not None
        worker.shutdown()
        with pytest.raises(WorkerClosedError):
            await task
        assert job.stop is not None and job.stop.is_set() and worker.busy
        with pytest.raises(WorkerBusyError):
            await namespace["answer_visual_question"]("Conflicting request")
        release.set()
        await asyncio.wait_for(asyncio.wrap_future(job.result), 5)
        assert model_calls == []
        assert namespace["visionQA_processor"] is None
        assert namespace["visionQA_model"] is None
        assert await namespace["answer_visual_question"]("What is shown?") == "I think it is a cat"
        assert namespace["_legacy_workers"]["vision"] is not worker
        assert len(model_calls) == 1
    finally:
        release.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        for owner in namespace["_legacy_workers"].values():
            owner.shutdown()


async def test_asyncio_run_can_return_while_vision_dependency_is_blocked() -> None:
    entered = threading.Event()
    release = threading.Event()
    returned = threading.Event()
    errors: list[BaseException] = []
    namespace, _ = _vqa_runtime()
    original_processor = namespace["GitProcessor"].from_pretrained
    namespace["_legacy_workers"] = {}

    def processor(model_id: str) -> Any:
        entered.set()
        if not release.wait(5):
            raise TimeoutError("vision loader gate was not released")
        return original_processor(model_id)

    namespace["GitProcessor"].from_pretrained = processor

    async def exercise() -> None:
        task = asyncio.create_task(namespace["answer_visual_question"]("What is shown?"))
        assert await asyncio.to_thread(entered.wait, 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        namespace["_legacy_workers"]["vision"].shutdown()

    def run() -> None:
        try:
            asyncio.run(exercise())
        except BaseException as error:
            errors.append(error)
        finally:
            returned.set()

    thread = threading.Thread(target=run)
    thread.start()
    try:
        completed_before_release = await asyncio.to_thread(returned.wait, 2)
    finally:
        release.set()
        await asyncio.to_thread(thread.join, 5)
    assert completed_before_release
    assert not thread.is_alive() and not errors


async def test_failed_start_preserves_existing_and_foreign_workers() -> None:
    cortex, _ = load_botcortex_runtime()
    current = LegacyWorker("already-running")
    current.start()
    newly_started = LegacyWorker("newly-started", use_default_executor=True)
    foreign = LegacyWorker("foreign")
    entered = threading.Event()
    release = threading.Event()
    foreign_loop = asyncio.new_event_loop()
    thread = threading.Thread(target=foreign_loop.run_forever)
    thread.start()

    def work() -> str:
        entered.set()
        if not release.wait(5):
            raise TimeoutError("foreign worker gate was not released")
        return "finished"

    async def foreign_call() -> str:
        foreign.start()
        return await foreign.submit(work)

    operation = asyncio.run_coroutine_threadsafe(foreign_call(), foreign_loop)
    cortex["_legacy_workers"].clear()
    cortex["_legacy_workers"].update(
        {"desktop": current, "question-bank": newly_started, "vision": foreign}
    )
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        with pytest.raises(WorkerBusyError, match="vision"):
            cortex["start_workers"]()
        assert not cortex["_runtime_shutdown"]
        assert not current._closed
        assert newly_started._closed
        assert not foreign._closed and foreign.busy
        assert await current.submit(lambda: "still usable") == "still usable"
    finally:
        release.set()
        await asyncio.wait_for(asyncio.wrap_future(operation), 5)
        finished = threading.Event()

        def close_foreign() -> None:
            foreign.shutdown()
            foreign_loop.stop()
            finished.set()

        foreign_loop.call_soon_threadsafe(close_foreign)
        assert await asyncio.to_thread(finished.wait, 3)
        await asyncio.to_thread(thread.join, 3)
        foreign_loop.close()
        current.shutdown()


async def test_partial_worker_construction_rolls_back_new_owners_only() -> None:
    cortex, _ = load_botcortex_runtime()
    current = LegacyWorker("already-running")
    current.start()
    cortex["_legacy_workers"].clear()
    cortex["_legacy_workers"]["desktop"] = current
    cortex["_runtime_shutdown"] = True
    created: dict[str, LegacyWorker] = {}

    class FailingWorker(LegacyWorker):
        def start(self) -> None:
            super().start()
            raise RuntimeError("controlled vision startup failure")

    def create(name: str, *, use_default_executor: bool = False) -> LegacyWorker:
        kind = FailingWorker if name == "vision" else LegacyWorker
        result = kind(name, use_default_executor=use_default_executor)
        created[name] = result
        return result

    cortex["LegacyWorker"] = create
    try:
        with pytest.raises(RuntimeError, match="controlled vision startup failure"):
            cortex["start_workers"]()
        assert cortex["_runtime_shutdown"] is True
        assert cortex["_legacy_workers"] == {"desktop": current}
        assert not current._closed
        assert created.keys() == {"question-bank", "vision"}
        assert all(worker._closed for worker in created.values())
        assert await current.submit(lambda: "still usable") == "still usable"
    finally:
        current.shutdown()


async def test_shutdown_attempts_remaining_workers_after_foreign_failure() -> None:
    cortex, _ = load_botcortex_runtime()
    calls: list[str] = []

    class Owner:
        busy = False

        def __init__(self, name: str, *, fails: bool = False) -> None:
            self.name = name
            self.fails = fails

        def shutdown(self) -> None:
            calls.append(self.name)
            if self.fails:
                raise RuntimeError("foreign loop")

    cortex["_legacy_workers"].clear()
    cortex["_legacy_workers"].update(
        {"first": Owner("first"), "foreign": Owner("foreign", fails=True), "last": Owner("last")}
    )
    with pytest.raises(RuntimeError, match="foreign loop"):
        cortex["shutdown_workers"]()
    assert calls == ["first", "foreign", "last"]
    assert cortex["_runtime_shutdown"] is True
