"""CPU-only contract tests for Issue #39: history shape, bounds, cadence, and empty output."""

from __future__ import annotations

import ast
import asyncio
import logging
import warnings
from pathlib import Path
from typing import Any

import pytest

from deskbuddy import legacy_history
from deskbuddy.legacy_worker import WorkerBusyError
from deskbuddy.settings import Settings
from tests.support.fakes import CallRecorder, FakeNLIClassifier, FakeOpenAISDK, nli_routes
from tests.support.legacy_runtime import (
    BOT_CORTEX_PATH,
    assert_no_new_heavy_imports,
    install_heavy_import_guard,
    load_botcortex_runtime,
)


def _extract_history_nonlocal_seed() -> list[dict[str, str]]:
    tree = ast.parse(BOT_CORTEX_PATH.read_text(encoding="utf-8"), filename=str(BOT_CORTEX_PATH))
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "history_nonlocal"
        ):
            value = ast.literal_eval(node.value)
            assert isinstance(value, list)
            return value
    raise AssertionError("history_nonlocal seed not found in BotCortex.py")


def _make_settings(
    tmp_path: Path,
    *,
    max_history_messages: int = 20,
    max_history_chars: int = 8000,
    history_checkpoint_turns: int = 10,
) -> Settings:
    return Settings(
        data_dir=tmp_path,
        cache_dir=tmp_path / "cache",
        max_history_messages=max_history_messages,
        max_history_chars=max_history_chars,
        history_checkpoint_turns=history_checkpoint_turns,
    )


# ---------------------------------------------------------------------------
# A. Pure legacy_history unit contracts
# ---------------------------------------------------------------------------


def test_history_nonlocal_seed_in_botcortex_strictly_alternates_after_system() -> None:
    seed = _extract_history_nonlocal_seed()
    assert seed[0]["role"] == "system"
    conversation = seed[1:]
    assert conversation[0]["role"] == "user"
    assert conversation[-1]["role"] == "assistant"
    assert len(conversation) % 2 == 0
    for prev, curr in zip(conversation, conversation[1:]):
        assert prev["role"] != curr["role"], f"consecutive {curr['role']} entries in seed"
        assert isinstance(curr["content"], str) and curr["content"].strip()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("hello", "hello"),
        ("  padded  \n", "padded"),
        ("", None),
        ("   \t\n", None),
        (None, None),
        (123, None),
    ],
)
def test_normalize_text(raw: object, expected: str | None) -> None:
    assert legacy_history.normalize_text(raw) == expected


def test_normalize_openai_messages_handles_empty_malformed_and_system_pinning() -> None:
    assert legacy_history.normalize_openai_messages([]) == ()
    normalized = legacy_history.normalize_openai_messages(
        [
            "not-a-dict",
            {"role": "tool", "content": "ignored"},
            {"role": "user", "content": "   "},
            {"role": "system", "content": "first system"},
            {"role": "system", "content": "second system ignored"},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
        ]
    )
    assert [(entry.role, entry.content) for entry in normalized] == [
        ("system", "first system"),
        ("user", "Hi"),
        ("assistant", "Hello"),
    ]


def test_bound_history_enforces_message_and_char_caps_dropping_pairs() -> None:
    system = legacy_history.HistoryEntry("system", "Persona")
    entries = (system,)
    for idx in range(6):
        entries = legacy_history.append_turn(
            entries,
            f"user message {idx}",
            f"assistant reply {idx}",
            max_messages=6,
            max_chars=10_000,
        )
    assert entries[0] == system
    non_system = entries[1:]
    assert len(non_system) == 6
    assert non_system[0].role == "user"
    assert non_system[0].content == "user message 3"
    assert non_system[-1].role == "assistant"
    assert non_system[-1].content == "assistant reply 5"

    # Character budget forces further pair eviction while keeping the pinned system entry.
    char_bounded = legacy_history.bound_history(entries, max_messages=20, max_chars=40)
    assert char_bounded[0] == system
    assert char_bounded[1].role == "user"
    assert sum(len(entry.content) for entry in char_bounded[1:]) <= 40

    # A single oversized newest pair is preserved intact rather than silently dropped.
    huge = legacy_history.append_turn(
        entries,
        "U" * 80,
        "A" * 80,
        max_messages=6,
        max_chars=20,
    )
    assert [(e.role, len(e.content)) for e in huge[1:]] == [("user", 80), ("assistant", 80)]


@pytest.mark.parametrize(
    ("decoded", "prompts", "names", "expected"),
    [
        ("", (), (), ""),
        ("   \n\t  ", (), (), ""),
        ("PROMPT_TEXT", ("PROMPT_TEXT",), (), ""),
        ("PROMPT_TEXT\nYou: hi there\nSecond line", ("PROMPT_TEXT",), (), "hi there"),
        ("Cooper: Hello friend!", (), (), "Hello friend!"),
        ("Alex: Nice to meet you", (), ("Alex",), "Nice to meet you"),
        ("A: short speaker label", (), ("A",), "short speaker label"),
        ("Time: 3pm", (), (), "Time: 3pm"),
        ("\n\n  Reply after blank lines  ", (), (), "Reply after blank lines"),
        (None, (), (), ""),
    ],
)
def test_clean_large_decoded_output(
    decoded: object,
    prompts: tuple[str, ...],
    names: tuple[str, ...],
    expected: str,
) -> None:
    assert legacy_history.clean_large_decoded_output(decoded, prompts, names) == expected


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ({"choices": [{"message": {"content": "  Hi there!  "}}]}, "Hi there!"),
        ({"choices": [{"message": {"content": "   "}}]}, ""),
        ({"choices": [{"message": {"content": None}}]}, ""),
        ({"choices": [{"message": {}}]}, ""),
        ({"choices": []}, ""),
        ({"choices": "not-a-list"}, ""),
        ({}, ""),
        (None, ""),
    ],
)
def test_extract_openai_chat_content(response: object, expected: str) -> None:
    assert legacy_history.extract_openai_chat_content(response) == expected


def test_clean_cloud_reply_strips_legacy_markers_safely() -> None:
    assert legacy_history.clean_cloud_reply("Response: Hello there!") == "Hello there!"
    assert legacy_history.clean_cloud_reply("Cooper: Hi buddy!") == "Hi buddy!"
    assert legacy_history.clean_cloud_reply("User: hi Cooper: real reply") == "real reply"
    assert legacy_history.clean_cloud_reply("Cooper:   ") == ""
    assert legacy_history.clean_cloud_reply("Response: Cooper:") == ""
    literal = "Keep this literal User: token and Response: value"
    assert legacy_history.clean_cloud_reply(literal) == literal
    assert legacy_history.clean_cloud_reply("Cooper: " + literal) == literal
    assert (
        legacy_history.clean_cloud_reply("Cooper: User: is a field name") == "User: is a field name"
    )
    assert legacy_history.clean_cloud_reply("Response: Cooper: Hello there!") == "Hello there!"
    assert legacy_history.clean_cloud_reply("Cooper: Response:") == ""
    assert legacy_history.clean_cloud_reply("   ") == ""
    assert legacy_history.clean_cloud_reply(None) == ""


# ---------------------------------------------------------------------------
# B. Route history shape, bounds, clarification, rewording, and isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("route", ["talk_history", "talk_medium_with_history"])
def test_local_routes_record_clean_bounded_pairs_without_persona_wrappers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    loaded_before = install_heavy_import_guard(monkeypatch)
    settings = _make_settings(tmp_path, max_history_messages=6, max_history_chars=500)
    recorder = CallRecorder()
    nli = FakeNLIClassifier(recorder, routes=nli_routes())
    ns, _ = load_botcortex_runtime(
        settings=settings,
        recorder=recorder,
        local_only_mode=True,
        nli_classifier=nli,
        is_question=False,
    )
    ns["after_first"] = True
    ns["after_second"] = True

    try:
        for idx in range(12):
            reply = asyncio.run(ns[route](f"User turn {idx}"))
            assert reply == "LOCAL_MODEL_REPLY"
            assert len(ns["history"]) <= 6
            assert all("Cooper's Persona:" not in line for line in ns["history"])
            assert all("<START >" not in line for line in ns["history"])
            parsed = legacy_history.normalize_legacy_lines(ns["history"])
            assert [e.role for e in parsed[::2]] == ["user"] * (len(parsed) // 2)
            assert [e.role for e in parsed[1::2]] == ["assistant"] * (len(parsed) // 2)
        assert ns["history"][-2:] == ["Human: User turn 11", "Cooper: LOCAL_MODEL_REPLY"]
    finally:
        ns["shutdown_workers"]()
    assert_no_new_heavy_imports(loaded_before)


def test_cloud_route_handles_empty_history_rewording_and_clarification_without_wrappers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded_before = install_heavy_import_guard(monkeypatch)
    settings = _make_settings(tmp_path, max_history_messages=6, max_history_chars=500)
    recorder = CallRecorder()

    def chat_reply(kwargs: dict[str, Any]) -> str:
        messages = kwargs.get("messages", [])
        if any("Ask a followup question" in str(m) for m in messages):
            return "Which Zelda game?"
        if any("Please reword" in str(m) for m in messages):
            return "Response: Link is super brave!"
        return "Cooper: Sounds awesome!"

    openai_sdk = FakeOpenAISDK(recorder, chat_reply=chat_reply, completion_reply="False")
    nli = FakeNLIClassifier(recorder, routes=nli_routes())
    ns, _ = load_botcortex_runtime(
        settings=settings,
        recorder=recorder,
        local_only_mode=False,
        nli_classifier=nli,
        openai_sdk=openai_sdk,
        is_question=False,
    )
    ns["history_nonlocal"] = []

    try:
        # Normal turn starting from empty history_nonlocal (no IndexError).
        reply1 = asyncio.run(ns["talk_medium_API_with_history"]("Hello there"))
        assert reply1 == "Sounds awesome!"
        assert ns["history_nonlocal"][0]["role"] == "system"
        assert ns["history_nonlocal"][1:] == [
            {"role": "user", "content": "Hello there"},
            {"role": "assistant", "content": "Sounds awesome!"},
        ]

        # Clarification turn commits raw user text and clean question without wrapper prompt.
        nli.routes = nli_routes(follow_up=True)
        reply2 = asyncio.run(ns["talk_medium_API_with_history"]("I played a game"))
        assert reply2 == "Which Zelda game?"

        # Rewording turn commits raw user text and clean answer without reword wrapper.
        nli.routes = nli_routes(follow_up=False)
        ns["helpers"].is_question = lambda _text: _async_val(True)
        ns["helpers"].is_personal = lambda _text: _async_val(False)
        ns["query_memory"] = lambda _text: _async_val(("Link is brave.", True))
        reply3 = asyncio.run(ns["talk_medium_API_with_history"]("Who is Link?"))
        assert reply3 == "Link is super brave!"

        # Check alternation, system pinning, and absence of wrapper prompts.
        assert ns["history_nonlocal"][0]["role"] == "system"
        non_sys = ns["history_nonlocal"][1:]
        assert non_sys == [
            {"role": "user", "content": "Hello there"},
            {"role": "assistant", "content": "Sounds awesome!"},
            {"role": "user", "content": "I played a game"},
            {"role": "assistant", "content": "Which Zelda game?"},
            {"role": "user", "content": "Who is Link?"},
            {"role": "assistant", "content": "Link is super brave!"},
        ]
        assert all("Ask a followup" not in m["content"] for m in non_sys)
        assert all("Please reword" not in m["content"] for m in non_sys)
        # The reword few-shot prompt must itself alternate roles after its
        # instruction-bearing system message.
        reword_messages = recorder.for_target("openai.ChatCompletion.create")[-1].kwargs["messages"]
        assert reword_messages[0]["role"] == "system"
        assert [m["role"] for m in reword_messages[1:-1]] == ["user", "assistant"] * 3
        assert reword_messages[-1]["role"] == "user"
    finally:
        ns["shutdown_workers"]()
    assert_no_new_heavy_imports(loaded_before)


@pytest.mark.parametrize("message_cap", [2, 20])
def test_first_cloud_request_with_actual_seed_contains_bounded_complete_pairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, message_cap: int
) -> None:
    loaded_before = install_heavy_import_guard(monkeypatch)
    settings = _make_settings(tmp_path, max_history_messages=message_cap)
    recorder = CallRecorder()
    openai_sdk = FakeOpenAISDK(
        recorder, chat_reply="Cooper: Actual reply", completion_reply="False"
    )
    ns, _ = load_botcortex_runtime(
        settings=settings,
        recorder=recorder,
        local_only_mode=False,
        nli_classifier=FakeNLIClassifier(recorder, routes=nli_routes()),
        openai_sdk=openai_sdk,
        is_question=False,
    )
    ns["history_nonlocal"] = _extract_history_nonlocal_seed()
    try:
        assert asyncio.run(ns["talk_medium_API_with_history"]("Fresh prompt")) == "Actual reply"
        calls = recorder.for_target("openai.ChatCompletion.create")
        messages = calls[-1].kwargs["messages"]
        assert messages[0]["role"] == "system"
        previous_messages = messages[1:-1]
        assert len(previous_messages) <= message_cap
        assert len(previous_messages) % 2 == 0
        assert [m["role"] for m in previous_messages] == ["user", "assistant"] * (
            len(previous_messages) // 2
        )
        assert messages[-1]["role"] == "user"
        assert "Fresh prompt" in messages[-1]["content"]
        history = ns["history_nonlocal"][1:]
        assert len(history) <= message_cap
        assert [m["role"] for m in history] == ["user", "assistant"] * (len(history) // 2)
        assert history[-2]["content"] == "Fresh prompt"
    finally:
        ns["shutdown_workers"]()
    assert_no_new_heavy_imports(loaded_before)


def test_first_cloud_followup_request_uses_bounded_committed_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _make_settings(tmp_path, max_history_messages=2)
    recorder = CallRecorder()
    ns, _ = load_botcortex_runtime(
        settings=settings,
        recorder=recorder,
        local_only_mode=False,
        openai_sdk=FakeOpenAISDK(recorder, chat_reply="Which arcade game?"),
    )
    seed = _extract_history_nonlocal_seed()
    ns["history_nonlocal"] = [dict(message) for message in seed]
    try:
        assert (
            asyncio.run(ns["get_follow_up_question"]("An arcade game", seed))
            == "Which arcade game?"
        )
        messages = recorder.for_target("openai.ChatCompletion.create")[-1].kwargs["messages"]
        assert [message["role"] for message in messages] == ["system", "user", "assistant", "user"]
        assert messages[1:3] == seed[-2:]
        assert ns["history_nonlocal"] == seed  # default follow-up remains noncommitting
    finally:
        ns["shutdown_workers"]()


def test_history_normalization_omits_unmatched_cloud_entries() -> None:
    history = legacy_history.normalize_openai_messages(
        [
            {"role": "assistant", "content": "orphan response"},
            {"role": "user", "content": "old orphan prompt"},
            {"role": "user", "content": "paired prompt"},
            {"role": "assistant", "content": "paired response"},
            {"role": "assistant", "content": "another orphan"},
            {"role": "user", "content": "dangling prompt"},
        ]
    )
    assert [(entry.role, entry.content) for entry in history] == [
        ("user", "paired prompt"),
        ("assistant", "paired response"),
    ]


def test_talk_history_cloud_clarification_does_not_mutate_history_nonlocal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded_before = install_heavy_import_guard(monkeypatch)
    settings = _make_settings(tmp_path)
    recorder = CallRecorder()
    openai_sdk = FakeOpenAISDK(recorder, chat_reply="Which app?", completion_reply="False")
    nli = FakeNLIClassifier(recorder, routes=nli_routes(follow_up=True))
    ns, _ = load_botcortex_runtime(
        settings=settings,
        recorder=recorder,
        local_only_mode=False,
        nli_classifier=nli,
        openai_sdk=openai_sdk,
    )
    nonlocal_before = [dict(m) for m in ns["history_nonlocal"]]
    try:
        reply = asyncio.run(ns["talk_history"]("It crashed"))
        assert reply == "Which app?"
        assert ns["history_nonlocal"] == nonlocal_before
        assert ns["history"][-2:] == ["Human: It crashed", "Cooper: Which app?"]
        assert ns["count_index"] == 1
    finally:
        ns["shutdown_workers"]()
    assert_no_new_heavy_imports(loaded_before)


# ---------------------------------------------------------------------------
# C. Checkpoint cadence and failure policy across all stateful routes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("route", "local_only"),
    [
        ("talk_history", True),
        ("talk_medium_with_history", True),
        ("talk_medium_API_with_history", False),
    ],
)
def test_checkpoint_cadence_and_cloud_verbatim_only_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    local_only: bool,
) -> None:
    loaded_before = install_heavy_import_guard(monkeypatch)
    settings = _make_settings(
        tmp_path,
        max_history_messages=20,
        max_history_chars=8000,
        history_checkpoint_turns=10,
    )
    recorder = CallRecorder()
    nli = FakeNLIClassifier(recorder, routes=nli_routes())
    openai_sdk = FakeOpenAISDK(recorder, chat_reply="Cloud reply", completion_reply="False")
    ns, _ = load_botcortex_runtime(
        settings=settings,
        recorder=recorder,
        local_only_mode=local_only,
        nli_classifier=nli,
        openai_sdk=openai_sdk,
        is_question=False,
    )
    ns["after_first"] = True
    summary_path = tmp_path / "history_summary.txt"
    verbatim_path = tmp_path / "history_verbatim.txt"

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("error", RuntimeWarning)
            for turn in range(1, 10):
                reply = asyncio.run(ns[route](f"Turn {turn}"))
                assert reply
                assert ns["count_index"] == turn
                assert not verbatim_path.exists()
                assert not summary_path.exists()

            # Turn 10 hits the checkpoint and resets count_index to 0.
            reply = asyncio.run(ns[route]("Turn 10"))
            assert reply
            assert ns["count_index"] == 0
            assert verbatim_path.exists()
            assert "Human: Turn 10" in verbatim_path.read_text(encoding="utf-8")
            if local_only:
                assert summary_path.exists()
                assert summary_path.read_text(encoding="utf-8").strip()
            else:
                # Cloud mode skips empty summary appends (no extra paid OpenAI summary call).
                assert not summary_path.exists()
        assert caught == []
    finally:
        ns["shutdown_workers"]()
    assert_no_new_heavy_imports(loaded_before)


def test_non_cancel_export_error_logs_warning_preserves_files_and_returns_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    loaded_before = install_heavy_import_guard(monkeypatch)
    settings = _make_settings(tmp_path, history_checkpoint_turns=10)
    summary_path = tmp_path / "history_summary.txt"
    verbatim_path = tmp_path / "history_verbatim.txt"
    summary_path.write_text("prior-summary", encoding="utf-8")
    verbatim_path.write_text("prior-verbatim", encoding="utf-8")
    recorder = CallRecorder()
    nli = FakeNLIClassifier(recorder, routes=nli_routes())
    ns, _ = load_botcortex_runtime(
        settings=settings,
        recorder=recorder,
        local_only_mode=True,
        nli_classifier=nli,
        is_question=False,
    )
    ns["count_index"] = 9
    ns["after_first"] = True

    async def fail_export(_summary: str | None, _verbatim: str) -> None:
        raise WorkerBusyError("disk worker busy")

    monkeypatch.setitem(ns, "save_history_export", fail_export)
    try:
        with caplog.at_level(logging.WARNING, logger="BotCortex"):
            reply = asyncio.run(ns["talk_history"]("Checkpoint turn with error"))
        assert reply == "LOCAL_MODEL_REPLY"
        assert ns["count_index"] == 0
        assert ns["history"][-2:] == [
            "Human: Checkpoint turn with error",
            "Cooper: LOCAL_MODEL_REPLY",
        ]
        assert summary_path.read_text(encoding="utf-8") == "prior-summary"
        assert verbatim_path.read_text(encoding="utf-8") == "prior-verbatim"
        assert any("History export failed" in rec.message for rec in caplog.records)
    finally:
        ns["shutdown_workers"]()
    assert_no_new_heavy_imports(loaded_before)


@pytest.mark.parametrize("prior_summary", [None, b"prior\r\nsummary|\r\n"])
def test_checkpoint_second_replace_failure_preserves_both_prior_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    prior_summary: bytes | None,
) -> None:
    loaded_before = install_heavy_import_guard(monkeypatch)
    settings = _make_settings(tmp_path, history_checkpoint_turns=10)
    summary_path = tmp_path / "history_summary.txt"
    verbatim_path = tmp_path / "history_verbatim.txt"
    if prior_summary is not None:
        summary_path.write_bytes(prior_summary)
    verbatim_path.write_bytes(b"prior-verbatim\r\n")
    recorder = CallRecorder()
    ns, _ = load_botcortex_runtime(
        settings=settings,
        recorder=recorder,
        local_only_mode=True,
        nli_classifier=FakeNLIClassifier(recorder, routes=nli_routes()),
        is_question=False,
    )
    ns["count_index"] = 9
    ns["after_first"] = True
    real_replace = ns["os"].replace
    attempts = []

    def fail_second_publication(source: Any, destination: Any) -> None:
        path = Path(destination)
        attempts.append(path.name)
        if path == verbatim_path:
            assert summary_path.exists(), "summary publication must have happened"
            assert summary_path.read_bytes() != prior_summary
            raise OSError("simulated second destination failure")
        real_replace(source, destination)

    monkeypatch.setattr(ns["os"], "replace", fail_second_publication)
    try:
        with caplog.at_level(logging.WARNING, logger="BotCortex"):
            assert asyncio.run(ns["talk_history"]("Fault checkpoint")) == "LOCAL_MODEL_REPLY"
        assert attempts[:2] == ["history_summary.txt", "history_verbatim.txt"]
        assert ns["count_index"] == 0
        assert ns["history"][-2:] == ["Human: Fault checkpoint", "Cooper: LOCAL_MODEL_REPLY"]
        assert verbatim_path.read_bytes() == b"prior-verbatim\r\n"
        if prior_summary is None:
            assert not summary_path.exists()
        else:
            assert summary_path.read_bytes() == prior_summary
        assert any("History export failed" in rec.message for rec in caplog.records)
        assert not list(tmp_path.glob(".history*"))
    finally:
        ns["shutdown_workers"]()
    assert_no_new_heavy_imports(loaded_before)


def test_second_filesystem_failure_retains_exact_summary_recovery_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    settings = _make_settings(tmp_path, history_checkpoint_turns=10)
    summary_path = tmp_path / "history_summary.txt"
    verbatim_path = tmp_path / "history_verbatim.txt"
    prior = b"summary before\r\n"
    summary_path.write_bytes(prior)
    verbatim_path.write_bytes(b"verbatim before\r\n")
    recorder = CallRecorder()
    ns, _ = load_botcortex_runtime(
        settings=settings,
        recorder=recorder,
        local_only_mode=True,
        nli_classifier=FakeNLIClassifier(recorder, routes=nli_routes()),
        is_question=False,
    )
    ns["count_index"] = 9
    ns["after_first"] = True
    real_replace = ns["os"].replace

    def fail_publication_and_recovery(source: Any, destination: Any) -> None:
        if Path(destination) == verbatim_path or Path(source).suffix == ".rollback":
            raise OSError("simulated filesystem publication/restore failure")
        real_replace(source, destination)

    monkeypatch.setattr(ns["os"], "replace", fail_publication_and_recovery)
    try:
        with caplog.at_level(logging.WARNING, logger="BotCortex"):
            assert asyncio.run(ns["talk_history"]("Valid checkpoint reply")) == "LOCAL_MODEL_REPLY"
        assert ns["count_index"] == 0
        assert verbatim_path.read_bytes() == b"verbatim before\r\n"
        retained_backups = list(tmp_path.glob(".history_summary.txt.*.rollback"))
        assert len(retained_backups) == 1
        assert retained_backups[0].read_bytes() == prior
        assert any("History summary rollback failed" in r.message for r in caplog.records)
        assert ns["history"][-2:] == ["Human: Valid checkpoint reply", "Cooper: LOCAL_MODEL_REPLY"]
    finally:
        ns["shutdown_workers"]()


@pytest.mark.parametrize("route", ["talk_history", "talk_medium_with_history"])
@pytest.mark.parametrize("early_stop", ["clarification", "qa"])
def test_local_early_stop_checkpoint_exports_summary_on_both_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str, early_stop: str
) -> None:
    loaded_before = install_heavy_import_guard(monkeypatch)
    settings = _make_settings(tmp_path, history_checkpoint_turns=10)
    recorder = CallRecorder()
    nli = FakeNLIClassifier(recorder, routes=nli_routes(follow_up=early_stop == "clarification"))
    ns, _ = load_botcortex_runtime(
        settings=settings,
        recorder=recorder,
        local_only_mode=True,
        nli_classifier=nli,
        is_question=early_stop == "qa",
    )
    ns["after_first"] = True
    ns["count_index"] = 8
    if early_stop == "qa":
        ns["helpers"].is_question = lambda _text: _async_val(True)
        ns["helpers"].is_personal = lambda _text: _async_val(False)
        ns["query_memory"] = lambda _text: _async_val(("A factual answer.", True))
    # Deterministic summarizer records the actual prospective history. The real
    # classifier and early-stop route must call it only when the cadence fires.
    summary_calls = []

    async def record_summary(text: str, history_snapshot: Any = None) -> str:
        summary_calls.append((text, tuple(history_snapshot)))
        return "checkpoint summary"

    monkeypatch.setitem(ns, "generate_summary", record_summary)
    try:
        reply = asyncio.run(ns[route]("Early stop 9"))
        assert reply and reply != "LOCAL_MODEL_REPLY"
        assert ns["count_index"] == 9
        assert summary_calls == []
        reply = asyncio.run(ns[route]("Early stop 10"))
        assert reply and reply != "LOCAL_MODEL_REPLY"
        assert ns["count_index"] == 0
        assert len(summary_calls) == 1
        assert summary_calls[0][1] == tuple(ns["history"])
        assert summary_calls[0][1][-2:] == ("Human: Early stop 10", f"Cooper: {reply}")
        assert (tmp_path / "history_summary.txt").read_text() == "checkpoint summary"
        assert "Human: Early stop 10" in (tmp_path / "history_verbatim.txt").read_text()
    finally:
        ns["shutdown_workers"]()
    assert_no_new_heavy_imports(loaded_before)


def test_summary_failure_allows_reply_and_skips_blank_summary_file_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded_before = install_heavy_import_guard(monkeypatch)
    settings = _make_settings(tmp_path, history_checkpoint_turns=10)
    recorder = CallRecorder()
    nli = FakeNLIClassifier(recorder, routes=nli_routes())
    ns, _ = load_botcortex_runtime(
        settings=settings,
        recorder=recorder,
        local_only_mode=True,
        nli_classifier=nli,
        is_question=False,
    )
    ns["after_first"] = True
    ns["count_index"] = 9

    def boom(*_args: Any, **_kwargs: Any) -> str:
        raise RuntimeError("summary model failed")

    monkeypatch.setitem(ns, "_generate_summary_sync", boom)
    try:
        reply = asyncio.run(ns["talk_history"]("Still reply please"))
        assert reply == "LOCAL_MODEL_REPLY"
        assert (tmp_path / "history_verbatim.txt").exists()
        assert not (tmp_path / "history_summary.txt").exists()
        assert ns["count_index"] == 0
    finally:
        ns["shutdown_workers"]()
    assert_no_new_heavy_imports(loaded_before)


def test_large_warmup_does_not_pollute_history_or_increment_count_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded_before = install_heavy_import_guard(monkeypatch)
    settings = _make_settings(tmp_path)
    recorder = CallRecorder()
    nli = FakeNLIClassifier(recorder, routes=nli_routes())
    ns, _ = load_botcortex_runtime(
        settings=settings,
        recorder=recorder,
        local_only_mode=True,
        nli_classifier=nli,
        is_question=False,
    )
    history_before = list(ns["history"])
    try:
        reply = asyncio.run(ns["talk_history"]("Warmup script", is_warmup=True))
        assert reply == "LOCAL_MODEL_REPLY"
        assert ns["history"] == history_before
        assert ns["count_index"] == 0
        assert ns["after_first"] is True
    finally:
        ns["shutdown_workers"]()
    assert_no_new_heavy_imports(loaded_before)


# ---------------------------------------------------------------------------
# D. Empty, malformed, and failed generation recovery
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("failure_mode", ["empty_ids", "whitespace", "exception"])
def test_large_empty_or_failed_generation_leaves_state_clean_and_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_mode: str
) -> None:
    loaded_before = install_heavy_import_guard(monkeypatch)
    settings = _make_settings(tmp_path)
    recorder = CallRecorder()
    nli = FakeNLIClassifier(recorder, routes=nli_routes())
    ns, _ = load_botcortex_runtime(
        settings=settings,
        recorder=recorder,
        local_only_mode=True,
        nli_classifier=nli,
        is_question=False,
    )
    history_before = list(ns["history"])
    orig_generate = ns["model"].generate
    orig_decode = ns["tokenizer"].decode

    try:
        if failure_mode == "empty_ids":
            ns["model"].generate = lambda *_a, **_kw: []
        elif failure_mode == "whitespace":
            ns["tokenizer"].decode = lambda *_a, **_kw: "   \n  "
        else:

            def fail_gen(*_a: Any, **_kw: Any) -> Any:
                raise RuntimeError("boom")

            ns["model"].generate = fail_gen

        first = asyncio.run(ns["talk_history"]("Bad turn"))
        assert first == ""
        assert ns["history"] == history_before
        assert ns["after_first"] is False
        assert ns["after_second"] is False
        assert ns["count_index"] == 0

        # Restore working model/tokenizer; next valid turn succeeds cleanly.
        ns["model"].generate = orig_generate
        ns["tokenizer"].decode = orig_decode
        second = asyncio.run(ns["talk_history"]("Good turn"))
        assert second == "LOCAL_MODEL_REPLY"
        assert ns["history"][-2:] == ["Human: Good turn", "Cooper: LOCAL_MODEL_REPLY"]
        assert ns["count_index"] == 1
        assert ns["after_first"] is True
    finally:
        ns["shutdown_workers"]()
    assert_no_new_heavy_imports(loaded_before)


@pytest.mark.parametrize(
    "failure_mode", ["empty_choices", "none_content", "whitespace", "speaker_marker", "exception"]
)
def test_cloud_empty_or_failed_generation_leaves_state_clean_and_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_mode: str
) -> None:
    loaded_before = install_heavy_import_guard(monkeypatch)
    settings = _make_settings(tmp_path)
    recorder = CallRecorder()
    state = {"fail": True}

    def raw_create(**_kwargs: Any) -> dict[str, Any]:
        if state["fail"]:
            if failure_mode == "empty_choices":
                return {"choices": []}
            if failure_mode == "none_content":
                return {"choices": [{"message": {"content": None}}]}
            if failure_mode == "whitespace":
                return {"choices": [{"message": {"content": "   "}}]}
            if failure_mode == "speaker_marker":
                return {"choices": [{"message": {"content": "Cooper:"}}]}
            raise RuntimeError("api outage")
        return {"choices": [{"message": {"content": "Recovered cloud reply"}}]}

    openai_sdk = FakeOpenAISDK(recorder, completion_reply="False")
    openai_sdk.ChatCompletion.create = raw_create
    nli = FakeNLIClassifier(recorder, routes=nli_routes())
    ns, _ = load_botcortex_runtime(
        settings=settings,
        recorder=recorder,
        local_only_mode=False,
        nli_classifier=nli,
        openai_sdk=openai_sdk,
        is_question=False,
    )
    history_before = [dict(m) for m in ns["history_nonlocal"]]
    try:
        assert asyncio.run(ns["talk_medium_API_with_history"]("Bad cloud turn")) == ""
        assert ns["history_nonlocal"] == history_before
        assert ns["count_index"] == 0
        assert ns["after_first"] is False

        state["fail"] = False
        reply = asyncio.run(ns["talk_medium_API_with_history"]("Good cloud turn"))
        assert reply == "Recovered cloud reply"
        assert ns["history_nonlocal"][-2:] == [
            {"role": "user", "content": "Good cloud turn"},
            {"role": "assistant", "content": "Recovered cloud reply"},
        ]
        assert ns["count_index"] == 1
    finally:
        ns["shutdown_workers"]()
    assert_no_new_heavy_imports(loaded_before)


async def _async_val(value: Any) -> Any:
    return value
