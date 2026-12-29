"""Offline cloud accounting, with synthetic rates and no real service."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from test_chat_providers import FakeClient, FakeFactory, FakeStream, _chunk, _completion

from deskbuddy.cloud import LegacyCloudClient
from deskbuddy.conversation import create_conversation
from deskbuddy.core.types import ProviderError, TurnInput
from deskbuddy.providers.cloud_budget import BudgetPolicy, CloudBudget, Usage
from deskbuddy.settings import Settings, SettingsError

NOW = datetime(2026, 12, 29, tzinfo=timezone.utc)
NEXT = datetime(2027, 1, 1, tzinfo=timezone.utc)


def policy(**overrides):
    # Synthetic rate: 10 microdollars/input token, 20/output token.
    values = dict(
        model="returned-model",
        pricing_revision="synthetic-2026",
        expires_utc="2027-02-01T00:00:00+00:00",
        input_micros_per_million=10_000_000,
        output_micros_per_million=20_000_000,
        input_token_upper_bound=100,
        monthly_limit_micros=2000,
    )
    values.update(overrides)
    return BudgetPolicy(**values)


def ledger(tmp_path, *, existing=0, clock=lambda: NOW, **overrides):
    path = tmp_path / "openai-budget.sqlite3"
    CloudBudget.initialize(path, existing_month_spend_micros=existing, clock=clock)
    return CloudBudget(path, policy(**overrides), clock=clock)


def entries(path):
    with sqlite3.connect(path) as db:
        return db.execute(
            "SELECT started_month, settled_month, reserved, actual FROM attempts WHERE id!='opening'"
        ).fetchall()


def reserve(budget):
    return budget.reserve(model="returned-model", output_token_cap=10)


def test_reservations_are_atomic_across_instances(tmp_path):
    budget = ledger(tmp_path, existing=800)

    def attempt(_):
        other = CloudBudget(budget.path, budget.policy, clock=lambda: NOW)
        try:
            return reserve(other)
        except ProviderError as error:
            assert error.kind == "budget_exhausted"
            return None

    with ThreadPoolExecutor(max_workers=8) as threads:
        results = list(threads.map(attempt, range(16)))
    assert sum(result is not None for result in results) == 1
    assert entries(budget.path) == [("2026-12", None, 1200, None)]


def test_exact_rounding_reconciliation_and_duplicate_guard(tmp_path):
    budget = ledger(tmp_path)
    item = reserve(budget)
    budget.authorize_dispatch(item, model="returned-model")
    budget.reconcile(item, model="returned-model", usage=Usage(5, 2))
    assert entries(budget.path) == [("2026-12", "2026-12", 1200, 90)]
    with pytest.raises(ProviderError, match="cannot be reconciled"):
        budget.reconcile(item, model="returned-model", usage=Usage(5, 2))
    reserve(budget)
    assert policy(input_micros_per_million=1, output_micros_per_million=1).cost(1, 1) == 1


def test_rollover_pending_carried_and_cross_month_settlement_counted(tmp_path):
    moment = [NOW]
    budget = ledger(tmp_path, clock=lambda: moment[0])
    item = reserve(budget)
    moment[0] = NEXT
    budget.authorize_dispatch(item, model="returned-model")
    with pytest.raises(ProviderError, match="remaining"):
        reserve(budget)
    budget.reconcile(item, model="returned-model", usage=Usage(100, 0))
    with pytest.raises(ProviderError, match="remaining"):
        reserve(budget)
    assert entries(budget.path) == [("2026-12", "2027-01", 1200, 1000)]


def test_missing_corrupt_and_duplicate_initialize_fail_closed(tmp_path):
    path = tmp_path / "openai-budget.sqlite3"
    budget = CloudBudget(path, policy(), clock=lambda: NOW)
    with pytest.raises(ProviderError, match="unavailable"):
        reserve(budget)
    path.write_bytes(b"not sqlite")
    with pytest.raises(ProviderError, match="unavailable"):
        reserve(budget)
    with pytest.raises(ProviderError, match="initialized"):
        CloudBudget.initialize(path, existing_month_spend_micros=0)
    assert path.read_bytes() == b"not sqlite"


def test_degraded_filesystem_and_lock_fail_closed(tmp_path):
    path = tmp_path / "absent" / "openai-budget.sqlite3"
    with pytest.raises(ProviderError, match="initialized"):
        CloudBudget.initialize(path, existing_month_spend_micros=0)
    budget = ledger(tmp_path)
    with sqlite3.connect(budget.path) as db:
        db.execute("BEGIN EXCLUSIVE")
        with pytest.raises(ProviderError, match="unavailable"):
            reserve(budget)
    assert entries(budget.path) == []


def test_policy_expiry_model_mismatch_and_overflow(tmp_path):
    budget = ledger(tmp_path)
    with pytest.raises(ProviderError, match="verified"):
        budget.reserve(model="unverified-model", output_token_cap=10)
    expired = CloudBudget(
        budget.path, policy(expires_utc="2026-12-01T00:00:00Z"), clock=lambda: NOW
    )
    with pytest.raises(ProviderError, match="verified"):
        reserve(expired)
    abusive = CloudBudget(
        budget.path,
        policy(input_token_upper_bound=2**63 - 1, input_micros_per_million=2**63 - 1),
        clock=lambda: NOW,
    )
    with pytest.raises(ProviderError, match="integer"):
        reserve(abusive)
    assert entries(budget.path) == []


def test_out_of_bounds_usage_freezes_ledger(tmp_path):
    budget = ledger(tmp_path)
    item = reserve(budget)
    budget.authorize_dispatch(item, model="returned-model")
    with pytest.raises(ProviderError, match="frozen"):
        budget.reconcile(item, model="returned-model", usage=Usage(101, 10))
    assert entries(budget.path) == [("2026-12", "2026-12", 1200, 1210)]
    with pytest.raises(ProviderError, match="frozen"):
        reserve(budget)


def test_usage_overflow_freezes_and_keeps_pending(tmp_path):
    budget = ledger(tmp_path)
    item = reserve(budget)
    budget.authorize_dispatch(item, model="returned-model")
    with pytest.raises(ProviderError, match="frozen"):
        budget.reconcile(item, model="returned-model", usage=Usage(2**63 - 1, 2**63 - 1))
    assert entries(budget.path) == [("2026-12", None, 1200, None)]
    with pytest.raises(ProviderError, match="frozen"):
        reserve(budget)


@pytest.mark.parametrize(
    "value",
    [
        None,
        {},
        {"prompt_tokens": True, "completion_tokens": 1, "total_tokens": 2},
        {"prompt_tokens": -1, "completion_tokens": 1, "total_tokens": 0},
        {"prompt_tokens": 0, "completion_tokens": 1, "total_tokens": 1},
        {"prompt_tokens": 1, "completion_tokens": 0, "total_tokens": 1},
        {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 3},
    ],
)
def test_malformed_usage_is_rejected(value):
    with pytest.raises(ProviderError, match="reservation retained"):
        Usage.from_response(value)


def usage_tail(**kwargs):
    return SimpleNamespace(
        model="returned-model",
        choices=[],
        usage=SimpleNamespace(prompt_tokens=5, completion_tokens=2, total_tokens=7),
        **kwargs,
    )


def settings_for(tmp_path, *, create_ledger=True):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(asdict(policy())), encoding="utf-8")
    if create_ledger:
        CloudBudget.initialize(tmp_path / "openai-budget.sqlite3", existing_month_spend_micros=0)
    return Settings(
        model_provider="openai",
        openai_api_key="synthetic-key",
        openai_model="returned-model",
        data_dir=tmp_path,
        openai_budget_enabled=True,
        openai_budget_policy_file=path,
        openai_max_output_tokens=10,
    )


@pytest.mark.parametrize("stream", [False, True])
async def test_guarded_provider_reconciles_usage_before_commit(tmp_path, stream):
    settings = settings_for(tmp_path)
    tail = usage_tail()
    response = (
        FakeStream([_chunk("safe"), _chunk(finish="stop"), tail])
        if stream
        else _completion("safe", usage=tail.usage)
    )
    fake = FakeClient(response)
    core = create_conversation(settings, client_factory=FakeFactory(fake))
    try:
        await core.process_turn(TurnInput("synthetic text", stream=stream))
        assert core.state.committed_turns == 1
        assert len(fake.calls) == 1
        assert fake.calls[0]["max_completion_tokens"] == 10
        assert fake.calls[0]["service_tier"] == "default"
        assert fake.calls[0]["n"] == 1
        if stream:
            assert fake.calls[0]["stream_options"] == {"include_usage": True}
        assert entries(tmp_path / "openai-budget.sqlite3")[0][2:] == (1200, 90)
        assert b"synthetic text" not in (tmp_path / "openai-budget.sqlite3").read_bytes()
        assert b"synthetic-key" not in (tmp_path / "openai-budget.sqlite3").read_bytes()
    finally:
        await core.aclose()


@pytest.mark.parametrize("stream", [False, True])
async def test_missing_usage_blocks_commit_and_next_reservation(tmp_path, stream):
    settings = settings_for(tmp_path)
    fake = FakeClient(
        FakeStream([_chunk("partial"), _chunk(finish="stop")]) if stream else _completion()
    )
    core = create_conversation(settings, client_factory=FakeFactory(fake))
    try:
        with pytest.raises(ProviderError, match="reservation retained"):
            await core.process_turn(TurnInput("synthetic", stream=stream))
        assert not core.state.history
        with pytest.raises(ProviderError, match="remaining"):
            await core.process_turn(TurnInput("second"))
        assert len(fake.calls) == 1
        assert entries(tmp_path / "openai-budget.sqlite3")[0][2:] == (1200, None)
    finally:
        await core.aclose()


@pytest.mark.parametrize("stream", [False, True])
async def test_cancellation_keeps_reservation(tmp_path, stream):
    settings = settings_for(tmp_path)
    upstream = FakeStream([_chunk("partial"), usage_tail()], block_at=1)
    fake = FakeClient(upstream if stream else _completion())
    fake.block = not stream
    core = create_conversation(settings, client_factory=FakeFactory(fake))
    try:
        task = asyncio.create_task(core.process_turn(TurnInput("synthetic", stream=stream)))
        await asyncio.wait_for((upstream.waiting if stream else fake.waiting).wait(), 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert entries(tmp_path / "openai-budget.sqlite3")[0][2:] == (1200, None)
        assert not core.state.history
        if stream:
            assert upstream.closed == 1
    finally:
        await core.aclose()


async def test_missing_ledger_blocks_before_factory(tmp_path):
    setup = settings_for(tmp_path, create_ledger=False)
    factory = FakeFactory(FakeClient(_completion()))
    core = create_conversation(setup, client_factory=factory)
    try:
        with pytest.raises(ProviderError, match="unavailable"):
            await core.process_turn(TurnInput("synthetic"))
        assert not factory.calls
    finally:
        await core.aclose()


def test_guarded_legacy_rejected_without_sdk_and_missing_policy_invalid(tmp_path):
    with pytest.raises(ValueError, match="BUDGET_POLICY_FILE"):
        Settings(model_provider="openai", openai_api_key="synthetic", openai_budget_enabled=True)
    settings = settings_for(tmp_path)
    client = LegacyCloudClient(settings)
    with pytest.raises(SettingsError, match="Budget guard enabled"):
        client.chat_create(model="fixture", messages=[])
    with pytest.raises(SettingsError, match="Budget guard enabled"):
        client.completion_create(model="fixture", prompt="fixture")


@pytest.mark.parametrize("case", ["malformed", "duplicate", "wrong_model"])
async def test_stream_usage_uncertainty_retains_reservation(tmp_path, case):
    setup = settings_for(tmp_path)
    tail = usage_tail()
    if case == "malformed":
        tail.usage.total_tokens = 99
    if case == "wrong_model":
        tail.model = "not-verified-model"
    chunks = [_chunk("synthetic"), _chunk(finish="stop"), tail]
    if case == "duplicate":
        chunks.append(usage_tail())
    upstream = FakeStream(chunks)
    core = create_conversation(setup, client_factory=FakeFactory(FakeClient(upstream)))
    try:
        with pytest.raises(ProviderError, match="reservation retained"):
            await core.process_turn(TurnInput("synthetic", stream=True))
        assert not core.state.history
        assert entries(tmp_path / "openai-budget.sqlite3")[0][2:] == (1200, None)
        assert upstream.closed == 1
    finally:
        await core.aclose()


async def test_timeout_retains_reservation(tmp_path):
    setup = settings_for(tmp_path).model_copy(update={"conversation_timeout_seconds": 0.1})
    fake = FakeClient(_completion())
    fake.block = True
    core = create_conversation(setup, client_factory=FakeFactory(fake))
    try:
        with pytest.raises(ProviderError, match="timed out"):
            await core.process_turn(TurnInput("fixture"))
        assert len(fake.calls) == 1
        assert entries(tmp_path / "openai-budget.sqlite3")[0][2:] == (1200, None)
    finally:
        await core.aclose()


async def test_local_does_not_activate_paid_guard(tmp_path):
    setup = Settings(
        model_provider="local",
        local_model_id="fixture",
        openai_budget_enabled=True,
        openai_budget_policy_file=tmp_path / "missing.json",
    )
    fake = FakeClient(_completion())
    core = create_conversation(setup, client_factory=FakeFactory(fake))
    try:
        await core.process_turn(TurnInput("fixture"))
        assert len(fake.calls) == 1
        assert "service_tier" not in fake.calls[0]
        assert "stream_options" not in fake.calls[0]
        assert not list(tmp_path.iterdir())
    finally:
        await core.aclose()


async def test_paid_tier_mismatch_freezes_ledger(tmp_path):
    setup = settings_for(tmp_path)
    fake = FakeClient(_completion("fixture", usage=usage_tail().usage, service_tier="priority"))
    core = create_conversation(setup, client_factory=FakeFactory(fake))
    try:
        with pytest.raises(ProviderError, match="ledger frozen"):
            await core.process_turn(TurnInput("fixture"))
        with pytest.raises(ProviderError, match="frozen"):
            await core.process_turn(TurnInput("second fixture"))
        assert len(fake.calls) == 1
        assert entries(tmp_path / "openai-budget.sqlite3")[0][2:] == (1200, None)
    finally:
        await core.aclose()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "hazard", ["freeze", "expiry", "ledger_missing", "policy_missing", "policy_changed"]
)
async def test_revalidate_after_lazy_factory_before_sdk_dispatch(tmp_path, stream, hazard):
    from test_chat_providers import _REQUEST

    from deskbuddy.providers import CloudOpenAI

    moment = [NOW]
    initial = ledger(tmp_path, clock=lambda: moment[0])
    policy_file = tmp_path / "policy.json"
    policy_file.write_text(json.dumps(asdict(initial.policy)), encoding="utf-8")
    budget = CloudBudget(
        initial.path, initial.policy, policy_path=policy_file, clock=lambda: moment[0]
    )
    upstream = FakeStream([_chunk("fixture"), _chunk(finish="stop"), usage_tail()])
    fake = FakeClient(upstream if stream else _completion("fixture", usage=usage_tail().usage))
    entered = asyncio.Event()
    resume = asyncio.Event()

    async def factory(**kwargs):
        entered.set()
        await resume.wait()
        return fake

    adapter = CloudOpenAI(
        model="returned-model",
        api_key="synthetic",
        max_output_tokens=10,
        budget=budget,
        client_factory=factory,
    )

    async def invoke():
        if stream:
            return [delta async for delta in adapter.stream(_REQUEST)]
        return await adapter.complete(_REQUEST)

    task = asyncio.create_task(invoke())
    try:
        await asyncio.wait_for(entered.wait(), 3)
        assert entries(initial.path)[0][2:] == (1200, None)
        saved = initial.path
        if hazard == "freeze":
            initial.freeze()
        elif hazard == "expiry":
            moment[0] = datetime(2027, 2, 1, tzinfo=timezone.utc)
        elif hazard == "ledger_missing":
            saved = tmp_path / "original-ledger.sqlite3"
            initial.path.rename(saved)
        elif hazard == "policy_missing":
            policy_file.unlink()
        else:
            policy_file.write_text(
                json.dumps(asdict(policy(monthly_limit_micros=1200))), encoding="utf-8"
            )
        resume.set()
        with pytest.raises(ProviderError) as error:
            await task
        expected = (
            "budget_storage" if hazard in ("freeze", "ledger_missing") else "budget_configuration"
        )
        assert error.value.kind == expected
        assert not fake.calls
        with sqlite3.connect(saved) as db:
            row = db.execute(
                "SELECT reserved, actual, authorized_month FROM attempts WHERE id!='opening'"
            ).fetchone()
        assert row == (1200, None, None)
        if hazard == "ledger_missing":
            assert not initial.path.exists()
    finally:
        resume.set()
        if not task.done():
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        await adapter.aclose()


def test_dispatch_authorizes_once_and_requires_existing_pending_reservation(tmp_path):
    budget = ledger(tmp_path)
    item = reserve(budget)
    with pytest.raises(ProviderError, match="cannot be reconciled"):
        budget.reconcile(item, model="returned-model", usage=Usage(5, 2))

    def authorize(_):
        other = CloudBudget(budget.path, budget.policy, clock=lambda: NOW)
        try:
            other.authorize_dispatch(item, model="returned-model")
            return True
        except ProviderError as error:
            assert error.kind == "budget_storage"
            return False

    with ThreadPoolExecutor(max_workers=6) as threads:
        assert sum(threads.map(authorize, range(12))) == 1
    budget.reconcile(item, model="returned-model", usage=Usage(5, 2))
    assert entries(budget.path)[0][2:] == (1200, 90)


def test_dispatch_month_counts_cross_month_settlement(tmp_path):
    moment = [NOW]
    budget = ledger(tmp_path, clock=lambda: moment[0], expires_utc="2027-04-01T00:00:00Z")
    item = reserve(budget)
    moment[0] = NEXT
    budget.authorize_dispatch(item, model="returned-model")
    moment[0] = datetime(2027, 2, 1, tzinfo=timezone.utc)
    budget.reconcile(item, model="returned-model", usage=Usage(5, 2))
    with sqlite3.connect(budget.path) as db:
        result = db.execute(
            "SELECT started_month, authorized_month, settled_month FROM attempts WHERE id!='opening'"
        ).fetchone()
    assert result == ("2026-12", "2027-01", "2027-02")


async def test_relative_policy_file_anchored_to_data_directory(tmp_path, monkeypatch):
    setup = settings_for(tmp_path)
    relative = Settings(
        model_provider="openai",
        openai_api_key="synthetic",
        openai_model="returned-model",
        data_dir=tmp_path,
        openai_budget_enabled=True,
        openai_budget_policy_file="policy.json",
        openai_max_output_tokens=10,
    )
    assert relative.openai_budget_policy_file == setup.openai_budget_policy_file
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    fake = FakeClient(_completion("fixture", usage=usage_tail().usage))
    core = create_conversation(relative, client_factory=FakeFactory(fake))
    try:
        await core.process_turn(TurnInput("fixture"))
        assert len(fake.calls) == 1
    finally:
        await core.aclose()
