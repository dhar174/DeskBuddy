"""Conservative opt-in paid-provider gate; no prompts, replies, or keys persisted.

A policy is an owner-verified tariff/context bound for one exact model. This
ledger controls requests made through one initialized ledger, not external spend.
Uncertain attempts remain reserved across calendar months until resolved.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Callable, Mapping
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from deskbuddy.core.types import ProviderError

_MAX_MONTH_MICROS = 20_000_000
_MAX_INT = 2**63 - 1
_MILLION = 1_000_000
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}")


def _error(kind: str, message: str) -> ProviderError:
    return ProviderError(kind, message)


def _integer(value: Any, *, minimum: int = 0) -> int:
    if type(value) is not int or not minimum <= value <= _MAX_INT:
        raise _error("budget_configuration", "Budget policy or usage integer is invalid")
    return value


def _identifier(value: Any) -> str:
    if not isinstance(value, str) or _ID.fullmatch(value) is None:
        raise _error("budget_configuration", "Budget model or policy identifier is invalid")
    return value


def _month(now: datetime) -> str:
    if now.tzinfo is None:
        raise _error("budget_configuration", "Budget clock must supply a UTC-aware time")
    return now.astimezone(timezone.utc).strftime("%Y-%m")


def _now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True, slots=True)
class BudgetPolicy:
    model: str
    pricing_revision: str
    expires_utc: str
    input_micros_per_million: int
    output_micros_per_million: int
    input_token_upper_bound: int
    monthly_limit_micros: int = _MAX_MONTH_MICROS

    def __post_init__(self) -> None:
        _identifier(self.model)
        _identifier(self.pricing_revision)
        _integer(self.input_micros_per_million, minimum=1)
        _integer(self.output_micros_per_million, minimum=1)
        _integer(self.input_token_upper_bound, minimum=1)
        _integer(self.monthly_limit_micros, minimum=1)
        if self.monthly_limit_micros > _MAX_MONTH_MICROS:
            raise _error("budget_configuration", "Budget monthly limit exceeds authorized ceiling")
        self.expiry()

    def expiry(self) -> datetime:
        try:
            expiry = datetime.fromisoformat(self.expires_utc)
            if expiry.tzinfo is None or expiry.utcoffset() != timezone.utc.utcoffset(None):
                raise ValueError
            return expiry
        except (TypeError, ValueError):
            raise _error(
                "budget_configuration", "Budget policy expiry must be an explicit UTC time"
            ) from None

    def cost(self, input_tokens: int, output_tokens: int) -> int:
        # Python integer arithmetic is exact; reject rather than overflow SQLite.
        value = (
            _integer(input_tokens) * self.input_micros_per_million
            + _integer(output_tokens) * self.output_micros_per_million
            + _MILLION
            - 1
        ) // _MILLION
        return _integer(value)

    @classmethod
    def load(cls, path: Path) -> BudgetPolicy:
        try:
            with path.open("r", encoding="utf-8") as file:
                data = json.load(file)
            if not isinstance(data, dict):
                raise ValueError
            return cls(**data)
        except (OSError, UnicodeError, ValueError, TypeError):
            raise _error(
                "budget_configuration", "Verified cloud budget policy could not be loaded"
            ) from None


@dataclass(frozen=True, slots=True)
class Usage:
    input_tokens: int
    output_tokens: int

    @classmethod
    def from_response(cls, data: Any) -> Usage:
        def get(name: str) -> Any:
            return data.get(name) if isinstance(data, Mapping) else getattr(data, name, None)

        try:
            prompt = _integer(get("prompt_tokens"), minimum=1)
            completion = _integer(get("completion_tokens"), minimum=1)
            total = _integer(get("total_tokens"))
            if total != prompt + completion:
                raise ValueError
            return cls(prompt, completion)
        except (ProviderError, TypeError, ValueError):
            raise _error(
                "budget_usage", "Provider usage is missing or malformed; reservation retained"
            ) from None


@dataclass(frozen=True, slots=True)
class Reservation:
    id: str
    output_token_cap: int


class CloudBudget:
    """Atomic process-shared SQLite reservation accounting; existing ledger required."""

    def __init__(
        self,
        path: Path,
        policy: BudgetPolicy,
        *,
        policy_path: Path | None = None,
        clock: Callable[[], datetime] = _now,
    ) -> None:
        self.path = path.absolute()
        self.policy = policy
        self._policy_path = policy_path.absolute() if policy_path is not None else None
        self._clock = clock

    @classmethod
    def initialize(
        cls, path: Path, *, existing_month_spend_micros: int, clock: Callable[[], datetime] = _now
    ) -> None:
        """Explicit one-time operator action; never overwrites/reset an existing ledger."""
        existing = _integer(existing_month_spend_micros)
        if existing > _MAX_MONTH_MICROS:
            raise _error(
                "budget_configuration", "Existing monthly spend exceeds authorized ceiling"
            )
        month = _month(clock())
        try:
            # Exclusive create: never silently recreate on corruption or concurrency.
            with path.open("xb"):
                pass
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("PRAGMA synchronous=FULL")
                db.execute("CREATE TABLE meta (version INTEGER NOT NULL, overrun INTEGER NOT NULL)")
                db.execute("INSERT INTO meta VALUES (2, 0)")
                db.execute("""CREATE TABLE attempts (
                    id TEXT PRIMARY KEY, started_month TEXT NOT NULL,
                    settled_month TEXT, model TEXT NOT NULL, revision TEXT NOT NULL,
                    reserved INTEGER NOT NULL CHECK(reserved >= 0),
                    actual INTEGER CHECK(actual >= 0),
                    output_cap INTEGER NOT NULL, input_tokens INTEGER, output_tokens INTEGER,
                    authorized_month TEXT
                )""")
                db.execute(
                    "INSERT INTO attempts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        "opening",
                        month,
                        month,
                        "opening",
                        "opening",
                        existing,
                        existing,
                        0,
                        None,
                        None,
                        month,
                    ),
                )
        except (OSError, sqlite3.Error):
            raise _error("budget_storage", "Cloud budget ledger could not be initialized") from None

    def _connect(self) -> sqlite3.Connection:
        try:
            db = sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=1.0)
            try:
                db.execute("PRAGMA synchronous=FULL")
                db.execute("BEGIN IMMEDIATE")
                rows = db.execute("SELECT version, overrun FROM meta").fetchall()
                if rows != [(2, 0)]:
                    raise _error("budget_storage", "Cloud budget ledger is invalid or frozen")
                return db
            except BaseException:
                db.close()
                raise
        except sqlite3.Error:
            raise _error("budget_storage", "Cloud budget ledger is unavailable") from None

    def _verified_month(self, model: str) -> str:
        # Re-read the explicit policy at the paid authorization boundary and
        # check expiry *after* any filesystem work/ledger lock contention.
        if self._policy_path is not None and BudgetPolicy.load(self._policy_path) != self.policy:
            raise _error(
                "budget_configuration", "Cloud pricing policy changed; reservation retained"
            )
        now = self._clock()
        month = _month(now)
        if model != self.policy.model or now >= self.policy.expiry():
            raise _error(
                "budget_configuration", "Cloud model or pricing policy is not currently verified"
            )
        return month

    @staticmethod
    def _used(db: sqlite3.Connection, month: str) -> int:
        # Unresolved amounts from every month still count. Cross-month
        # settlements count in reservation, dispatch, and settlement months.
        newest_month = db.execute(
            "SELECT MAX(started_month), MAX(authorized_month), MAX(settled_month) FROM attempts"
        ).fetchone()
        if any(previous is not None and previous > month for previous in newest_month):
            raise _error("budget_storage", "Cloud budget clock moved backwards")
        billed = db.execute(
            """SELECT reserved, actual FROM attempts WHERE actual IS NULL
               OR started_month=? OR authorized_month=? OR settled_month=?""",
            (month, month, month),
        )
        return sum(
            _integer(actual if actual is not None else reserved) for reserved, actual in billed
        )

    def reserve(self, *, model: str, output_token_cap: int) -> Reservation:
        self._verified_month(model)
        cap = _integer(output_token_cap, minimum=1)
        estimate = self.policy.cost(self.policy.input_token_upper_bound, cap)
        identity = uuid4().hex
        try:
            with closing(self._connect()) as db, db:
                month = self._verified_month(model)
                if self._used(db, month) + estimate > self.policy.monthly_limit_micros:
                    raise _error(
                        "budget_exhausted",
                        "Cloud monthly budget has no remaining reservation capacity",
                    )
                db.execute(
                    "INSERT INTO attempts VALUES (?, ?, NULL, ?, ?, ?, NULL, ?, NULL, NULL, NULL)",
                    (identity, month, model, self.policy.pricing_revision, estimate, cap),
                )
        except sqlite3.Error:
            raise _error("budget_storage", "Cloud budget reservation could not be saved") from None
        return Reservation(identity, cap)

    def authorize_dispatch(self, reservation: Reservation, *, model: str) -> None:
        """Atomically move a pending reservation to an irrevocably authorized attempt.

        The SDK send can occur only after this transaction commits. A later
        freeze/policy change blocks new authorizations, not already authorized
        or in-flight sends; they remain reserved until valid usage settlement.
        """
        try:
            with closing(self._connect()) as db, db:
                month = self._verified_month(model)
                expected = self.policy.cost(
                    self.policy.input_token_upper_bound, reservation.output_token_cap
                )
                if self._used(db, month) > self.policy.monthly_limit_micros:
                    raise _error("budget_exhausted", "Cloud monthly dispatch capacity exhausted")
                # Re-check just before the write; a slow ledger scan can cross
                # the expiry or month boundary. Freeze is serialized by the DB.
                if self._verified_month(model) != month:
                    raise _error(
                        "budget_configuration", "Cloud budget month changed before dispatch"
                    )
                changed = db.execute(
                    """UPDATE attempts SET authorized_month=?
                       WHERE id=? AND model=? AND revision=? AND output_cap=? AND reserved=?
                         AND actual IS NULL AND authorized_month IS NULL""",
                    (
                        month,
                        reservation.id,
                        model,
                        self.policy.pricing_revision,
                        reservation.output_token_cap,
                        expected,
                    ),
                ).rowcount
                if changed != 1:
                    raise _error(
                        "budget_storage", "Cloud budget reservation cannot authorize dispatch"
                    )
        except sqlite3.Error:
            raise _error(
                "budget_storage", "Cloud budget dispatch authorization could not be saved"
            ) from None

    def freeze(self) -> None:
        """Freeze future paid sends following contradictory billing evidence."""
        try:
            with closing(self._connect()) as db, db:
                db.execute("UPDATE meta SET overrun=1")
        except sqlite3.Error:
            raise _error("budget_storage", "Cloud budget ledger could not be frozen") from None

    def reconcile(self, reservation: Reservation, *, model: str, usage: Usage) -> None:
        if model != self.policy.model:
            self.freeze()
            raise _error(
                "budget_usage",
                "Provider model differs from verified pricing; reservation retained, ledger frozen",
            )
        month = _month(self._clock())
        overflow = False
        try:
            actual = self.policy.cost(usage.input_tokens, usage.output_tokens)
        except ProviderError:
            overflow = True
            actual = 0
        overrun = False
        try:
            with closing(self._connect()) as db, db:
                row = db.execute(
                    "SELECT model, revision, reserved, actual, output_cap, authorized_month FROM attempts WHERE id=?",
                    (reservation.id,),
                ).fetchone()
                if (
                    row is None
                    or row[0] != model
                    or row[1] != self.policy.pricing_revision
                    or row[4] != reservation.output_token_cap
                    or row[3] is not None
                    or row[5] is None
                    or month < row[5]
                ):
                    raise _error(
                        "budget_storage", "Cloud budget reservation cannot be reconciled safely"
                    )
                if overflow:
                    db.execute("UPDATE meta SET overrun=1")
                    # Keep the pending reservation, since actual cannot safely be stored.
                overrun = (
                    overflow
                    or actual > row[2]
                    or usage.input_tokens > self.policy.input_token_upper_bound
                    or usage.output_tokens > reservation.output_token_cap
                )
                if overrun:
                    # Preserve the original reservation AND observed higher cost,
                    # freeze future sends until an operator reconciles real usage.
                    db.execute("UPDATE meta SET overrun=1")
                    actual = max(actual, row[2])
                if not overflow:
                    db.execute(
                        """UPDATE attempts SET actual=?, settled_month=?, input_tokens=?, output_tokens=?
                           WHERE id=?""",
                        (actual, month, usage.input_tokens, usage.output_tokens, reservation.id),
                    )
        except sqlite3.Error:
            raise _error(
                "budget_storage", "Cloud budget reconciliation could not be saved"
            ) from None
        if overrun:
            raise _error(
                "budget_usage", "Provider usage exceeded its verified bounds; ledger frozen"
            )
