"""PostgreSQL coordination for one allowance shared across provider processes."""

import json
import os
import re
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any
from uuid import uuid4

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from document_agent.db.database import DatabaseConfigurationError, session_scope
from document_agent.processing.provider_quota import (
    _LIMITS, Reservation, blocked_capacity, configured_limits, oversized_dimension, retain_accounted_usage,
)


_MAX_WINDOW = max(window for _, window, _ in _LIMITS)
# A crashed process may already have sent the request. Start the rolling
# windows at the end of this grace period if no settlement was recorded.
_INTERRUPTION_GRACE = 300
_SCOPE_PATTERN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,99}")


class QuotaCoordinationError(RuntimeError):
    """Shared quota state could not be accessed safely."""


class SharedProviderQuota:
    def __init__(self) -> None:
        self._pending_lock = threading.Lock()
        self._pending_cooldowns: dict[str, float] = {}

    @staticmethod
    def _scope() -> str:
        scope = os.getenv("GEMINI_QUOTA_SCOPE", "").strip()
        if not _SCOPE_PATTERN.fullmatch(scope) or scope == os.getenv("GEMINI_API_KEY"):
            raise ValueError("Set GEMINI_QUOTA_SCOPE to a non-secret allowance identifier.")
        return scope

    @staticmethod
    @contextmanager
    def _locked_scope(
        scope: str, allowances: dict[str, int] | None = None,
    ) -> Iterator[tuple[Session, float, float]]:
        try:
            with session_scope() as session, session.begin():
                session.execute(text("SET LOCAL statement_timeout = '1000ms'"))
                session.execute(text("SET LOCAL lock_timeout = '250ms'"))
                params = {"scope": scope}
                session.execute(text("""
                    INSERT INTO provider_quota_scopes (scope) VALUES (:scope)
                    ON CONFLICT (scope) DO NOTHING
                """), params)
                until, current = session.execute(text("""
                    SELECT cooldown_until, allowances FROM provider_quota_scopes WHERE scope = :scope FOR UPDATE
                """), params).one()
                if allowances is not None and current != allowances:
                    if current is not None:
                        raise ValueError("All processes in a quota scope must use the same allowances.")
                    session.execute(text("""
                        UPDATE provider_quota_scopes SET allowances = CAST(:allowances AS jsonb)
                        WHERE scope = :scope
                    """), {**params, "allowances": json.dumps(allowances)})
                now = session.execute(text("SELECT EXTRACT(EPOCH FROM clock_timestamp())")).scalar_one()
                yield session, float(now), until
        except (SQLAlchemyError, DatabaseConfigurationError):
            raise QuotaCoordinationError("Shared provider quota is temporarily unavailable.") from None

    def _publish_cooldown(self, scope: str, until: float) -> float:
        with self._locked_scope(scope) as (session, now, current):
            remaining = max(0.0, until - time.monotonic())
            updated = max(current, now + remaining)
            session.execute(text("""
                UPDATE provider_quota_scopes SET cooldown_until = :updated WHERE scope = :scope
            """), {"scope": scope, "updated": updated})
        with self._pending_lock:
            if self._pending_cooldowns.get(scope, 0) <= until:
                self._pending_cooldowns.pop(scope, None)
        return updated - now

    def cooldown(self, seconds: float) -> float:
        scope = self._scope()
        with self._pending_lock:
            until = max(self._pending_cooldowns.get(scope, 0), time.monotonic() + seconds)
            self._pending_cooldowns[scope] = until
        return self._publish_cooldown(scope, until)

    def reserve(
        self, prompt: int, completion: int, *, deadline: float, check: Callable[[], None],
    ) -> tuple[Reservation | None, str | None, float]:
        scope = self._scope()
        limits = configured_limits("GEMINI_SHARED")
        if not limits:
            raise ValueError("Set at least one positive GEMINI_SHARED allowance.")
        if not any(dimension in {"prompt", "total"} for _, _, dimension, _ in limits):
            raise ValueError("Set GEMINI_SHARED_ITPM, GEMINI_SHARED_TPM, or GEMINI_SHARED_TPD for input admission.")
        reservation = Reservation(prompt, completion, prompt + completion, scope=scope, reservation_id=uuid4())
        oversized = oversized_dimension(reservation, limits)
        if oversized:
            return None, oversized, 0
        with self._pending_lock:
            pending = self._pending_cooldowns.get(scope)
        if pending is not None:
            self._publish_cooldown(scope, pending)
        check()
        allowances = {name: allowance for name, _, _, allowance in limits}
        with self._locked_scope(scope, allowances) as (session, now, cooldown_until):
            check()
            if now < cooldown_until:
                return None, "cooldown", cooldown_until - now
            session.execute(text("""
                DELETE FROM provider_quota_reservations WHERE scope = :scope AND accounted_at <= :cutoff
            """), {"scope": scope, "cutoff": now - _MAX_WINDOW})
            longest = max(window for _, window, _, _ in limits)
            rows = session.execute(text("""
                SELECT prompt, completion, total, accounted_at, settled
                FROM provider_quota_reservations WHERE scope = :scope AND accounted_at > :cutoff
            """), {"scope": scope, "cutoff": now - longest}).all()
            entries = [Reservation(row.prompt, row.completion, row.total, settled_at=row.accounted_at)
                       for row in rows]
            reason, delay = blocked_capacity(reservation, entries, limits, now)
            if reason:
                return None, reason, min(delay, 1.0) if any(not row.settled for row in rows) else delay
            check()
            session.execute(text("""
                INSERT INTO provider_quota_reservations
                    (id, scope, prompt, completion, total, accounted_at, settled)
                VALUES (:id, :scope, :prompt, :completion, :total, :accounted_at, false)
            """), {
                "id": reservation.reservation_id, "scope": scope, "prompt": prompt,
                "completion": completion, "total": reservation.total,
                "accounted_at": now + max(0.0, deadline - time.monotonic()) + _INTERRUPTION_GRACE,
            })
        return reservation, None, 0

    def settle(self, reservation: Reservation, *, dispatched: bool, usage: Any) -> None:
        scope = reservation.scope
        assert scope is not None and reservation.reservation_id is not None
        params = {"id": reservation.reservation_id, "scope": scope}
        with self._locked_scope(scope) as (session, now, _):
            if not dispatched:
                session.execute(text("""
                    DELETE FROM provider_quota_reservations WHERE id = :id AND scope = :scope AND NOT settled
                """), params)
                return
            retain_accounted_usage(reservation, usage)
            session.execute(text("""
                UPDATE provider_quota_reservations
                SET prompt = :prompt, completion = :completion, total = :total, accounted_at = :now, settled = true
                WHERE id = :id AND scope = :scope AND NOT settled
            """), {
                **params, "prompt": reservation.prompt, "completion": reservation.completion,
                "total": reservation.total, "now": now,
            })
