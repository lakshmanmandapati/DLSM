"""Rolling provider allowance calculations and an isolated in-memory ledger."""

import hashlib
import math
import os
import re
import threading
import time
import tempfile
from functools import lru_cache
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from uuid import UUID

# Gemini may enforce these dimensions independently.
_LIMITS = (
    ("RPM", 60, "requests"), ("RPD", 86_400, "requests"),
    ("TPM", 60, "total"), ("TPD", 86_400, "total"),
    ("ITPM", 60, "prompt"), ("OTPM", 60, "completion"),
)
_DURATION = re.compile(r"(\d+(?:\.\d+)?)(ms|s|m|h|d)")
_MAX_HEADER_DELAY = 365 * 86_400
_DURATION_UNITS = {"ms": 0.001, "s": 1, "m": 60, "h": 3_600, "d": 86_400}
_TOKEN_PARTS = re.compile(r"[a-zA-Z]+|[0-9]+|[ \t]+|[^a-zA-Z0-9 \t]")


_HARMONY_ENCODING_URL = "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken"
_ESTIMATE_SAFETY_FACTOR = 1.25
_ESTIMATE_FRAMING_MARGIN = 32


@lru_cache(maxsize=1)
def _cached_gpt_oss_encoding() -> Any | None:
    """Load o200k_harmony only when its vocabulary is already cached locally."""
    try:
        import tiktoken
    except ImportError:
        return None
    if "TIKTOKEN_CACHE_DIR" in os.environ:
        cache_dir = os.environ["TIKTOKEN_CACHE_DIR"]
    elif "DATA_GYM_CACHE_DIR" in os.environ:
        cache_dir = os.environ["DATA_GYM_CACHE_DIR"]
    else:
        cache_dir = str(Path(tempfile.gettempdir()) / "data-gym-cache")
    if not cache_dir:
        return None
    cache_key = hashlib.sha1(_HARMONY_ENCODING_URL.encode()).hexdigest()
    if not (Path(cache_dir).expanduser() / cache_key).is_file():
        return None
    try:
        return tiktoken.get_encoding("o200k_harmony")
    except (OSError, ValueError, ImportError):
        return None


def estimate_chat_input_tokens(
    system_prompt: str, user_payload: str, response_schema: str, *, model: str,
) -> int:
    """Estimate chat and schema tokens, including Harmony framing where available.

    Gemini performs provider-side serialization, so this is an admission estimate,
    not a claim that local tokenization exactly matches its prompt accounting.
    """
    if model.startswith("openai/gpt-oss-"):
        encoding = _cached_gpt_oss_encoding()
        if encoding is not None:
            messages = (
                "<|start|>system<|message|>" + system_prompt + "<|end|>"
                "<|start|>user<|message|>" + user_payload + "<|end|>"
                "<|start|>assistant"
            )
            # Structured response metadata is sent outside the message body by
            # Gemini's API. Count its serialized schema and allow a small explicit
            # framing margin for that provider envelope.
            estimate = len(encoding.encode(messages, disallowed_special=())) + len(
                encoding.encode(response_schema, disallowed_special=())
            ) + 16
        else:
            estimate = estimate_input_tokens(system_prompt + user_payload + response_schema)
    else:
        # Include schema bytes in the same text estimate for models without a
        # known local tokenizer. Keep the same explicit reserve margin.
        estimate = estimate_input_tokens(system_prompt + user_payload + response_schema)
    return math.ceil(estimate * _ESTIMATE_SAFETY_FACTOR) + _ESTIMATE_FRAMING_MARGIN


def estimate_input_tokens(serialized: str) -> int:
    """Fallback estimate using text runs and literal structure boundaries."""
    return 32 + sum(
        math.ceil(len(part) / (2 if part.isdigit() else 3))
        if part.isascii() and part.isalnum()
        else len(part.encode("utf-8"))
        for part in _TOKEN_PARTS.findall(serialized)
    )


def _seconds(value: str | None) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if 0 <= number <= _MAX_HEADER_DELAY else None


def _reset_seconds(value: str | None) -> float | None:
    direct = _seconds(value)
    if direct is not None or not value:
        return direct
    parts = _DURATION.findall(value)
    if "".join(amount + unit for amount, unit in parts) != value:
        return None
    duration = sum(float(amount) * _DURATION_UNITS[unit] for amount, unit in parts)
    return duration if duration <= _MAX_HEADER_DELAY else None


def retry_delay(headers: Mapping[str, str]) -> float:
    retry_after = headers.get("retry-after")
    direct = _seconds(retry_after)
    if direct is None and retry_after:
        try:
            date = parsedate_to_datetime(retry_after)
            if date.tzinfo is not None:
                seconds = (date - datetime.now(timezone.utc)).total_seconds()
                direct = max(0.0, seconds) if seconds <= _MAX_HEADER_DELAY else None
        except (TypeError, ValueError, OverflowError):
            pass
    resets = [seconds for name in ("tokens", "requests")
              if _seconds(headers.get(f"x-ratelimit-remaining-{name}")) == 0
              and (seconds := _reset_seconds(headers.get(f"x-ratelimit-reset-{name}"))) is not None]
    if direct is None and not resets:
        # The token reset is useful when the exhausted dimension was omitted.
        token_reset = _reset_seconds(headers.get("x-ratelimit-reset-tokens"))
        return max(1.0, token_reset if token_reset is not None else 60.0)
    return max(1.0, direct or 0, *resets)


@dataclass(eq=False)
class Reservation:
    prompt: int
    completion: int
    total: int
    requests: int = 1
    settled_at: float | None = None
    scope: str | None = None
    reservation_id: UUID | None = None


class ProviderQuota:
    """Hold each dispatch through its rolling window, including unknown usage."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._reservations: list[Reservation] = []
        self._cooldown_until = 0.0

    def cooldown(self, seconds: float) -> float:
        with self._lock:
            now = time.monotonic()
            self._cooldown_until = max(self._cooldown_until, now + seconds)
            return self._cooldown_until - now

    def reserve(
        self, prompt: int, completion: int, *,
        deadline: float = math.inf, check: Callable[[], None] | None = None,
    ) -> tuple[Reservation | None, str | None, float]:
        limits = configured_limits("GEMINI_LOCAL")
        reservation = Reservation(prompt, completion, prompt + completion)
        oversized = oversized_dimension(reservation, limits)
        if oversized:
            return None, oversized, 0
        with self._lock:
            if check is not None:
                check()
            now = time.monotonic()
            if now >= deadline:
                return None, "deadline", 1
            if now < self._cooldown_until:
                return None, "cooldown", self._cooldown_until - now
            longest = max((window for _, window, _, _ in limits), default=0)
            self._reservations = [
                entry for entry in self._reservations
                if entry.settled_at is None or entry.settled_at + longest > now
            ]
            reason, delay = blocked_capacity(reservation, self._reservations, limits, now)
            if reason:
                return None, reason, delay
            if limits:
                self._reservations.append(reservation)
            return reservation, None, 0

    def settle(self, reservation: Reservation, *, dispatched: bool, usage: Any) -> None:
        with self._lock:
            if not dispatched:
                if reservation in self._reservations:
                    self._reservations.remove(reservation)
                return
            retain_accounted_usage(reservation, usage)
            reservation.settled_at = time.monotonic()


QuotaLimit = tuple[str, int, str, int]


def configured_limits(prefix: str) -> list[QuotaLimit]:
    limits = []
    for name, window, dimension in _LIMITS:
        value = int(os.getenv(f"{prefix}_{name}", "0"))
        if value < 0:
            raise ValueError("Provider quota must be nonnegative.")
        if value:
            limits.append((name, window, dimension, value))
    return limits


def oversized_dimension(reservation: Reservation, limits: list[QuotaLimit]) -> str | None:
    return next((f"oversized_{name.lower()}" for name, _, dimension, limit in limits
                 if getattr(reservation, dimension) > limit), None)


def blocked_capacity(
    reservation: Reservation, entries: list[Reservation], limits: list[QuotaLimit], now: float,
) -> tuple[str | None, float]:
    ordered = sorted(entries, key=lambda entry: entry.settled_at if entry.settled_at is not None else math.inf)
    blocked = []
    for name, window, dimension, limit in limits:
        active = [entry for entry in ordered if entry.settled_at is None or entry.settled_at + window > now]
        excess = sum(getattr(entry, dimension) for entry in active) + getattr(reservation, dimension) - limit
        if excess <= 0:
            continue
        for entry in active:
            excess -= getattr(entry, dimension)
            if excess <= 0:
                delay = 1.0 if entry.settled_at is None else entry.settled_at + window - now
                blocked.append((delay, name.lower()))
                break
    if blocked:
        delay, reason = max(blocked)
        return reason, delay
    return None, 0


def retain_accounted_usage(reservation: Reservation, usage: Any) -> None:
    # Billing does not establish what capacity the provider charged at admission.
    reservation.prompt = max(reservation.prompt, _usage(usage, "prompt_tokens"))
    reservation.completion = max(reservation.completion, _usage(usage, "completion_tokens"))
    reservation.total = max(
        reservation.total, reservation.prompt + reservation.completion, _usage(usage, "total_tokens"),
    )


def _usage(usage: Any, field: str) -> int:
    value = getattr(usage, field, None)
    return value if type(value) is int and value >= 0 else 0
