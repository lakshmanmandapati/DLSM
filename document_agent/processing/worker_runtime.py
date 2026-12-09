"""Common lease heartbeat and retry timing for background workers."""

import logging
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import timedelta


DEFAULT_LEASE_DURATION = timedelta(minutes=5)
MIN_LEASE_DURATION = timedelta(seconds=3)
DEFAULT_POLL_INTERVAL = 5.0
HEARTBEAT_SHUTDOWN_TIMEOUT_SECONDS = 5.0
MAX_RETRY_BACKOFF_SECONDS = 30.0


def validate_lease(lease_duration: timedelta) -> None:
    if lease_duration < MIN_LEASE_DURATION:
        raise ValueError(
            f"Lease duration must be at least {MIN_LEASE_DURATION.total_seconds():g} seconds."
        )


def retry_delay(attempt_count: int) -> timedelta:
    exponent = min(max(0, attempt_count - 1), 5)
    return timedelta(seconds=min(MAX_RETRY_BACKOFF_SECONDS, 2**exponent))


@contextmanager
def lease_heartbeat(
    renew: Callable[[], bool],
    *,
    lease_duration: timedelta,
    label: str,
    logger: logging.Logger,
    shutdown_timeout: float = HEARTBEAT_SHUTDOWN_TIMEOUT_SECONDS,
) -> Iterator[threading.Event]:
    """Renew on a separate session and report lost claims on bounded shutdown."""
    stop_event = threading.Event()
    claim_lost = threading.Event()
    interval = lease_duration.total_seconds() / 3

    def renew_until_stopped() -> None:
        while not stop_event.wait(interval):
            try:
                if not renew():
                    claim_lost.set()
                    return
            except Exception as error:
                logger.error("Lease renewal for %s failed (%s).", label, type(error).__name__)
                claim_lost.set()
                return

    heartbeat = threading.Thread(target=renew_until_stopped, name=f"{label}-lease", daemon=True)
    heartbeat.start()
    try:
        yield claim_lost
    finally:
        stop_event.set()
        heartbeat.join(timeout=shutdown_timeout)
        if heartbeat.is_alive():
            claim_lost.set()
            logger.error("Lease heartbeat for %s did not stop before its timeout.", label)
