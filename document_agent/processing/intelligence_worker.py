"""Run document understanding independently of extraction and OCR."""

import logging
import math
import os
import threading
import time
from datetime import timedelta

from sqlalchemy.exc import SQLAlchemyError

from document_agent.db.intelligence_repository import (
    IntelligenceClaim,
    claim_intelligence_job,
    defer_intelligence_job,
    fail_intelligence_job,
    publish_intelligence,
    recover_intelligence_jobs,
    renew_intelligence_lease,
)
from document_agent.db.postgres_catalogue import PostgresCatalogueError
from document_agent.processing.document_profile import ProcessingCoverage
from document_agent.processing.document_understanding import (
    DocumentVersionNotFoundError,
    understand_document,
)
from document_agent.processing.llm_client import LLMCancelledError, cancel_provider_on, count_provider_requests
from document_agent.processing.worker_runtime import (
    DEFAULT_LEASE_DURATION,
    DEFAULT_POLL_INTERVAL,
    lease_heartbeat,
    validate_lease,
)


MAX_ATTEMPTS_VARIABLE = "DOCUMENT_INTELLIGENCE_MAX_ATTEMPTS"
DEFAULT_INTELLIGENCE_ATTEMPTS = 5
_MAX_IN_CLAIM_WAIT_SECONDS = 65
_NON_RETRYABLE = {"configuration", "provider_rejected", "input_limit", "output_limit"}
logger = logging.getLogger("document_agent.intelligence_worker")


def configured_intelligence_attempts() -> int:
    """Use one bounded retry policy across all intelligence worker processes."""
    try:
        attempts = int(os.getenv(MAX_ATTEMPTS_VARIABLE, str(DEFAULT_INTELLIGENCE_ATTEMPTS)))
    except ValueError:
        attempts = 0
    if not 1 <= attempts <= 10:
        raise ValueError(f"{MAX_ATTEMPTS_VARIABLE} must be an integer between 1 and 10.")
    return attempts


def _failed_coverage(coverage: ProcessingCoverage) -> tuple[str, bool]:
    for failure in coverage.failures:
        if failure.reason in _NON_RETRYABLE:
            return failure.reason, False
    for failure in coverage.failures:
        if failure.reason not in {"admission_deferred", "provider_cooldown"}:
            return failure.reason, True
    return ("provider_cooldown" if any(failure.reason == "provider_cooldown"
                                   for failure in coverage.failures) else "admission_deferred"), True


def process_intelligence_job(
    claim: IntelligenceClaim, *, lease_duration: timedelta, max_attempts: int,
    stop_event: threading.Event | None = None,
) -> bool:
    """Profile outside a storage transaction and keep the claim alive through publication."""
    started = time.monotonic()
    stopping = stop_event or threading.Event()
    version = claim.request.version_id
    coverage = None
    reason, retryable, recorded = "internal_error", False, False
    with count_provider_requests() as tally, lease_heartbeat(
        lambda: renew_intelligence_lease(claim, lease_duration=lease_duration),
        lease_duration=lease_duration, label=f"intelligence version {version}", logger=logger,
    ) as lost:
        def wait_for_capacity(seconds: float) -> bool:
            if seconds > _MAX_IN_CLAIM_WAIT_SECONDS:
                return False
            deadline = time.monotonic() + seconds
            while (remaining := deadline - time.monotonic()) > 0:
                if stopping.is_set() or lost.wait(min(0.1, remaining)):
                    return False
            return not (lost.is_set() or stopping.is_set())

        try:
            with cancel_provider_on(lost, stopping):
                profile = understand_document(claim.request, wait_for_capacity=wait_for_capacity)
            coverage = profile.coverage
            if lost.is_set():
                reason = "claim_lost"
            elif stopping.is_set():
                reason = "cancelled"
            elif coverage.failures:
                reason, retryable = _failed_coverage(coverage)
            else:
                outcome = publish_intelligence(claim, profile)
                reason, retryable = outcome, outcome == "source_changed"
        except LLMCancelledError:
            reason = "claim_lost" if lost.is_set() else "cancelled"
        except DocumentVersionNotFoundError:
            reason = "source_unavailable"
        except (SQLAlchemyError, PostgresCatalogueError):
            reason, retryable = "storage_error", True
        except Exception as error:
            logger.error("Unexpected intelligence failure (%s).", type(error).__name__)

        deferred = reason in {"admission_deferred", "provider_cooldown", "cancelled"}
        if reason not in {"claim_lost", "published"} and not lost.is_set():
            retry_after = timedelta(seconds=tally.retry_after)
            try:
                if deferred:
                    recorded = defer_intelligence_job(claim, reason=reason, retry_after=retry_after)
                else:
                    options = {"retry_after": retry_after} if retry_after else {}
                    recorded = fail_intelligence_job(
                        claim, reason=reason, retryable=retryable, max_attempts=max_attempts, **options,
                    )
            except SQLAlchemyError:
                logger.warning("Unable to release intelligence claim. Lease recovery will retry.")

    logger.log(
        logging.INFO if reason == "published" else logging.WARNING,
        "Intelligence version=%d attempt=%d queue_age_seconds=%.3f duration_seconds=%.3f "
        "outcome=%s recorded=%s retry_scheduled=%s coverage=%s provider_calls=%d provider_deferrals=%d "
        "estimated_prompt_tokens=%d actual_total_tokens=%d usage_reports=%d failed_batches=%d",
        version, claim.attempt, claim.queue_age_seconds, time.monotonic() - started, reason, recorded,
        recorded and (deferred or (retryable and claim.attempt < max_attempts)),
        coverage.status if coverage else "unavailable", tally.count, tally.deferred,
        tally.estimated_prompt_tokens, tally.actual_total_tokens, tally.usage_reports,
        len(coverage.failures) if coverage else 0,
    )
    return reason == "published"


def run_intelligence_worker(
    *,
    once: bool = False,
    poll_interval: float = DEFAULT_POLL_INTERVAL,
    max_jobs: int | None = None,
    lease_duration: timedelta = DEFAULT_LEASE_DURATION,
    stop_event: threading.Event | None = None,
) -> int:
    """Run at most one provider job at a time in this worker process."""
    validate_lease(lease_duration)
    if not math.isfinite(poll_interval) or poll_interval <= 0:
        raise ValueError("Poll interval must be greater than zero.")
    if max_jobs is not None and max_jobs < 1:
        raise ValueError("Maximum jobs must be at least one.")
    attempts = configured_intelligence_attempts()
    stopping = stop_event or threading.Event()
    processed = 0
    while not stopping.is_set():
        retried, failed = recover_intelligence_jobs(max_attempts=attempts)
        if retried or failed:
            logger.info("Recovered intelligence leases retried=%d failed=%d.", retried, failed)
        claim = claim_intelligence_job(lease_duration=lease_duration, max_attempts=attempts)
        if claim is None:
            if once:
                break
            stopping.wait(poll_interval)
            continue
        process_intelligence_job(claim, lease_duration=lease_duration, max_attempts=attempts, stop_event=stopping)
        processed += 1
        if once or (max_jobs is not None and processed >= max_jobs):
            break
    return processed
