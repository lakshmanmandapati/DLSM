"""PostgreSQL-backed background processing for document versions."""

import argparse
import logging
import math
import os
import secrets
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Generator, Sequence

from sqlalchemy import func, or_, select, update
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.orm import Session

from document_agent.database import session_scope
from document_agent.db_models import (
    ExtractedPageModel,
    ProcessingJobModel,
    VersionModel,
)
from document_agent.file_storage import STORAGE_DIR, StorageError, resolve_import_path
from document_agent.page_extractor import (
    PageExtractionResult,
    extract_document_pages,
)


DEFAULT_LEASE_DURATION = timedelta(minutes=5)
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_POLL_INTERVAL = 5.0
MIN_LEASE_DURATION = timedelta(seconds=3)
MAX_RETRY_BACKOFF_SECONDS = 30.0
HEARTBEAT_SHUTDOWN_TIMEOUT_SECONDS = 5.0
MAX_ERROR_SUMMARY_LENGTH = 1000
MAX_ATTEMPTS_ENVIRONMENT_VARIABLE = "DOCUMENT_PROCESSING_MAX_ATTEMPTS"
PAGE_STATUSES = {"extracted", "ocr_extracted", "unreadable"}

logger = logging.getLogger(__name__)


class ManagedFileMissingError(RuntimeError):
    """Raised when a version has no readable managed file."""


class UnsafeManagedPathError(RuntimeError):
    """Raised when a version path is unsafe or outside managed storage."""


@dataclass(frozen=True)
class ClaimedJob:
    job_id: int
    version_id: int
    document_id: int
    owner_id: int | None
    storage_path: str | None = field(repr=False)
    claim_token: str = field(repr=False)
    attempt_count: int


@dataclass(frozen=True)
class RecoveryResult:
    retried: int = 0
    failed: int = 0


DocumentExtractor = Callable[..., list[PageExtractionResult]]


def configured_max_attempts() -> int:
    """Read the single retry-limit setting shared by worker processes."""
    raw_value = os.getenv(
        MAX_ATTEMPTS_ENVIRONMENT_VARIABLE,
        str(DEFAULT_MAX_ATTEMPTS),
    )
    try:
        max_attempts = int(raw_value)
    except ValueError as error:
        raise ValueError(
            f"{MAX_ATTEMPTS_ENVIRONMENT_VARIABLE} must be a positive integer."
        ) from error
    if max_attempts < 1:
        raise ValueError(
            f"{MAX_ATTEMPTS_ENVIRONMENT_VARIABLE} must be a positive integer."
        )
    return max_attempts


def _validate_lease_duration(lease_duration: timedelta) -> None:
    if lease_duration < MIN_LEASE_DURATION:
        raise ValueError(
            "Lease duration must be at least "
            f"{MIN_LEASE_DURATION.total_seconds():g} seconds."
        )


def _validate_job_options(
    *,
    lease_duration: timedelta,
    max_attempts: int,
) -> None:
    _validate_lease_duration(lease_duration)
    if max_attempts < 1:
        raise ValueError("Maximum attempts must be at least one.")


def _retry_delay(attempt_count: int) -> timedelta:
    exponent = min(max(0, attempt_count - 1), 5)
    seconds = min(MAX_RETRY_BACKOFF_SECONDS, 2**exponent)
    return timedelta(seconds=seconds)


def claim_pending_job(
    *,
    lease_duration: timedelta = DEFAULT_LEASE_DURATION,
) -> ClaimedJob | None:
    """Atomically claim the oldest eligible job and commit before processing."""
    _validate_lease_duration(lease_duration)
    max_attempts = configured_max_attempts()
    now = func.clock_timestamp()
    with session_scope() as session:
        exhausted_jobs = session.scalars(
            select(ProcessingJobModel)
            .where(
                ProcessingJobModel.status == "pending",
                ProcessingJobModel.attempt_count >= max_attempts,
            )
            .with_for_update(skip_locked=True)
        ).all()
        for exhausted_job in exhausted_jobs:
            exhausted_job.status = "failed"
            exhausted_job.completed_at = now
            exhausted_job.next_attempt_at = None
            exhausted_job.updated_at = now
            exhausted_job.error_summary = "Maximum processing attempts reached."

        job = session.scalar(
            select(ProcessingJobModel)
            .where(
                ProcessingJobModel.status == "pending",
                ProcessingJobModel.attempt_count < max_attempts,
                or_(
                    ProcessingJobModel.next_attempt_at.is_(None),
                    ProcessingJobModel.next_attempt_at <= now,
                ),
            )
            .order_by(ProcessingJobModel.created_at, ProcessingJobModel.id)
            .limit(1)
            .with_for_update(skip_locked=True)
        )
        if job is None:
            if exhausted_jobs:
                session.commit()
            return None

        version: VersionModel = job.version
        document = version.document
        job.status = "processing"
        job.attempt_count += 1
        job.started_at = now
        job.completed_at = None
        job.lease_expires_at = now + lease_duration
        job.next_attempt_at = None
        job.claim_token = secrets.token_urlsafe(32)
        job.error_summary = None
        job.updated_at = now

        claim = ClaimedJob(
            job_id=job.id,
            version_id=version.id,
            document_id=document.id,
            owner_id=document.owner_id,
            storage_path=version.storage_path,
            claim_token=job.claim_token,
            attempt_count=job.attempt_count,
        )
        session.commit()
        return claim


def recover_expired_jobs(
    *,
    now: datetime | None = None,
) -> RecoveryResult:
    """Requeue expired claims or fail them when their retry limit is reached."""
    max_attempts = configured_max_attempts()
    if max_attempts < 1:
        raise ValueError("Maximum attempts must be at least one.")
    recovery_time = now if now is not None else func.clock_timestamp()
    retried = 0
    failed = 0
    with session_scope() as session:
        expired_jobs = session.scalars(
            select(ProcessingJobModel)
            .where(
                ProcessingJobModel.status == "processing",
                ProcessingJobModel.lease_expires_at <= recovery_time,
            )
            .order_by(ProcessingJobModel.lease_expires_at, ProcessingJobModel.id)
            .with_for_update(skip_locked=True)
        ).all()
        for job in expired_jobs:
            job.claim_token = None
            job.lease_expires_at = None
            job.started_at = None
            job.updated_at = recovery_time
            if job.attempt_count >= max_attempts:
                job.status = "failed"
                job.completed_at = recovery_time
                job.next_attempt_at = None
                job.error_summary = (
                    f"Worker lease expired after {job.attempt_count} attempts."
                )[:MAX_ERROR_SUMMARY_LENGTH]
                failed += 1
            else:
                job.status = "pending"
                job.completed_at = None
                job.next_attempt_at = recovery_time + _retry_delay(
                    job.attempt_count
                )
                job.error_summary = (
                    f"Worker lease expired; attempt {job.attempt_count} "
                    f"of {max_attempts}."
                )[:MAX_ERROR_SUMMARY_LENGTH]
                retried += 1
        session.commit()
    return RecoveryResult(retried=retried, failed=failed)


def renew_job_lease(
    claim: ClaimedJob,
    *,
    lease_duration: timedelta = DEFAULT_LEASE_DURATION,
    now: datetime | None = None,
) -> bool:
    """Extend a still-valid lease only for the job's current claim token."""
    _validate_lease_duration(lease_duration)
    renewed_at = now if now is not None else func.clock_timestamp()
    with session_scope() as session:
        result = session.execute(
            update(ProcessingJobModel)
            .where(
                ProcessingJobModel.id == claim.job_id,
                ProcessingJobModel.version_id == claim.version_id,
                ProcessingJobModel.status == "processing",
                ProcessingJobModel.claim_token == claim.claim_token,
                ProcessingJobModel.lease_expires_at > renewed_at,
            )
            .values(
                lease_expires_at=renewed_at + lease_duration,
                updated_at=renewed_at,
            )
        )
        session.commit()
        return result.rowcount == 1


def _owned_processing_job(
    session: Session,
    claim: ClaimedJob,
    *,
    now: datetime | None = None,
) -> ProcessingJobModel | None:
    current_time = now if now is not None else func.clock_timestamp()
    return session.scalar(
        select(ProcessingJobModel)
        .where(
            ProcessingJobModel.id == claim.job_id,
            ProcessingJobModel.version_id == claim.version_id,
            ProcessingJobModel.status == "processing",
            ProcessingJobModel.claim_token == claim.claim_token,
            ProcessingJobModel.lease_expires_at > current_time,
        )
        .with_for_update()
    )


def persist_page_results(
    session: Session,
    claim: ClaimedJob,
    pages: Sequence[PageExtractionResult],
    *,
    now: datetime | None = None,
) -> bool:
    """Upsert pages in the caller's transaction after locking a valid claim."""
    if not pages:
        raise ValueError("Extraction returned no page results.")
    owned_job = _owned_processing_job(session, claim, now=now)
    if owned_job is None:
        return False

    values = []
    for page in pages:
        if page.status not in PAGE_STATUSES:
            raise ValueError("Extraction returned an unsupported page status.")
        values.append(
            {
                "version_id": claim.version_id,
                "page_number": page.page_number,
                "extracted_text": page.extracted_text,
                "status": page.status,
                "error_description": page.error_description,
            }
        )

    insert_statement = postgresql_insert(ExtractedPageModel).values(values)
    upsert_statement = insert_statement.on_conflict_do_update(
        constraint="uq_extracted_pages_version_page",
        set_={
            "extracted_text": insert_statement.excluded.extracted_text,
            "status": insert_statement.excluded.status,
            "error_description": insert_statement.excluded.error_description,
        },
    )
    session.execute(upsert_statement)
    return True


def complete_job(
    claim: ClaimedJob,
    pages: Sequence[PageExtractionResult],
) -> bool:
    """Persist all pages and complete the job atomically for its current owner."""
    with session_scope() as session:
        if not persist_page_results(session, claim, pages):
            session.rollback()
            return False
        completed_at = func.clock_timestamp()
        result = session.execute(
            update(ProcessingJobModel)
            .where(
                ProcessingJobModel.id == claim.job_id,
                ProcessingJobModel.version_id == claim.version_id,
                ProcessingJobModel.status == "processing",
                ProcessingJobModel.claim_token == claim.claim_token,
                ProcessingJobModel.lease_expires_at > func.clock_timestamp(),
            )
            .values(
                status="completed",
                completed_at=completed_at,
                lease_expires_at=None,
                next_attempt_at=None,
                claim_token=None,
                error_summary=None,
                updated_at=completed_at,
            )
        )
        if result.rowcount != 1:
            session.rollback()
            return False
        session.commit()
        return True


def _safe_error_summary(error: Exception) -> str:
    return f"Processing failed ({type(error).__name__})."[
        :MAX_ERROR_SUMMARY_LENGTH
    ]


def handle_processing_failure(
    claim: ClaimedJob,
    error: Exception,
    *,
    now: datetime | None = None,
) -> bool:
    """Retry or fail a job only while this worker still owns a valid lease."""
    max_attempts = configured_max_attempts()
    failed_at = now if now is not None else func.clock_timestamp()
    terminal = claim.attempt_count >= max_attempts
    values = {
        "status": "failed" if terminal else "pending",
        "claim_token": None,
        "lease_expires_at": None,
        "started_at": None,
        "completed_at": failed_at if terminal else None,
        "next_attempt_at": (
            None
            if terminal
            else failed_at + _retry_delay(claim.attempt_count)
        ),
        "updated_at": failed_at,
        "error_summary": _safe_error_summary(error),
    }
    with session_scope() as session:
        result = session.execute(
            update(ProcessingJobModel)
            .where(
                ProcessingJobModel.id == claim.job_id,
                ProcessingJobModel.version_id == claim.version_id,
                ProcessingJobModel.status == "processing",
                ProcessingJobModel.claim_token == claim.claim_token,
                ProcessingJobModel.lease_expires_at > failed_at,
            )
            .values(**values)
        )
        session.commit()
        return result.rowcount == 1


def _resolve_managed_file(claim: ClaimedJob, storage_dir: Path) -> Path:
    if not claim.storage_path:
        raise ManagedFileMissingError("Document version has no managed file.")
    try:
        return resolve_import_path(Path(claim.storage_path), storage_dir)
    except FileNotFoundError as error:
        raise ManagedFileMissingError(
            "The managed document file is missing."
        ) from error
    except (OSError, StorageError, ValueError) as error:
        raise UnsafeManagedPathError(
            "The managed document path is unsafe."
        ) from error


@contextmanager
def _lease_heartbeat(
    claim: ClaimedJob,
    lease_duration: timedelta,
) -> Generator[threading.Event, None, None]:
    stop_event = threading.Event()
    claim_lost = threading.Event()
    interval = lease_duration.total_seconds() / 3

    def renew_until_stopped() -> None:
        while not stop_event.wait(interval):
            try:
                if not renew_job_lease(claim, lease_duration=lease_duration):
                    claim_lost.set()
                    return
            except Exception as error:
                logger.error(
                    "Lease renewal for job %d failed (%s).",
                    claim.job_id,
                    type(error).__name__,
                )
                claim_lost.set()
                return

    heartbeat = threading.Thread(
        target=renew_until_stopped,
        name=f"document-job-{claim.job_id}-lease",
        daemon=True,
    )
    heartbeat.start()
    try:
        yield claim_lost
    finally:
        stop_event.set()
        heartbeat.join(timeout=HEARTBEAT_SHUTDOWN_TIMEOUT_SECONDS)
        if heartbeat.is_alive():
            claim_lost.set()
            logger.error(
                "Lease heartbeat for job %d did not stop before its timeout.",
                claim.job_id,
            )


def process_claimed_job(
    claim: ClaimedJob,
    *,
    storage_dir: Path = STORAGE_DIR,
    lease_duration: timedelta = DEFAULT_LEASE_DURATION,
    extractor: DocumentExtractor | None = None,
) -> bool:
    """Extract a claimed document without holding a database transaction open."""
    _validate_lease_duration(lease_duration)
    configured_max_attempts()
    page_extractor = extractor or extract_document_pages
    try:
        managed_file = _resolve_managed_file(claim, storage_dir)
        with _lease_heartbeat(claim, lease_duration) as claim_lost:
            pages = page_extractor(managed_file, import_dir=storage_dir)
        if claim_lost.is_set():
            logger.warning("Processing job %d lost its lease.", claim.job_id)
            return False
        if not complete_job(claim, pages):
            logger.info("Processing job %d no longer owns its claim.", claim.job_id)
            return False
        logger.info("Completed document processing job %d.", claim.job_id)
        return True
    except Exception as error:
        updated = handle_processing_failure(
            claim,
            error,
        )
        if updated:
            logger.warning(
                "Processing job %d failed (%s); retry or failure state recorded.",
                claim.job_id,
                type(error).__name__,
            )
        else:
            logger.info(
                "Processing job %d failed after its claim was no longer valid.",
                claim.job_id,
            )
        return False


def run_worker(
    *,
    once: bool = False,
    poll_interval: float = DEFAULT_POLL_INTERVAL,
    max_jobs: int | None = None,
    lease_duration: timedelta = DEFAULT_LEASE_DURATION,
    stop_event: threading.Event | None = None,
    storage_dir: Path = STORAGE_DIR,
) -> int:
    """Recover stale jobs and process work until stopped or the limit is reached."""
    if not math.isfinite(poll_interval) or poll_interval <= 0:
        raise ValueError("Poll interval must be greater than zero.")
    if max_jobs is not None and max_jobs < 1:
        raise ValueError("Maximum jobs must be at least one.")
    _validate_job_options(
        lease_duration=lease_duration,
        max_attempts=configured_max_attempts(),
    )
    stopping = stop_event or threading.Event()
    processed = 0
    while not stopping.is_set():
        recovery = recover_expired_jobs()
        if recovery.retried or recovery.failed:
            logger.info(
                "Recovered expired jobs: retried=%d failed=%d.",
                recovery.retried,
                recovery.failed,
            )
        claim = claim_pending_job(lease_duration=lease_duration)
        if claim is None:
            if once:
                break
            stopping.wait(poll_interval)
            continue

        process_claimed_job(
            claim,
            storage_dir=storage_dir,
            lease_duration=lease_duration,
        )
        processed += 1
        if once or (max_jobs is not None and processed >= max_jobs):
            break
    return processed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Process pending document-extraction jobs from PostgreSQL.",
        epilog=(
            f"Retry limits are shared through "
            f"{MAX_ATTEMPTS_ENVIRONMENT_VARIABLE} (default: "
            f"{DEFAULT_MAX_ATTEMPTS})."
        ),
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Process at most one available job and exit.",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=DEFAULT_POLL_INTERVAL,
        metavar="SECONDS",
        help=f"Wait between empty polls (default: {DEFAULT_POLL_INTERVAL:g}).",
    )
    parser.add_argument(
        "--max-jobs",
        type=int,
        help="Exit after processing this many claimed jobs.",
    )
    parser.add_argument(
        "--lease-seconds",
        type=float,
        default=DEFAULT_LEASE_DURATION.total_seconds(),
        metavar="SECONDS",
        help=(
            "Lease duration for claimed jobs (minimum: "
            f"{MIN_LEASE_DURATION.total_seconds():g} seconds)."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not math.isfinite(args.poll_interval) or args.poll_interval <= 0:
        parser.error("--poll-interval must be greater than zero.")
    if args.max_jobs is not None and args.max_jobs < 1:
        parser.error("--max-jobs must be at least one.")
    if not math.isfinite(args.lease_seconds):
        parser.error("--lease-seconds must be a finite number.")
    try:
        _validate_job_options(
            lease_duration=timedelta(seconds=args.lease_seconds),
            max_attempts=configured_max_attempts(),
        )
    except ValueError as error:
        parser.error(str(error))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        count = run_worker(
            once=args.once,
            poll_interval=args.poll_interval,
            max_jobs=args.max_jobs,
            lease_duration=timedelta(seconds=args.lease_seconds),
        )
    except KeyboardInterrupt:
        logger.info("Worker stopped.")
    else:
        logger.info("Worker exiting after processing %d job(s).", count)


if __name__ == "__main__":
    main()
