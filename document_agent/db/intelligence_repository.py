"""Authorized version intelligence, durable claims, and bounded backfill."""

import json
import secrets
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Literal

from pydantic import ValidationError
from sqlalchemy import String, and_, cast, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session
from sqlalchemy.sql.elements import ColumnElement

from document_agent.db.database import session_context, session_scope
from document_agent.db.db_models import (
    DocumentIntelligenceModel as Intelligence,
    DocumentModel,
    ExtractedPageModel,
    VersionModel,
)
from document_agent.db.postgres_catalogue import (
    OwnedVersionPages,
    PersistedPage,
    open_owned_version_pages,
    owned_document_filters,
)
from document_agent.processing.contextual_index import build_contextual_index
from document_agent.processing.document_profile import (
    PROFILE_PRODUCER_REVISION,
    PROFILE_SCHEMA_REVISION,
    DocumentIntelligenceProfile,
    DocumentProfileRequest,
    SourceEvidence,
)
from document_agent.processing.document_understanding import source_content_fingerprint
from document_agent.processing.source_evidence import contains_source_literal
from document_agent.processing.worker_runtime import retry_delay, validate_lease


MAX_BACKFILL_BATCH = 200
_RECOVERY_BATCH = 100
# Match the whitespace definition used by the Phase 2 engine's str.isspace().
_WHITESPACE = "\t\n\v\f\r\x1c\x1d\x1e\x1f \x85\xa0\u1680" + "".join(
    chr(point) for point in range(0x2000, 0x200B)
) + "\u2028\u2029\u202f\u205f\u3000"
_QUEUED = ("pending", "stale")
_PUBLICATION_FIELDS = {
    "profile": None,
    "schema_revision": None,
    "producer_revision": None,
    "source_fingerprint": None,
    "coverage_status": None,
    "search_vector": None,
    "search_metadata": None,
}
_RELEASE_CLAIM = {"claim_token": None, "lease_expires_at": None}


@dataclass(frozen=True)
class IntelligenceClaim:
    request: DocumentProfileRequest
    token: str = field(repr=False)
    attempt: int
    queue_age_seconds: float


@dataclass(frozen=True)
class IntelligenceState:
    document_id: int
    version_id: int
    status: str
    freshness: Literal["current", "stale", "unavailable"]
    requires_extraction: bool
    completed_at: datetime | None
    failure_reason: str | None
    profile: DocumentIntelligenceProfile | None = field(repr=False)


@dataclass
class BackfillReport:
    examined: int = 0
    eligible: int = 0
    scheduled: int = 0
    already_current: int = 0
    already_queued: int = 0
    skipped: int = 0
    requires_extraction: int = 0
    no_usable_content: int = 0
    next_after_version_id: int | None = None


def _owned_version() -> ColumnElement[bool]:
    return DocumentModel.id == VersionModel.document_id


def current_publication() -> ColumnElement[bool]:
    """Predicates shared by contextual discovery and exact-version reads."""
    return and_(
        Intelligence.owner_id == DocumentModel.owner_id,
        Intelligence.status.in_(("completed", "no_usable_content")),
        Intelligence.schema_revision == PROFILE_SCHEMA_REVISION,
        Intelligence.producer_revision == PROFILE_PRODUCER_REVISION,
        Intelligence.source_fingerprint.is_not(None),
        Intelligence.profile["document_id"].astext == cast(DocumentModel.id, String),
        Intelligence.profile["version_id"].astext == cast(VersionModel.id, String),
        Intelligence.profile["schema_revision"].astext == str(PROFILE_SCHEMA_REVISION),
        Intelligence.profile["producer_revision"].astext == PROFILE_PRODUCER_REVISION,
        Intelligence.profile["source_fingerprint"].astext == Intelligence.source_fingerprint,
        Intelligence.profile["coverage"]["status"].astext == Intelligence.coverage_status,
    )


def _has_pages(*, readable: bool = False) -> ColumnElement[bool]:
    query = select(ExtractedPageModel.version_id).where(
        ExtractedPageModel.version_id == VersionModel.id
    )
    if readable:
        query = query.where(
            ExtractedPageModel.status.in_(("extracted", "ocr_extracted")),
            func.btrim(ExtractedPageModel.extracted_text, _WHITESPACE) != "",
        )
    return query.correlate(VersionModel).exists()


def _queue_version(
    session: Session,
    version_id: int,
    owner_id: int,
    *,
    readable: bool,
    replace_if: ColumnElement[bool],
) -> bool:
    queued_at = func.clock_timestamp()
    values = dict(
        owner_id=owner_id,
        status="pending" if readable else "no_usable_content",
        attempt_count=0,
        queued_at=queued_at,
        started_at=None,
        completed_at=None if readable else queued_at,
        next_attempt_at=queued_at if readable else None,
        failure_reason=None,
        **_RELEASE_CLAIM,
        **_PUBLICATION_FIELDS,
    )
    statement = insert(Intelligence).values(version_id=version_id, **values).on_conflict_do_update(
        index_elements=[Intelligence.version_id],
        set_=values,
        where=or_(Intelligence.owner_id != owner_id, replace_if),
    ).returning(Intelligence.version_id)
    return session.execute(statement).scalar_one_or_none() is not None


def schedule_extracted_version(session: Session, version_id: int) -> None:
    """Schedule in the extraction transaction, after its pages are persisted."""
    row = session.execute(
        select(DocumentModel.owner_id, _has_pages(readable=True).label("readable"))
        .select_from(VersionModel)
        .join(DocumentModel, _owned_version())
        .where(VersionModel.id == version_id, DocumentModel.owner_id.is_not(None))
    ).one_or_none()
    if row is not None:
        _queue_version(
            session, version_id, row.owner_id, readable=row.readable,
            replace_if=and_(Intelligence.status == "stale", not row.readable),
        )


def _validated_publication(record, document_id: int, version_id: int) -> DocumentIntelligenceProfile | None:
    try:
        profile = DocumentIntelligenceProfile.model_validate_json(json.dumps(record.profile))
    except ValidationError:
        return None
    if (
        profile.document_id == document_id
        and profile.version_id == version_id
        and profile.source_fingerprint == record.source_fingerprint
        and profile.coverage.status == record.coverage_status
    ):
        return profile
    return None


def get_version_intelligence(
    request: DocumentProfileRequest, *, session: Session | None = None,
    collection_id: int | None = None,
    file_types: tuple[str, ...] = (),
    exclude_archived: bool = False,
) -> IntelligenceState | None:
    """Read one authorized version's lifecycle and any current profile."""
    with session_context(session) as active_session:
        row = active_session.execute(
            select(Intelligence, current_publication().label("current"), _has_pages().label("has_pages"))
            .select_from(VersionModel)
            .join(DocumentModel, _owned_version())
            .outerjoin(Intelligence, Intelligence.version_id == VersionModel.id)
            .where(
                *owned_document_filters(
                    request.owner_id, collection_id=collection_id, file_types=file_types,
                    exclude_archived=exclude_archived,
                ),
                DocumentModel.id == request.document_id,
                VersionModel.id == request.version_id,
            )
        ).one_or_none()
        if row is None:
            return None
        record, current, has_pages = row
        if record is None or record.owner_id != request.owner_id:
            return IntelligenceState(
                request.document_id, request.version_id, "not_scheduled",
                "unavailable", not has_pages, None, None, None,
            )
        status = record.status
        profile = None
        freshness = "unavailable"
        if current:
            profile = _validated_publication(record, request.document_id, request.version_id)
            if profile is not None:
                freshness = "current"
        if status == "stale" or (record.profile is not None and profile is None):
            freshness, status = "stale", "stale"
        return IntelligenceState(
            request.document_id, request.version_id, status, freshness, not has_pages,
            record.completed_at, record.failure_reason, profile,
        )


def schedule_intelligence_backfill(
    *,
    owner_id: int | None = None,
    limit: int = 50,
    after_version_id: int = 0,
    dry_run: bool = True,
    retry_failed: bool = False,
) -> BackfillReport:
    """Visit a bounded version-ID page. An omitted owner is for operator use."""
    if type(limit) is not int or not 1 <= limit <= MAX_BACKFILL_BATCH:
        raise ValueError(f"Backfill limit must be between 1 and {MAX_BACKFILL_BATCH}.")
    if type(after_version_id) is not int or after_version_id < 0:
        raise ValueError("The backfill cursor must be a nonnegative integer.")
    if owner_id is not None and (type(owner_id) is not int or owner_id < 1):
        raise ValueError("Owner ID must be a positive integer.")

    scope = [
        VersionModel.id > after_version_id,
        DocumentModel.owner_id.is_not(None),
    ]
    if owner_id is not None:
        scope.append(DocumentModel.owner_id == owner_id)
    statement = (
        select(
            VersionModel.id, DocumentModel.id.label("document_id"), DocumentModel.owner_id, Intelligence.status,
            Intelligence.owner_id.label("job_owner"), current_publication().label("current"),
            Intelligence.profile, Intelligence.source_fingerprint, Intelligence.coverage_status,
            _has_pages().label("has_pages"), _has_pages(readable=True).label("readable"),
        )
        .select_from(VersionModel)
        .join(DocumentModel, _owned_version())
        .outerjoin(Intelligence, Intelligence.version_id == VersionModel.id)
        .where(*scope)
        .order_by(VersionModel.id)
        .limit(limit)
    )
    report = BackfillReport()
    with session_scope() as session:
        if not dry_run:
            ids = session.scalars(
                select(VersionModel.id).join(DocumentModel, _owned_version()).where(*scope)
                .order_by(VersionModel.id).limit(limit).with_for_update(of=VersionModel, key_share=True)
            ).all()
            # Read source and job state in a new snapshot after waiting for any
            # concurrent source writers to release the parent locks.
            statement = statement.where(VersionModel.id.in_(ids))
        rows = session.execute(statement).all()
        for row in rows:
            report.examined += 1
            status = row.status if row.job_owner == row.owner_id else None
            profile = _validated_publication(row, row.document_id, row.id) if row.current else None
            if not row.has_pages:
                report.requires_extraction += 1
            elif status in {"pending", "processing", "stale"}:
                report.already_queued += 1
            elif profile is not None and status == "completed" and not (
                retry_failed and profile.coverage.failures
            ):
                report.already_current += 1
            elif not row.readable:
                report.no_usable_content += 1
                report.skipped += 1
                if not dry_run and status != "no_usable_content":
                    _queue_version(
                        session, row.id, row.owner_id, readable=False,
                        replace_if=Intelligence.status.in_(("completed", "failed")),
                    )
            elif status == "failed" and not retry_failed:
                report.skipped += 1
            else:
                report.eligible += 1
                if not dry_run and _queue_version(
                    session, row.id, row.owner_id, readable=True,
                    replace_if=Intelligence.status == status,
                ):
                    report.scheduled += 1
        if not dry_run:
            session.commit()
    if len(rows) == limit:
        report.next_after_version_id = rows[-1].id
    return report


def claim_intelligence_job(
    *, lease_duration: timedelta, max_attempts: int,
) -> IntelligenceClaim | None:
    """Lock and claim a single eligible owned version, then release the session."""
    validate_lease(lease_duration)
    if max_attempts < 1:
        raise ValueError("Maximum attempts must be positive.")
    now = func.clock_timestamp()
    with session_scope() as session:
        row = session.execute(
            select(Intelligence, DocumentModel.id, now.label("claimed_at"))
            .select_from(Intelligence)
            .join(VersionModel, VersionModel.id == Intelligence.version_id)
            .join(DocumentModel, _owned_version())
            .where(
                Intelligence.status.in_(_QUEUED),
                Intelligence.next_attempt_at <= now,
                Intelligence.attempt_count < max_attempts,
                _has_pages(),
                Intelligence.owner_id == DocumentModel.owner_id,
            )
            .order_by(Intelligence.next_attempt_at, Intelligence.version_id)
            .limit(1)
            .with_for_update(of=Intelligence, skip_locked=True)
        ).one_or_none()
        if row is None:
            return None
        job, document_id, claimed_at = row
        request = DocumentProfileRequest(
            document_id=document_id, version_id=job.version_id, owner_id=job.owner_id,
        )
        job.status = "processing"
        job.attempt_count += 1
        job.started_at = claimed_at
        job.next_attempt_at = None
        job.claim_token = secrets.token_urlsafe(32)
        job.lease_expires_at = claimed_at + lease_duration
        job.failure_reason = None
        claim = IntelligenceClaim(
            request, job.claim_token, job.attempt_count,
            max(0.0, (claimed_at - job.queued_at).total_seconds()),
        )
        session.commit()
        return claim


def _claim_predicate(claim: IntelligenceClaim) -> ColumnElement[bool]:
    return and_(
        Intelligence.version_id == claim.request.version_id,
        Intelligence.owner_id == claim.request.owner_id,
        Intelligence.status == "processing",
        Intelligence.claim_token == claim.token,
        Intelligence.lease_expires_at > func.clock_timestamp(),
    )


def renew_intelligence_lease(claim: IntelligenceClaim, *, lease_duration: timedelta) -> bool:
    validate_lease(lease_duration)
    with session_scope() as session:
        result = session.execute(
            update(Intelligence).where(_claim_predicate(claim))
            .values(lease_expires_at=func.clock_timestamp() + lease_duration)
        )
        session.commit()
        return result.rowcount == 1


def _failed_values(
    reason: str, *, attempt: int, retry: bool, now, retry_after: timedelta = timedelta(),
) -> dict:
    return dict(
        status="pending" if retry else "failed",
        started_at=None,
        completed_at=None if retry else now,
        next_attempt_at=now + max(retry_delay(attempt), retry_after) if retry else None,
        failure_reason=reason,
        **_RELEASE_CLAIM,
    )


def fail_intelligence_job(
    claim: IntelligenceClaim, *, reason: str, retryable: bool, max_attempts: int,
    retry_after: timedelta = timedelta(),
) -> bool:
    """Release a valid claim and either schedule a retry or record failure."""
    with session_scope() as session:
        result = session.execute(
            update(Intelligence).where(_claim_predicate(claim)).values(**_failed_values(
                reason, attempt=claim.attempt, retry=retryable and claim.attempt < max_attempts,
                now=func.clock_timestamp(), retry_after=retry_after,
            ))
        )
        session.commit()
        return result.rowcount == 1


def defer_intelligence_job(
    claim: IntelligenceClaim, *, reason: str, retry_after: timedelta,
) -> bool:
    """Release a valid claim and restore the attempt consumed when claiming it."""
    with session_scope() as session:
        result = session.execute(
            update(Intelligence).where(_claim_predicate(claim)).values(
                **_failed_values(reason, attempt=claim.attempt, retry=True, now=func.clock_timestamp(),
                                 retry_after=retry_after),
                attempt_count=Intelligence.attempt_count - 1,
            )
        )
        session.commit()
        return result.rowcount == 1


def recover_intelligence_jobs(*, max_attempts: int) -> tuple[int, int]:
    """Recover up to one bounded page of expired or exhausted jobs."""
    with session_scope() as session:
        now = session.scalar(select(func.clock_timestamp()))
        jobs = session.scalars(
            select(Intelligence)
            .where(or_(
                and_(Intelligence.status == "processing", Intelligence.lease_expires_at <= now),
                and_(Intelligence.status.in_(_QUEUED), Intelligence.attempt_count >= max_attempts),
            ))
            .order_by(func.coalesce(Intelligence.lease_expires_at, Intelligence.next_attempt_at),
                      Intelligence.version_id)
            .limit(_RECOVERY_BATCH)
            .with_for_update(skip_locked=True)
        ).all()
        retried = 0
        for job in jobs:
            retry = job.attempt_count < max_attempts
            reason = "lease_expired" if job.status == "processing" else "attempts_exhausted"
            for key, value in _failed_values(
                reason, attempt=job.attempt_count, retry=retry, now=now,
            ).items():
                setattr(job, key, value)
            retried += int(retry)
        session.commit()
        return retried, len(jobs) - retried


PublicationOutcome = Literal["published", "claim_lost", "source_changed", "invalid_profile"]


def publish_intelligence(
    claim: IntelligenceClaim, profile: DocumentIntelligenceProfile,
) -> PublicationOutcome:
    """Atomically replace profile and index after authorizing and checking the source."""
    request = claim.request
    try:
        profile = DocumentIntelligenceProfile.model_validate_json(profile.model_dump_json())
    except ValidationError:
        return "invalid_profile"
    if (
        profile.document_id != request.document_id or profile.version_id != request.version_id
        or profile.coverage.status == "failed" or profile.coverage.failures
    ):
        return "invalid_profile"
    indexed = profile.coverage.status != "no_usable_content"
    index = build_contextual_index(profile) if indexed else None
    anchors: dict[int, list[tuple[SourceEvidence, str | None]]] = defaultdict(list)
    for evidence in profile.supporting_evidence:
        anchors[evidence.page_number].append((evidence, None))
    for fact in profile.key_facts:
        anchors[fact.evidence.page_number].append((fact.evidence, fact.value))
    invalid_evidence = False

    def checked_pages(pages: Iterator[PersistedPage]) -> Iterator[PersistedPage]:
        nonlocal invalid_evidence
        for page in pages:
            text = page.text or ""
            for anchor, value in anchors.pop(page.page_number, ()):
                start, end = anchor.start_offset, anchor.end_offset
                if (
                    page.status not in {"extracted", "ocr_extracted"} or text[start:end] != anchor.quote
                    or value is not None and not contains_source_literal(
                        anchor.quote, value, before=text[max(0, start - 2):start], after=text[end:end + 2],
                    )
                ):
                    invalid_evidence = True
            yield page

    with session_scope() as session:
        # Page source triggers take the same parent lock. A concurrent page
        # writer either commits first or invalidates this publication at commit.
        owned = session.scalar(
            select(DocumentModel.id).where(
                DocumentModel.id == request.document_id, DocumentModel.owner_id == request.owner_id,
            ).with_for_update(read=True)
        )
        if owned is None:
            return "claim_lost"
        version = session.scalar(
            select(VersionModel.id).where(
                VersionModel.id == request.version_id, VersionModel.document_id == owned,
            ).with_for_update(key_share=True)
        )
        if version is None or session.scalar(
            select(Intelligence.version_id).where(_claim_predicate(claim))
        ) is None:
            return "claim_lost"

        with open_owned_version_pages(
            request.document_id, version_id=request.version_id, owner_id=request.owner_id,
            session=session,
        ) as source:
            if source is None:
                return "claim_lost"
            fingerprint = source_content_fingerprint(OwnedVersionPages(
                page_count=source.page_count, pages=checked_pages(source.pages),
            ))
        if fingerprint != profile.source_fingerprint:
            return "source_changed"
        if invalid_evidence or anchors:
            return "invalid_profile"

        result = session.execute(
            update(Intelligence).where(_claim_predicate(claim)).values(
                status="completed" if indexed else "no_usable_content",
                completed_at=func.clock_timestamp(),
                profile=profile.model_dump(mode="json"),
                schema_revision=profile.schema_revision,
                producer_revision=profile.producer_revision,
                source_fingerprint=fingerprint,
                coverage_status=profile.coverage.status,
                search_vector=index.vector() if index is not None else None,
                search_metadata=index.metadata if index is not None else None,
                **_RELEASE_CLAIM,
            )
        )
        session.commit()
        return "published" if result.rowcount == 1 else "claim_lost"
