"""Bounded execution of validated research plans. No public run infrastructure."""

import hashlib
import hmac
import math
import re
import secrets
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from collections import deque
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

from pydantic import ValidationError
from sqlalchemy import delete, select
from sqlalchemy.exc import SQLAlchemyError

from document_agent.auth import AuthenticatedPrincipal
from document_agent.db.database import DatabaseConfigurationError, session_scope
from document_agent.db.db_models import ResearchContinuationModel
from document_agent.db.postgres_catalogue import PostgresCatalogueError
from document_agent.documents.catalogue import CatalogueError
from document_agent.processing import llm_client
from document_agent.processing.contextual_index import normalize_index_value
from document_agent.processing.field_semantics import normalize_field_label
from document_agent.processing.document_profile import Classification, DocumentIntelligenceProfile, LogicalSection, SourceEvidence
from document_agent.processing.dynamic_extraction import (
    ExtractionBatch, add_context, extract_information, fitting_slices, record_identity,
)
from document_agent.processing.research_activity import check_research_cancelled, report_research_activity
from document_agent.processing.research_plan import (
    ResearchPlan, SelectedVersion, _structured_eligible, classification_lookup, targeted_scalar_lookup,
)
from document_agent.processing.research_result import (
    BudgetReason, IssueCode, ResearchCell, ResearchContinuation, ResearchCoverage, ResearchEvent,
    ResearchIssue, ResearchOperationResult, ResearchRecord, ResearchResult, ResearchStatistics,
    ResearchTarget, RunStatus, SourcedValue,
)
from document_agent.processing.research_tools import (
    ManifestSeal, PageSlice, ResearchDeadline, ResearchTools, SourceStamp, target_key,
)
from document_agent.processing.source_evidence import standalone_literal
from document_agent.processing.structured_operations import (
    execute_structured_operations, filter_record, normalize_value, sort_records,
)
from document_agent.processing.research_state_codec import decode_state, encode_state

if TYPE_CHECKING:
    from document_agent.processing.answer_generation import AssociationDecision


# Keep exhaustive identifier listings resumable across many small batches.
# The evidence and record ceilings remain explicit hard bounds for one run.
_MAX_BATCHES = 60
_MAX_VERSIONS = 1_000
_MAX_RECORDS = 4_000
_MAX_EVIDENCE = 1_000
_MAX_ISSUES = 250
_MAX_STORED_RUNS = 16
_RUN_LIFETIME_SECONDS = 1_800
_CHUNK_CHARACTERS = 2_400
_OVERLAP = 140
_STORAGE_ERRORS = (SQLAlchemyError, DatabaseConfigurationError, PostgresCatalogueError, CatalogueError)


class ResearchExecutionError(RuntimeError):
    """A plan or continuation cannot be admitted to research."""

    def __init__(self, code: IssueCode):
        self.code = code
        super().__init__(f"Cannot execute research ({code}).")


class _StopBatch(Exception):
    def __init__(self, reason: BudgetReason):
        self.reason = reason


class _Invalidated(Exception):
    def __init__(self, reason: IssueCode):
        self.reason = reason


class _RetryBatch(Exception):
    """A transient provider error paused work at the same canonical position."""


class _StopResearch(Exception):
    """A permanent extraction error prevents starting further provider work."""


@dataclass
class _Document:
    target: ResearchTarget
    stamp: SourceStamp | None = None
    page: int = 1
    offset: int = 0
    pages: dict[int, str] = field(default_factory=dict)
    membership: dict[int, set[str]] = field(default_factory=dict)
    membership_evidence: dict[tuple[int, str], SourceEvidence] = field(default_factory=dict)
    record_ids: set[str] = field(default_factory=set)
    profile_checked: bool = False
    knowledge_checked: bool = False
    used_profile: bool = False
    used_knowledge: bool = False
    saved_fields: set[str] = field(default_factory=set)
    unavailable: bool = False
    extraction_incomplete: bool = False
    finished: bool = False
    failures_at_cursor: int = 0
    tail: PageSlice | None = None
    priority_page: int | None = None
    loaded_window: tuple[tuple, tuple[PageSlice, ...]] | None = None


@dataclass
class _Run:
    plan: ResearchPlan
    fingerprint: str
    research_id: str = field(default_factory=lambda: secrets.token_hex(16))
    created: float = field(default_factory=time.monotonic)
    started: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    batches: int = 0
    ceilings: tuple[int, int] | None = None
    seal: ManifestSeal | None = None
    selection: tuple[SelectedVersion, ...] | None = None
    named_order: tuple[int, ...] = ()
    ranked: dict[tuple[int, int], set[int]] = field(default_factory=dict)
    priorities: set[tuple[int, int]] = field(default_factory=set)
    prioritized: bool = False
    discovered: bool = False
    searched: bool = False
    references_resolved: bool = False
    cursor: tuple[int, int] = (0, 0)
    pending: deque[ResearchTarget] = field(default_factory=deque)
    documents: dict[tuple[int, int], _Document] = field(default_factory=dict)
    current: _Document | None = None
    records: dict[str, ResearchRecord] = field(default_factory=dict)
    evidence: set[SourceEvidence] = field(default_factory=set)
    issues: list[ResearchIssue] = field(default_factory=list)
    issue_count: int = 0
    enumeration_finished: bool = False
    run_limited: bool = False
    provider_stopped: bool = False
    projected: bool = False
    ordered_records: tuple[ResearchRecord, ...] = ()
    operations: tuple[ResearchOperationResult, ...] = ()
    result_offset: int = 0
    saw_dynamic_extraction: bool = False
    narrative_sampled: bool = False
    association_reviews: dict[object, "AssociationDecision"] = field(default_factory=dict)
    checkpoint_token: str | None = None

    def issue(
        self, code: IssueCode, document: _Document | None = None, *,
        page: int | None = None, retryable: bool = False,
    ) -> None:
        target = document.target if document else None
        self.issue_count += 1
        if len(self.issues) < _MAX_ISSUES:
            self.issues.append(ResearchIssue(
                code=code, document_id=target.document_id if target else None,
                version_id=target.version_id if target else None, page_number=page, retryable=retryable,
            ))


@dataclass(frozen=True, repr=False)
class ResearchSnapshot:
    """Private in-process provenance and pre-pagination calculation inputs."""

    result_digest: str
    ceilings: tuple[int, int] | None
    seal: ManifestSeal | None
    selection: tuple[SelectedVersion, ...] | None
    stamps: tuple[tuple[tuple[int, int], SourceStamp], ...]
    source_complete: tuple[tuple[int, int], ...]
    manifest: tuple[ResearchTarget, ...]
    finished: tuple[ResearchTarget, ...]
    records: tuple[ResearchRecord, ...]
    operations: tuple[ResearchOperationResult, ...]
    evidence: tuple[SourceEvidence, ...]
    narrative_sampled: bool
    membership: tuple[tuple[int, str, SourceEvidence], ...]
    reference_order: tuple[int, ...]
    started: datetime
    created: float
    association_reviews: dict[object, "AssociationDecision"] = field(default_factory=dict)


def research_snapshot(result: ResearchResult) -> ResearchSnapshot | None:
    """Accept a research-engine result object whose public fields are unchanged."""
    snapshot = result.__dict__.get("_research_snapshot")
    if not isinstance(snapshot, ResearchSnapshot):
        return None
    digest = hashlib.sha256(result.model_dump_json().encode()).hexdigest()
    return snapshot if hmac.compare_digest(snapshot.result_digest, digest) else None


@dataclass
class _Batch:
    plan: ResearchPlan
    started: float = field(default_factory=time.monotonic)
    steps: set[str] = field(default_factory=set)
    documents: set[int] = field(default_factory=set)
    pages: set[tuple[int, int]] = field(default_factory=set)
    events: list[ResearchEvent] = field(default_factory=list)
    calls: int = 0
    deferred: int = 0
    retry_after_seconds: int = 0
    proposed_records: int = 0
    accepted_records: int = 0
    evidence_rejections: int = 0
    merged_records: int = 0
    empty_extractions: int = 0
    reused_source_reads: int = 0
    reasons: list[BudgetReason] = field(default_factory=list)

    @property
    def deadline(self) -> float:
        return self.started + self.plan.budget.deadline_seconds

    def check(self) -> None:
        check_research_cancelled()
        if time.monotonic() >= self.deadline:
            raise _StopBatch("deadline")

    def event(self, kind, *, operation=None, version_id=None, count=None) -> None:
        at = datetime.now(timezone.utc)
        self.events.append(ResearchEvent(
            kind=kind, at=at, operation=operation, version_id=version_id, count=count,
        ))
        report_research_activity(kind, at=at, operation=operation, count=count)

    def step(self, operation: str) -> None:
        self.check()
        approved = {step.operation for step in self.plan.steps}
        # Canonical reads are required to validate ranked excerpts. One alternate
        # lexical search is the only extra discovery operation.
        if self.plan.strategy == "targeted" and "search_original_content" in approved:
            approved.add("read_pages")
        if self.plan.strategy in {"targeted", "combined"} and "search_original_content" in approved:
            approved.add("refine_original_search")
        if self.plan.strategy == "direct" and "read_pages" in approved:
            approved.add("read_version_profiles")
        if self.plan.strategy == "exhaustive" and "enumerate_authorized_versions" in approved:
            approved.update({"prioritize_contextual", "read_version_profiles"})
        if operation not in approved:
            raise ResearchExecutionError("invalid_plan")
        if operation in self.steps:
            return
        if len(self.steps) >= self.plan.budget.max_steps:
            raise _StopBatch("steps")
        self.steps.add(operation)
        self.event("operation", operation=operation)

    def document(self, document_id: int) -> None:
        if document_id not in self.documents and len(self.documents) >= self.plan.budget.documents_per_batch:
            raise _StopBatch("documents")
        self.documents.add(document_id)

    def page(self, version_id: int, page: int) -> None:
        if (version_id, page) not in self.pages and len(self.pages) >= self.plan.budget.max_pages:
            raise _StopBatch("pages")
        self.pages.add((version_id, page))

    def provider(self) -> None:
        self.check()
        if self.calls >= self.plan.budget.max_provider_calls:
            raise _StopBatch("provider_calls")


_RUNS: dict[str, _Run] = {}
_RUN_LOCK = threading.Lock()
_DURABLE_CHECKPOINTS: ContextVar[bool] = ContextVar("durable_research_checkpoints", default=False)


@contextmanager
def durable_continuation_checkpoints(enabled: bool):
    """Persist opaque execution cursors only for API runs configured as durable."""
    token = _DURABLE_CHECKPOINTS.set(enabled)
    try:
        yield
    finally:
        _DURABLE_CHECKPOINTS.reset(token)


def _prune_runs(now: float) -> None:
    for token, run in tuple(_RUNS.items()):
        if now - run.created >= _RUN_LIFETIME_SECONDS:
            del _RUNS[token]
    if _DURABLE_CHECKPOINTS.get():
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=_RUN_LIFETIME_SECONDS)
        try:
            with session_scope() as session, session.begin():
                session.execute(delete(ResearchContinuationModel).where(
                    ResearchContinuationModel.expires_at <= cutoff,
                ))
        except (DatabaseConfigurationError, SQLAlchemyError):
            pass


def _resume(
    plan: ResearchPlan, fingerprint: str, continuation: ResearchContinuation | None,
    *, presentation_only: bool = False,
) -> _Run:
    if continuation is None:
        return _Run(plan, fingerprint)
    if not isinstance(continuation, ResearchContinuation):
        raise ResearchExecutionError("invalid_continuation")
    with _RUN_LOCK:
        _prune_runs(time.monotonic())
        run = _RUNS.get(continuation.token)
        if run is None and _DURABLE_CHECKPOINTS.get():
            try:
                with session_scope() as session:
                    checkpoint = session.get(ResearchContinuationModel, continuation.token)
                if (checkpoint is not None and checkpoint.owner_id == plan.scope.owner_id
                        and checkpoint.plan_fingerprint == fingerprint
                        and checkpoint.expires_at > datetime.now(timezone.utc)):
                    restored = decode_state(checkpoint.state)
                    if isinstance(restored, _Run):
                        run = restored
                        run.checkpoint_token = continuation.token
            except (DatabaseConfigurationError, SQLAlchemyError, OSError, TypeError, ValueError):
                raise ResearchExecutionError("storage") from None
        if run is None or run.plan.scope.owner_id != plan.scope.owner_id or run.fingerprint != fingerprint:
            raise ResearchExecutionError("invalid_continuation")
        if presentation_only and not run.projected:
            raise ResearchExecutionError("invalid_continuation")
        _RUNS.pop(continuation.token, None)
        run.checkpoint_token = continuation.token
    return run


def discard_research_continuation(
    plan: ResearchPlan, continuation: ResearchContinuation,
) -> None:
    """Release abandoned process-local research state for the owning plan."""
    fingerprint = hashlib.sha256(plan.model_dump_json().encode()).hexdigest()
    with _RUN_LOCK:
        run = _RUNS.get(continuation.token)
        if run and run.plan.scope.owner_id == plan.scope.owner_id and run.fingerprint == fingerprint:
            del _RUNS[continuation.token]
        if _DURABLE_CHECKPOINTS.get():
            try:
                with session_scope() as session, session.begin():
                    checkpoint = session.get(ResearchContinuationModel, continuation.token)
                    if checkpoint is not None and checkpoint.owner_id == plan.scope.owner_id:
                        session.delete(checkpoint)
            except (DatabaseConfigurationError, SQLAlchemyError):
                pass


def _release_checkpoint(run: _Run) -> None:
    token = run.checkpoint_token
    if token is None or not _DURABLE_CHECKPOINTS.get():
        return
    try:
        with session_scope() as session, session.begin():
            checkpoint = session.get(ResearchContinuationModel, token)
            if checkpoint is not None and checkpoint.owner_id == run.plan.scope.owner_id:
                session.delete(checkpoint)
    except (DatabaseConfigurationError, SQLAlchemyError):
        pass
    run.checkpoint_token = None


def _save(run: _Run) -> ResearchContinuation | None:
    with _RUN_LOCK:
        now = time.monotonic()
        _prune_runs(now)
        if (
            len(_RUNS) >= _MAX_STORED_RUNS or run.batches >= _MAX_BATCHES
            or now - run.created >= _RUN_LIFETIME_SECONDS
        ):
            return None
        token = secrets.token_urlsafe(32)
        if _DURABLE_CHECKPOINTS.get():
            now_utc = datetime.now(timezone.utc)
            expires_at = now_utc + timedelta(seconds=max(0, _RUN_LIFETIME_SECONDS - (now - run.created)))
            try:
                with session_scope() as session, session.begin():
                    session.merge(ResearchContinuationModel(
                        token=token, owner_id=run.plan.scope.owner_id, plan_fingerprint=run.fingerprint,
                        state=encode_state(run), created_at=now_utc, expires_at=expires_at,
                    ))
            except (DatabaseConfigurationError, SQLAlchemyError, OSError, TypeError, ValueError):
                raise ResearchExecutionError("storage") from None
            run.checkpoint_token = token
        _RUNS[token] = run
    return ResearchContinuation(token=token)


def _recheck(run: _Run, tools: ResearchTools) -> None:
    issue = _source_revision_issue(
        tools, run.ceilings, run.seal, run.selection,
        {key: doc.stamp for key, doc in run.documents.items() if doc.stamp is not None},
        tuple(doc.target for doc in run.documents.values()),
    )
    if issue is not None:
        raise _Invalidated(issue)


def _source_revision_issue(
    tools: ResearchTools, ceilings: tuple[int, int] | None, seal: ManifestSeal | None,
    selection: tuple[SelectedVersion, ...] | None, known: dict[tuple[int, int], SourceStamp],
    manifest: tuple[ResearchTarget, ...],
) -> IssueCode | None:
    if seal is None:
        return None
    if ceilings is None or tools.seal(ceilings, selection) != seal:
        return "scope_changed"
    if known:
        targets = tuple(target for target in manifest if target_key(target) in known)
        if tools.stamps(targets) != known:
            return "source_changed"
    return None


def recheck_research_snapshot(snapshot: ResearchSnapshot, tools: ResearchTools) -> IssueCode | None:
    """Use the same scope seal and canonical source stamps as continuation."""
    return _source_revision_issue(
        tools, snapshot.ceilings, snapshot.seal, snapshot.selection, dict(snapshot.stamps), snapshot.manifest,
    )


def research_continuation_state(
    plan: ResearchPlan, result: ResearchResult, snapshot: ResearchSnapshot,
) -> str:
    """Inspect a token without consuming it or creating another continuation store."""
    if any(issue.code in {"scope_changed", "source_changed"} for issue in result.issues):
        return "invalidated"
    if result.continuation is None:
        return "not_needed"
    with _RUN_LOCK:
        now = time.monotonic()
        _prune_runs(now)
        if now - snapshot.created >= _RUN_LIFETIME_SECONDS:
            return "expired"
        run = _RUNS.get(result.continuation.token)
        if run and (
            run.research_id == result.research_id and run.fingerprint == result.plan_fingerprint
            and run.plan.scope.owner_id == plan.scope.owner_id
        ):
            return "available"
    return "unavailable"


def _initialize(run: _Run, batch: _Batch, tools: ResearchTools) -> tuple[str, ...]:
    plan = run.plan
    if run.ceilings is None:
        run.ceilings = tools.ceilings()
    selected = plan.scope.targets if plan.scope.kind == "selected" else None
    selected_seal = tools.seal(run.ceilings, selected) if selected is not None else None
    if selected_seal is not None and selected_seal.entries != len(selected):
        raise _Invalidated("scope_changed")
    if plan.contextual_search is not None:
        if not run.discovered:
            batch.step("discover_contextual")
            try:
                for match in tools.discover(plan):
                    run.ranked.setdefault((match.document_id, match.version_id), set())
            except _STORAGE_ERRORS:
                run.issue("storage", retryable=True)
            run.discovered = True
            report_research_activity("discovery_completed", count=len(run.ranked))
        if not run.searched:
            batch.step("search_original_content")
            matches = tools.search(plan.question)
            alternative = " ".join(plan.understanding.search_terms)
            if not matches and alternative and normalize_index_value(alternative) != normalize_index_value(plan.question):
                if len(batch.steps) < plan.budget.max_steps:
                    batch.step("refine_original_search")
                    matches = tools.search(alternative)
            for match in matches:
                pages = run.ranked.setdefault((match.document_id, match.version_id), set())
                pages.update((match.page_number, match.page_number + 1))
            run.searched = True
    if plan.understanding.document_references and not run.references_resolved:
        batch.step("resolve_document_references")
        resolved = tools.resolve_names(plan.understanding.document_references, run.ceilings, selected)
        if resolved is None:
            run.issue("unresolved_reference")
            return ("Which exact document names in the authorized scope did you mean?",)
        run.selection = resolved
        run.named_order = tuple(dict.fromkeys(item.document_id for item in resolved))
        run.references_resolved = True
    elif not run.references_resolved:
        if plan.strategy in {"targeted", "combined"}:
            run.selection = tuple(SelectedVersion(document_id=d, version_id=v)
                                  for d, v in run.ranked)
        else:
            run.selection = selected
    if plan.strategy == "exhaustive":
        batch.step("enumerate_authorized_versions")
        hints = (*plan.understanding.document_type_hints, *plan.understanding.category_hints,
                 *plan.understanding.entities)
        if hints and run.selection is None and not run.prioritized:
            if len(batch.steps) < plan.budget.max_steps:
                batch.step("prioritize_contextual")
                try:
                    run.priorities.update(
                        (match.document_id, match.version_id) for match in tools.prioritize(hints)
                    )
                except _STORAGE_ERRORS:
                    run.issue("storage", retryable=True)
            run.prioritized = True
    run.seal = selected_seal if selected_seal is not None and run.selection == selected else tools.seal(
        run.ceilings, run.selection,
    )
    if run.selection is not None and run.seal.entries != len(run.selection):
        raise _Invalidated("scope_changed")
    batch.event("scope_resolved", count=run.seal.documents)
    return ()


def _enroll(run: _Run, batch: _Batch, tools: ResearchTools) -> _Document | None:
    if run.current is not None:
        batch.document(run.current.target.document_id)
        return run.current
    if len(run.documents) >= run.seal.entries:
        run.enumeration_finished = True
        return None
    if len(run.documents) >= _MAX_VERSIONS:
        run.run_limited = True
        raise _StopBatch("run_limit")
    if not run.pending:
        if run.plan.strategy == "exhaustive":
            batch.step("enumerate_authorized_versions")
        limit = min(run.plan.budget.documents_per_batch, _MAX_VERSIONS - len(run.documents))
        page = tools.manifest_page(run.seal, run.selection, after=run.cursor, limit=limit)
        if not page:
            raise _Invalidated("scope_changed")
        run.cursor = target_key(page[-1])
        run.pending.extend(sorted(page, key=lambda target: target_key(target) not in run.priorities))
    target = run.pending[0]
    batch.document(target.document_id)
    run.pending.popleft()
    key = target_key(target)
    run.current = doc = _Document(target)
    run.documents[key] = doc
    return doc


def _merge_cell(left: ResearchCell, right: ResearchCell) -> ResearchCell:
    findings = list(dict.fromkeys((*left.candidates, *right.candidates)))
    found = tuple(item for item in findings if item.normalized is not None)
    if len({item.normalized for item in found}) > 1 or (
        left.status == "conflicting" or right.status == "conflicting"
    ):
        return ResearchCell(field=left.field, status="conflicting", candidates=tuple(findings[:6]))
    if found and "found" in {left.status, right.status} and not any(item.normalized is None for item in findings):
        return ResearchCell(field=left.field, status="found", candidates=found[:1])
    if findings:
        return ResearchCell(field=left.field, status="uncertain", candidates=tuple(findings[:6]))
    priority = {"extraction_failed": 4, "uncertain": 3, "absent_in_examined_content": 2,
                "not_examined": 1, "found": 0, "conflicting": 0}
    return max((left, right), key=lambda cell: priority[cell.status])


def _admit_record(run: _Run, doc: _Document, record: ResearchRecord) -> bool:
    existing = run.records.get(record.record_id)
    if existing:
        status = "ambiguous" if "ambiguous" in {existing.identity, record.identity} else "anchored"
        run.records[record.record_id] = existing.model_copy(update={
            "identity": status,
            "cells": tuple(_merge_cell(a, b) for a, b in zip(existing.cells, record.cells, strict=True)),
        })
        return False
    if len(run.records) >= _MAX_RECORDS:
        run.run_limited = True
        raise _StopBatch("run_limit")
    for identity in doc.record_ids:
        other = run.records[identity]
        if record.anchor.page_number == other.anchor.page_number and (
            max(record.anchor.start_offset, other.anchor.start_offset)
            < min(record.anchor.end_offset, other.anchor.end_offset)
        ):
            run.records[identity] = other.model_copy(update={"identity": "ambiguous"})
            record = record.model_copy(update={"identity": "ambiguous"})
    run.records[record.record_id] = record
    doc.record_ids.add(record.record_id)
    return True


def _current_profile(batch: _Batch, tools: ResearchTools, doc: _Document) -> DocumentIntelligenceProfile | None:
    batch.step("read_version_profiles")
    try:
        state = tools.profile(doc.target)
    except _STORAGE_ERRORS:
        return None
    if state is None or state.freshness != "current" or state.status != "completed" or state.profile is None:
        return None
    if getattr(state, "requires_extraction", False):
        return None
    profile = state.profile
    if (profile.document_id, profile.version_id) != target_key(doc.target):
        return None
    return profile


def _profile_record(
    run: _Run, batch: _Batch, tools: ResearchTools, doc: _Document, profile: DocumentIntelligenceProfile | None,
) -> bool:
    if profile is None or profile.coverage.status != "complete":
        return False
    ref = next((item for item in run.plan.structured_sources if target_key(item) == target_key(doc.target)), None)
    if ref is not None and profile.source_fingerprint != ref.source_fingerprint:
        return False
    cells: list[ResearchCell] = []
    windows: dict[SourceEvidence, PageSlice | None] = {}
    new_pages = set()
    for field in run.plan.understanding.requested_fields:
        facts = [fact for fact in profile.key_facts
                 if normalize_field_label(fact.label) == normalize_field_label(field.name)]
        if len({fact.value for fact in facts}) != 1:
            return False
        fact = facts[0]
        value = normalize_value(fact.value, field)
        if value is None or (fact.evidence.document_id, fact.evidence.version_id) != target_key(doc.target):
            return False
        new_pages.add((fact.evidence.version_id, fact.evidence.page_number))
        if len(new_pages | batch.pages) > run.plan.budget.max_pages:
            return False
        batch.page(fact.evidence.version_id, fact.evidence.page_number)
        if fact.evidence not in windows:
            windows[fact.evidence] = tools.quote(doc.target, fact.evidence)
        window = windows[fact.evidence]
        if window is None or not any(
            standalone_literal(window.before + window.text + window.after,
                               len(window.before) + match.start(), len(window.before) + match.end())
            for match in re.finditer(re.escape(fact.value), window.text)
        ):
            return False
        cells.append(ResearchCell(field=field.name, status="found", candidates=(SourcedValue(
            raw=fact.value, normalized=value, evidence=fact.evidence,
        ),)))
    anchor = cells[0].candidates[0].evidence
    _admit_record(run, doc, ResearchRecord(
        record_id=record_identity(anchor, scalar=True), document_id=anchor.document_id,
        version_id=anchor.version_id, anchor=anchor, cells=tuple(cells),
    ))
    for coverage in profile.coverage.page_ranges:
        page_state = "blank" if coverage.status == "blank" else (
            "examined" if coverage.status == "examined" else "partial"
        )
        for page in range(coverage.start_page, coverage.end_page + 1):
            doc.pages[page] = page_state
    doc.used_profile = True
    return True


def _prioritize_direct(run: _Run, batch: _Batch, tools: ResearchTools, doc: _Document) -> None:
    hints = {normalize_index_value(term) for term in run.plan.understanding.search_terms}
    if not hints or len(batch.steps) >= run.plan.budget.max_steps:
        return
    batch.step("read_version_profiles")
    try:
        state = tools.profile(doc.target)
    except _STORAGE_ERRORS:
        return
    if state is not None and state.freshness == "current" and state.profile is not None:
        _prioritize_sections(doc, state.profile.sections, hints)


def _prioritize_sections(doc: _Document, sections: tuple[LogicalSection, ...], hints: set[str]) -> None:
    for section in sections:
        if section.start_page > 1 and any(phrase in normalize_index_value(section.title) for phrase in hints):
            doc.priority_page = doc.page = section.start_page
            return


def _classify_target(run: _Run, batch: _Batch, tools: ResearchTools, doc: _Document) -> None:
    understanding = run.plan.understanding
    types = {normalize_index_value(value) for value in understanding.document_type_hints}
    categories = {normalize_index_value(value) for value in understanding.category_hints}
    profile = _current_profile(batch, tools, doc) if doc.target.version_id is not None else None
    classification = profile.classification if profile else Classification(status="unknown", category=None, document_type=None)
    supported = tuple(dict.fromkeys(
        value for value in (classification, *(profile.classification_candidates if profile else ()))
        if value.status == "identified"
    ))
    matches = tuple(value for value in supported if classification.status in {"identified", "mixed"} and (
        (not types or normalize_index_value(value.document_type) in types)
        and (not categories or normalize_index_value(value.category) in categories)
    ))
    inclusion = "unknown"
    if matches:
        inclusion = "included"
    elif profile and profile.coverage.status == "complete" and classification.status == "identified":
        inclusion = "excluded"
    else:
        run.issue("classification_unknown", doc)
    _finish(run, batch, doc, inclusion_override=inclusion)
    doc.target = doc.target.model_copy(update={"classifications": matches or supported or (classification,)})


def _collect_excerpt(run: _Run, page: PageSlice) -> None:
    if len(run.evidence) >= _MAX_EVIDENCE:
        run.narrative_sampled = True
        return
    if page.text[360:].strip():
        run.narrative_sampled = True
    text = page.text[:360]
    quote = text.strip()
    if quote:
        start = page.start + len(text) - len(text.lstrip())
        run.evidence.add(SourceEvidence(
            document_id=page.target.document_id, version_id=page.target.version_id,
            page_number=page.page, quote=quote, start_offset=start, end_offset=start + len(quote),
        ))


def _admit_extraction(
    run: _Run, batch: _Batch, doc: _Document, extraction: ExtractionBatch, *, retrying_overflow: bool,
) -> None:
    run.saw_dynamic_extraction = True
    batch.proposed_records += extraction.proposed_records
    batch.accepted_records += len(extraction.records)
    batch.evidence_rejections += extraction.invalid_evidence
    if not (extraction.proposed_records or extraction.invalid_response or extraction.invalid_evidence
            or extraction.more_records):
        batch.empty_extractions += 1
    if extraction.invalid_evidence:
        run.issue("invalid_evidence", doc, page=doc.page)
    if extraction.invalid_response:
        run.issue("invalid_extraction", doc, page=doc.page)
    if extraction.more_records and not retrying_overflow:
        run.issue("extraction_incomplete", doc, page=doc.page)
    if not retrying_overflow and (extraction.more_records or extraction.invalid_evidence or extraction.invalid_response):
        doc.extraction_incomplete = True
    for condition_id, verdict, evidence in extraction.membership:
        if verdict != "unknown" and evidence:
            doc.membership.setdefault(condition_id, set()).add(verdict)
            doc.membership_evidence.setdefault((condition_id, verdict), evidence)
            if len(run.evidence) < _MAX_EVIDENCE:
                run.evidence.add(evidence)
    for record in extraction.records:
        if not _admit_record(run, doc, record):
            batch.merged_records += 1
    batch.event("batch_extracted", version_id=doc.target.version_id, count=len(extraction.records))


def _advance(doc: _Document, page: PageSlice, *, inspected: bool = True) -> None:
    end = page.start + len(page.text)
    if page.status == "unreadable":
        doc.pages[page.page] = "unreadable"
    elif page.length == 0 or page.start == 0 and end == page.length and not page.text.strip():
        doc.pages[page.page] = "blank"
    elif end >= page.length and inspected and doc.pages.get(page.page) != "failed":
        doc.pages[page.page] = "examined"
    elif not inspected or doc.pages.get(page.page) == "failed":
        doc.pages[page.page] = "failed"
    else:
        doc.pages[page.page] = "partial"
    if inspected and end == page.length and page.text.strip() and page.status != "unreadable":
        trim = max(0, len(page.text) - _OVERLAP)
        doc.tail = replace(
            page, start=page.start + trim, text=page.text[trim:],
            before=(page.before + page.text[:trim])[-2:],
        )
    doc.page, doc.offset = (page.page + 1, 0) if end >= page.length or page.status == "unreadable" else (page.page, end)
    doc.failures_at_cursor = 0
    doc.loaded_window = None


def _membership(run: _Run, doc: _Document) -> bool | None:
    checks = [doc.membership.get(index, set())
              for index in range(1, len(run.plan.understanding.document_requirements) + 1)]
    if {"contradicts"} in checks:
        return False
    if any(check != {"matches"} for check in checks):
        return None
    return True


def _finish(run: _Run, batch: _Batch, doc: _Document, *, inclusion_override: str | None = None) -> None:
    if run.plan.evidence == "canonical_page_spans" and not (doc.used_profile or doc.used_knowledge) and not any(
        state in {"examined", "partial", "failed"} for state in doc.pages.values()
    ):
        doc.unavailable = True
        run.issue("unavailable_content", doc)
    membership = _membership(run, doc)
    if membership is None:
        run.issue("unresolved_membership", doc)
    decisions = set()
    for record_id in sorted(doc.record_ids):
        record = run.records[record_id]
        decision = filter_record(record, run.plan.understanding, today=run.started.date())
        decisions.add(decision if record.identity == "anchored" else None)
        inclusion = (
            "excluded" if decision is False or membership is False else
            "unknown" if decision is None or membership is None or record.identity == "ambiguous"
            else "included"
        )
        if record.identity == "ambiguous":
            run.issue("ambiguous_record", doc, page=record.anchor.page_number)
        if any(cell.status == "uncertain" and cell.candidates for cell in record.cells):
            run.issue("unsupported_value", doc, page=record.anchor.page_number)
        run.records[record_id] = record.model_copy(update={"inclusion": inclusion})
    needs_filter = bool(run.plan.understanding.filters or run.plan.understanding.temporal_constraints)
    if membership is False:
        inclusion = "excluded"
    elif membership is None or (
        doc.unavailable and run.plan.evidence == "canonical_page_spans"
    ):
        inclusion = "unknown"
    elif needs_filter and True not in decisions:
        inclusion = "excluded" if decisions == {False} and _content_complete(doc) else "unknown"
    else:
        inclusion = "included"
    doc.target = doc.target.model_copy(update={"inclusion": inclusion_override or inclusion})
    doc.finished = True
    doc.loaded_window = None
    run.current = None
    if doc.pages or doc.used_profile or doc.used_knowledge:
        batch.event("source_examined", version_id=doc.target.version_id, count=len(doc.pages))


def _extraction_failed(
    run: _Run, doc: _Document, error: llm_client.LLMError, slices: tuple[PageSlice, ...],
) -> bool:
    transient = llm_client.is_transient_provider_error(error)
    retryable = transient or isinstance(error, (llm_client.LLMResponseError, llm_client.LLMOutputLimitError))
    if isinstance(error, llm_client.LLMTimeoutError):
        code = "provider_timeout"
    elif isinstance(error, llm_client.LLMConfigurationError):
        code = "provider_configuration"
    elif isinstance(error, llm_client.LLMProviderCooldown):
        code = "provider_cooldown"
    elif isinstance(error, llm_client.LLMAdmissionDeferred):
        code = "provider_deferred"
    elif isinstance(error, llm_client.LLMRateLimitError):
        code = "provider_rate_limit"
    elif isinstance(error, (llm_client.LLMQuotaExceededError, llm_client.LLMInputLimitError)):
        code = "provider_budget"
    elif isinstance(error, (llm_client.LLMResponseError, llm_client.LLMOutputLimitError)):
        code = "invalid_extraction"
    else:
        code = "provider_unavailable"
    run.issue(code, doc, page=doc.page, retryable=retryable)
    # Availability failures provide no information about the source. Preserve
    # the exact cursor and leave malformed-output retry allowance intact.
    if transient:
        return True
    if retryable:
        doc.failures_at_cursor += 1
        if doc.failures_at_cursor < 2:
            return True
    doc.extraction_incomplete = True
    if not retryable:
        run.provider_stopped = True
        return False
    for page in slices:
        _advance(doc, page, inspected=False)
    return False


def _read_document(run: _Run, batch: _Batch, tools: ResearchTools, doc: _Document) -> None:
    plan = run.plan
    classified = classification_lookup(plan.understanding)
    if not classified and (plan.evidence == "authorized_version_identity" or doc.target.version_id is None):
        _finish(run, batch, doc)
        return
    if doc.stamp is None and doc.target.version_id is not None:
        stamp = tools.stamps((doc.target,)).get(target_key(doc.target))
        if stamp is None:
            raise _Invalidated("scope_changed")
        doc.stamp = stamp
    if classified:
        _classify_target(run, batch, tools, doc)
        return
    reusable = plan.strategy == "structured" or (
        plan.strategy == "exhaustive"
        and plan.understanding.record_grain == "reported_per_version"
        and bool(plan.understanding.requested_fields)
    ) or (
        plan.strategy == "targeted" and targeted_scalar_lookup(plan.understanding)
    ) or (plan.strategy == "direct" and _structured_eligible(plan.scope, plan.understanding))
    if (plan.understanding.requested_fields and not doc.knowledge_checked
            and doc.stamp is not None and hasattr(tools, "knowledge")):
        try:
            saved = tools.knowledge(doc.target, doc.stamp, plan.understanding.requested_fields,
                                    grain=plan.understanding.record_grain)
        except _STORAGE_ERRORS:
            saved = None
        doc.knowledge_checked = True
        if saved is not None:
            for record in saved.records:
                _admit_record(run, doc, record)
        if saved is not None and len(saved.records) == 1 and plan.understanding.record_grain == "reported_per_version":
            doc.saved_fields = {cell.field for cell in saved.records[0].cells if cell.status == "found"}
        # Reuse a full, source-complete record set. Partial reuse is safe only
        # for one per-version record because other rows may have missing fields.
        saved_is_complete = bool(saved and saved.complete and saved.records and all(
            all(cell.status == "found" for cell in record.cells) for record in saved.records
        ))
        if reusable and saved_is_complete:
            doc.used_knowledge = True
            doc.extraction_incomplete = False
            doc.profile_checked = True
            _finish(run, batch, doc)
            return
    if reusable and not doc.profile_checked and (
        "read_version_profiles" in batch.steps or len(batch.steps) < plan.budget.max_steps
    ):
        profile = _current_profile(batch, tools, doc)
        sufficient = _profile_record(run, batch, tools, doc, profile)
        doc.profile_checked = True
        if sufficient:
            _finish(run, batch, doc)
            return
        if profile is not None and plan.strategy == "direct":
            _prioritize_sections(doc, profile.sections, {normalize_index_value(term) for term in plan.understanding.search_terms})
    if plan.strategy == "direct" and not doc.profile_checked:
        _prioritize_direct(run, batch, tools, doc)
        doc.profile_checked = True
    if not doc.stamp.persisted_pages:
        _finish(run, batch, doc)
        return
    batch.step("read_pages")
    scan = plan.strategy != "targeted"
    page_numbers = () if scan else tuple(sorted(run.ranked.get(target_key(doc.target)) or {1}))
    if doc.priority_page is not None:
        if doc.page == doc.priority_page:
            page_numbers = (doc.priority_page,)
        else:
            doc.priority_page, doc.page, doc.offset = None, 1, 0
    if doc.priority_page is None:
        while doc.offset == 0 and doc.pages.get(doc.page) in {"examined", "blank", "unreadable", "failed"}:
            doc.page, doc.offset = doc.page + 1, 0
    extraction_needed = any(step.operation == "extract_fields" for step in plan.steps) or bool(
        plan.understanding.document_requirements
    )
    remaining = plan.budget.max_pages - len(batch.pages)
    same_page = (doc.target.version_id, doc.page) in batch.pages
    if remaining + same_page <= 0:
        raise _StopBatch("pages")
    if extraction_needed and plan.budget.max_provider_calls == 0:
        run.run_limited = True
        raise _StopBatch("provider_calls")
    characters = _CHUNK_CHARACTERS // (2 if doc.failures_at_cursor else 1)
    limit = min(1 if doc.failures_at_cursor else 3, remaining + same_page)
    overlap = _OVERLAP if extraction_needed and not doc.failures_at_cursor else 0
    window_key = (doc.page, doc.offset, characters, limit, page_numbers, overlap)
    if doc.loaded_window is not None and doc.loaded_window[0] == window_key:
        chunks = doc.loaded_window[1]
        batch.reused_source_reads += 1
    else:
        chunks = tools.pages(
            doc.target, page=doc.page, offset=doc.offset, characters=characters,
            limit=limit, page_numbers=page_numbers, overlap=overlap,
        )
        doc.loaded_window = window_key, chunks
    if not chunks:
        if doc.priority_page is not None:
            doc.priority_page, doc.page, doc.offset = None, 1, 0
            return
        _finish(run, batch, doc)
        return
    for page in chunks:
        batch.page(doc.target.version_id, page.page)
    readable: list[PageSlice] = []
    for page in chunks:
        if doc.pages.get(page.page) in {"examined", "blank", "unreadable", "failed"} and not (
            page.page == doc.page and doc.offset
        ):
            if not readable:
                doc.page, doc.offset = page.page + 1, 0
            break
        if page.status == "unreadable" or page.length == 0 or (
            page.start == 0 and len(page.text) == page.length and not page.text.strip()
        ):
            if readable:
                break
            _advance(doc, page)
            continue
        readable.append(page)
        if page.start + len(page.text) < page.length:
            break
    if not readable:
        return

    if extraction_needed:
        extraction_plan = plan
        if doc.saved_fields and len(doc.saved_fields) < len(plan.understanding.requested_fields):
            missing = tuple(field for field in plan.understanding.requested_fields
                            if field.name not in doc.saved_fields)
            extraction_plan = plan.model_copy(update={"understanding": plan.understanding.model_copy(
                update={"requested_fields": missing},
            )})
        if any(step.operation == "extract_fields" for step in plan.steps):
            batch.step("extract_fields")
        else:
            # Membership-only plans use their permitted filter step to collect
            # canonical evidence before evaluating the document condition.
            batch.step("filter_records")
        slices = fitting_slices(extraction_plan, tuple(readable))
        if slices and slices[0].page == doc.page and slices[0].start + len(slices[0].text) <= doc.offset:
            page = readable[0]
            trim = doc.offset - page.start
            slices = fitting_slices(extraction_plan, (PageSlice(
                page.target, page.page, page.status, page.length, doc.offset,
                page.text[trim:], (page.before + page.text[:trim])[-2:], page.after,
            ),))
        if not slices:
            try:
                capacity = llm_client.configured_input_capacity(plan.budget.max_completion_tokens_per_call)
            except llm_client.LLMConfigurationError:
                run.issue("provider_configuration", doc, page=doc.page)
                run.provider_stopped = True
                raise _StopResearch from None
            if capacity is not None:
                run.issue("provider_budget", doc, page=doc.page)
                run.provider_stopped = True
                raise _StopResearch from None
            run.run_limited = True
            raise _StopBatch("input_size")
        sources = slices
        if doc.tail is not None and doc.tail.page + 1 == slices[0].page and slices[0].start == 0 and not doc.failures_at_cursor:
            tail_page = (doc.target.version_id, doc.tail.page)
            if tail_page in batch.pages or len(batch.pages) < plan.budget.max_pages:
                sources = add_context(extraction_plan, slices, doc.tail)
                if len(sources) > len(slices):
                    batch.page(*tail_page)
        batch.provider()
        with llm_client.count_provider_requests() as tally:
            try:
                extraction = extract_information(extraction_plan, sources, deadline=batch.deadline)
            except llm_client.LLMError as error:
                retry_after = getattr(error, "retry_after", None)
                if retry_after is not None:
                    batch.retry_after_seconds = max(
                        batch.retry_after_seconds, math.ceil(retry_after),
                    )
                if _extraction_failed(run, doc, error, slices):
                    if llm_client.is_transient_provider_error(error):
                        raise _RetryBatch from None
                    return
                if run.provider_stopped:
                    raise _StopResearch from None
                return
            finally:
                batch.calls += tally.count
                batch.deferred += tally.deferred
                batch.retry_after_seconds = max(
                    batch.retry_after_seconds, math.ceil(tally.retry_after),
                )
        batch.check()
        if extraction_plan is not plan:
            records = []
            for record in extraction.records:
                by_field = {cell.field: cell for cell in record.cells}
                records.append(record.model_copy(update={"cells": tuple(
                    by_field.get(field.name, ResearchCell(field=field.name, status="not_examined"))
                    for field in plan.understanding.requested_fields
                )}))
            extraction = replace(extraction, records=tuple(records))
        retry_overflow = extraction.more_records and not doc.failures_at_cursor and (
            len(slices) > 1 or len(slices[0].text) > 256
        )
        _admit_extraction(run, batch, doc, extraction, retrying_overflow=retry_overflow)
        if retry_overflow:
            doc.failures_at_cursor += 1
            return
    else:
        slices = tuple(readable)
    examined = not extraction_needed or not (
        extraction.invalid_evidence or extraction.invalid_response or extraction.more_records
    )
    for page in slices:
        if examined and (not extraction_needed or not plan.understanding.document_requirements):
            _collect_excerpt(run, page)
        _advance(doc, page, inspected=examined)


def _content_complete(doc: _Document) -> bool:
    return (
        not doc.unavailable and doc.stamp is not None and doc.stamp.persisted_pages == doc.stamp.expected_pages
        and len(doc.pages) == doc.stamp.expected_pages
        and all(status in {"examined", "blank"} for status in doc.pages.values())
    )


def _coverage(run: _Run, reasons: tuple[BudgetReason, ...]) -> ResearchCoverage:
    plan = run.plan
    ranked = plan.completeness.basis == "ranked_candidates"
    catalogue = plan.evidence == "authorized_version_identity"
    entries = tuple(run.documents.values())
    finished = [doc for doc in entries if doc.finished]
    finished_ids = {doc.target.document_id for doc in finished}
    finished_ids -= {doc.target.document_id for doc in entries if not doc.finished}
    if run.selection is not None:
        finished_keys = {target_key(doc.target) for doc in finished}
        finished_ids -= {item.document_id for item in run.selection if target_key(item) not in finished_keys}
    states = [state for doc in entries for state in doc.pages.values()]
    missing_pages = sum(
        max(0, doc.stamp.expected_pages - doc.stamp.persisted_pages) for doc in entries if doc.stamp
    )
    unprocessed_pages = sum(
        max(0, doc.stamp.persisted_pages - len(doc.pages)) for doc in entries if doc.stamp
    )
    enumeration = "partial" if ranked or not run.enumeration_finished else "complete"
    whole_content = not ranked and run.enumeration_finished and all(_content_complete(doc) for doc in entries)
    content = "not_applicable" if catalogue else ("complete" if whole_content else "partial")
    fields_applicable = bool(plan.understanding.requested_fields)
    missing_fields = any(
        cell.status != "found" for record in run.records.values()
        if record.inclusion != "excluded" for cell in record.cells
    )
    execution_incomplete = any(doc.extraction_incomplete for doc in entries)
    records_complete = (
        not ranked and run.enumeration_finished and not execution_incomplete
        and plan.understanding.record_grain == "reported_per_version"
        and all(len(doc.record_ids) <= 1 and not doc.unavailable for doc in entries)
        and all(record.inclusion != "unknown" for record in run.records.values())
        and all(doc.used_profile or doc.used_knowledge and not doc.extraction_incomplete
                or _content_complete(doc) for doc in entries)
        and not missing_fields
    )
    catalogue_complete = (
        catalogue and enumeration == "complete"
        and (not classification_lookup(plan.understanding) or all(doc.target.inclusion != "unknown" for doc in finished))
    )
    record_scope = (
        ("complete" if catalogue_complete else "partial") if catalogue else "complete" if records_complete else
        "unverified" if (whole_content and run.saw_dynamic_extraction and not execution_incomplete
                         and all(record.inclusion != "unknown" for record in run.records.values())) else
        "partial" if any(step.operation == "extract_fields" for step in plan.steps)
        else "not_applicable"
    )
    documents = None if ranked or run.seal is None else run.seal.documents
    return ResearchCoverage(
        total_documents=documents,
        selected_versions=run.seal.versions if run.seal else None,
        documents_evaluated=len(finished_ids),
        documents_remaining=None if documents is None else max(0, documents - len(finished_ids)),
        documents_unavailable=len({doc.target.document_id for doc in entries if doc.unavailable}),
        versions_evaluated=sum(doc.target.version_id is not None for doc in finished),
        fully_examined_pages=states.count("examined"),
        partially_examined_pages=states.count("partial"), failed_pages=states.count("failed"),
        unprocessed_pages=unprocessed_pages,
        blank_pages=states.count("blank"), unreadable_pages=states.count("unreadable"),
        missing_pages=missing_pages, failed_operations=run.issue_count,
        budget_limited=any(reason != "results" for reason in reasons) or run.run_limited,
        enumeration=enumeration, content=content, records=record_scope,
        fields=("not_applicable" if not fields_applicable else
                "complete" if records_complete else
                "unverified" if whole_content and not execution_incomplete and not missing_fields else "partial"),
    )


_PROJECTION = {"validate_evidence", "filter_records", "group_records", "count_records",
               "aggregate_values", "compare_records", "sort_records", "summarize_evidence"}


def _project(run: _Run, batch: _Batch) -> None:
    projection = [step.operation for step in run.plan.steps if step.operation in _PROJECTION]
    batch.check()
    if len(batch.steps.union(projection)) > run.plan.budget.max_steps:
        raise _StopBatch("steps")
    for operation in projection:
        batch.step(operation)
    coverage = _coverage(run, tuple(batch.reasons))
    base = coverage.records
    if run.run_limited or run.provider_stopped:
        base = "partial"
    finished = [doc.target for doc in run.documents.values() if doc.finished]
    # Do not allow a half-read document to enter a definitive calculation.
    accepted = sort_records(
        [record for record in run.records.values()
         if run.documents[(record.document_id, record.version_id)].finished],
        run.plan.understanding,
    )
    display = tuple(
        record if run.documents[(record.document_id, record.version_id)].finished
        else record.model_copy(update={"inclusion": "unknown"})
        for record in run.records.values()
    )
    run.ordered_records = tuple(sort_records(display, run.plan.understanding))
    operations = execute_structured_operations(
        run.plan.understanding, accepted, finished, completeness=base,
        support_limit=run.plan.budget.max_results, reference_order=run.named_order,
    )
    run.operations = tuple(result.model_copy(update={
        "documents_remaining": coverage.documents_remaining,
    }) for result in operations)
    run.projected = True
    if run.operations:
        report_research_activity("calculations_completed", count=len(run.operations))


def _status(run: _Run, coverage: ResearchCoverage) -> RunStatus:
    terminal = {"provider_unavailable", "provider_configuration", "provider_budget",
                "invalid_extraction", "provider_timeout",
                "provider_rate_limit", "provider_deferred", "provider_cooldown", "storage"}
    if (
        run.issue_count and run.plan.evidence == "canonical_page_spans"
        and not run.records and not run.evidence and any(issue.code in terminal for issue in run.issues)
    ):
        return "failed"
    if run.run_limited or run.provider_stopped or not run.projected:
        return "partial"
    accepted = [record for record in run.records.values() if record.inclusion == "included"]
    if not accepted and (
        not run.evidence and not run.operations
        and not (run.plan.evidence == "authorized_version_identity" and run.documents)
    ):
        return "failed" if any(issue.code in terminal for issue in run.issues) else "insufficient_evidence"
    if run.plan.understanding.requested_fields and not run.operations:
        if not any(cell.status == "found" for record in accepted for cell in record.cells):
            return "partial" if any(doc.extraction_incomplete for doc in run.documents.values()) else (
                "insufficient_evidence"
            )
        if any(cell.status != "found" for record in accepted for cell in record.cells):
            return "partial"
    if any(result.completeness in {"partial", "unverified"} for result in run.operations):
        return "partial"
    if run.plan.completeness.require_full_scope and (
        coverage.enumeration != "complete" or coverage.records in {"partial", "unverified"}
        or coverage.content == "partial" and coverage.records != "complete"
    ):
        return "partial"
    if coverage.documents_unavailable or any(doc.extraction_incomplete for doc in run.documents.values()):
        return "partial"
    if classification_lookup(run.plan.understanding) and any(
        doc.target.inclusion == "unknown" for doc in run.documents.values()
    ):
        return "partial"
    if run.plan.strategy in {"direct", "combined", "exhaustive"} and (
        run.plan.evidence == "canonical_page_spans"
        and any(not (doc.used_profile or doc.used_knowledge and not doc.extraction_incomplete)
                and not _content_complete(doc) for doc in run.documents.values())
    ):
        return "partial"
    return "completed"


def _present(
    run: _Run, batch: _Batch, *, status: RunStatus, continuation: ResearchContinuation | None,
    clarifications: tuple[str, ...] = (), hide: bool = False, offset: int = 0,
) -> ResearchResult:
    if continuation is None:
        _release_checkpoint(run)
    limit = run.plan.budget.max_results
    preview = (
        item if run.documents[(item.document_id, item.version_id)].finished
        else item.model_copy(update={"inclusion": "unknown"})
        for item in run.records.values()
    )
    rows = run.ordered_records if run.projected else tuple(sort_records(tuple(preview), run.plan.understanding))
    manifest = tuple(doc.target for doc in run.documents.values())
    evidence = tuple(sorted(run.evidence, key=lambda source: (
        source.document_id, source.version_id, source.page_number, source.start_offset, source.end_offset,
    )))
    slices = slice(offset, offset + limit)
    coverage = _coverage(run, tuple(batch.reasons))
    issues = tuple(run.issues[:limit])
    events = tuple(batch.events)
    if hide:
        coverage = ResearchCoverage(
            total_documents=None, selected_versions=None, documents_evaluated=0,
            documents_remaining=None, documents_unavailable=0, versions_evaluated=0,
            fully_examined_pages=0, partially_examined_pages=0, blank_pages=0,
            unreadable_pages=0, missing_pages=0, budget_limited=bool(batch.reasons),
            failed_operations=run.issue_count, enumeration="unverified", content="unverified",
            fields="unverified", records="unverified",
        )
        issues = tuple(ResearchIssue(code=issue.code, retryable=issue.retryable) for issue in issues)
        events = tuple(event.model_copy(update={"version_id": None, "count": None}) for event in events)
    applicable = tuple(record for record in rows if record.inclusion != "excluded")
    unresolved = tuple(
        field.name for field in run.plan.understanding.requested_fields
        if not applicable or any(
            not any(cell.field == field.name and cell.status == "found" for cell in record.cells)
            for record in applicable
        )
    )
    result = ResearchResult(
        research_id=run.research_id, plan_fingerprint=run.fingerprint, strategy=run.plan.strategy,
        status=status, presentation="final_page" if run.projected and not hide else "preview",
        result_offset=offset, manifest=() if hide else manifest[slices],
        records=() if hide else applicable[:run.plan.understanding.output.requested_limit][slices],
        operations=() if hide else run.operations[slices],
        evidence=() if hide else evidence[slices], coverage=coverage,
        issues=issues, unresolved_fields=() if hide else unresolved,
        clarifications=clarifications, events=events,
        statistics=ResearchStatistics(
            batch=run.batches, steps=len(batch.steps), documents=len(batch.documents),
            pages=len(batch.pages), provider_calls=batch.calls,
            provider_deferred=batch.deferred, proposed_records=batch.proposed_records,
            retry_after_seconds=batch.retry_after_seconds or None,
            accepted_records=batch.accepted_records, evidence_rejections=batch.evidence_rejections,
            merged_records=batch.merged_records, empty_extractions=batch.empty_extractions,
            reused_source_reads=batch.reused_source_reads,
            elapsed_seconds=max(0.0, time.monotonic() - batch.started),
        ),
        budget_exhaustion=tuple(dict.fromkeys(batch.reasons)), continuation=continuation,
    )
    finished = tuple(doc.target for doc in run.documents.values() if doc.finished)
    snapshot = ResearchSnapshot(
        result_digest=hashlib.sha256(result.model_dump_json().encode()).hexdigest(),
        ceilings=None if hide else run.ceilings, seal=None if hide else run.seal,
        selection=None if hide else run.selection,
        stamps=() if hide else tuple((key, doc.stamp) for key, doc in run.documents.items()
                                    if doc.stamp is not None),
        source_complete=() if hide else tuple(key for key, doc in run.documents.items()
            if _content_complete(doc) and not doc.extraction_incomplete
            and len(doc.record_ids) == 1 and all(
                cell.status == "found" for identity in doc.record_ids for cell in run.records[identity].cells
            )),
        manifest=() if hide else manifest, finished=() if hide else finished,
        records=() if hide else rows,
        operations=() if hide else run.operations,
        evidence=() if hide else evidence,
        narrative_sampled=False if hide else run.narrative_sampled,
        membership=() if hide else tuple(
            (condition, verdict, evidence)
            for doc in run.documents.values() if doc.finished
            for (condition, verdict), evidence in doc.membership_evidence.items()
        ),
        reference_order=() if hide else run.named_order,
        started=run.started, created=run.created,
        association_reviews={} if hide else run.association_reviews,
    )
    # Internal attestation deliberately stays outside Pydantic fields and JSON.
    object.__setattr__(result, "_research_snapshot", snapshot)
    return result


def execute_research(
    plan: ResearchPlan, *, principal: AuthenticatedPrincipal,
    continuation: ResearchContinuation | None = None,
    presentation_only: bool = False,
) -> ResearchResult:
    """Execute a revalidated plan or resume with a single-use process-local token.

    Previews are cumulative, and final pages advance using result_offset. Tokens
    expire and cannot survive process restarts or move between processes.
    """
    try:
        if not isinstance(plan, ResearchPlan):
            raise ResearchExecutionError("invalid_plan")
        plan = ResearchPlan.model_validate_json(plan.model_dump_json())
    except (ValidationError, ValueError):
        raise ResearchExecutionError("invalid_plan") from None
    if not isinstance(principal, AuthenticatedPrincipal) or principal.user.id != plan.scope.owner_id:
        raise ResearchExecutionError("unauthorized")
    fingerprint = hashlib.sha256(plan.model_dump_json().encode()).hexdigest()
    check_research_cancelled()
    if presentation_only and continuation is None:
        raise ResearchExecutionError("invalid_continuation")
    run = _resume(plan, fingerprint, continuation, presentation_only=presentation_only)
    run.batches += 1
    batch = _Batch(plan)
    tools = ResearchTools(plan.scope, batch.deadline)
    batch.event("continued" if continuation else "initialized")
    if plan.status == "needs_clarification":
        return _present(run, batch, status="clarification_required", continuation=None,
                        clarifications=plan.clarifications)

    try:
        if run.seal is not None:
            _recheck(run, tools)
        else:
            clarifications = _initialize(run, batch, tools)
            if clarifications:
                return _present(run, batch, status="clarification_required", continuation=None,
                                clarifications=clarifications)
        if not run.projected and not run.run_limited and not run.provider_stopped:
            while (doc := _enroll(run, batch, tools)) is not None:
                _read_document(run, batch, tools, doc)
                batch.check()
        if not run.projected:
            _project(run, batch)
    except (_StopBatch, ResearchDeadline) as error:
        reason = error.reason if isinstance(error, _StopBatch) else "deadline"
        batch.reasons.append(reason)
        batch.event("budget_reached")
        if run.run_limited and not run.projected and reason != "deadline":
            try:
                _project(run, batch)
            except (_StopBatch, ResearchDeadline):
                pass
    except _RetryBatch:
        pass
    except _StopResearch:
        try:
            _project(run, batch)
        except (_StopBatch, ResearchDeadline) as error:
            batch.reasons.append(error.reason if isinstance(error, _StopBatch) else "deadline")
    except _Invalidated as error:
        run.issue(error.reason)
        return _present(run, batch, status="failed", continuation=None, hide=True)
    except _STORAGE_ERRORS:
        run.issue("storage", retryable=True)
        token = _save(run)
        return _present(run, batch, status="continuation_required" if token else "failed",
                        continuation=token, hide=True)

    try:
        _recheck(run, tools)
    except _Invalidated as error:
        run.issue(error.reason)
        return _present(run, batch, status="failed", continuation=None, hide=True)
    except (ResearchDeadline, *_STORAGE_ERRORS) as error:
        if isinstance(error, ResearchDeadline):
            batch.reasons.append("deadline")
        else:
            run.issue("storage", retryable=True)
        token = _save(run)
        return _present(run, batch, status="continuation_required" if token else "failed",
                        continuation=token, hide=True)

    token = None
    offset = run.result_offset
    coverage = _coverage(run, tuple(batch.reasons))
    if run.projected:
        visible_records = sum(record.inclusion != "excluded" for record in run.ordered_records)
        if plan.understanding.output.requested_limit is not None:
            visible_records = min(visible_records, plan.understanding.output.requested_limit)
        visible_documents = sum(
            doc.target.inclusion != "excluded" for doc in run.documents.values()
        ) if "document_discovery" in plan.understanding.intents else 0
        if plan.understanding.output.requested_limit is not None:
            visible_documents = min(visible_documents, plan.understanding.output.requested_limit)
        length = max(visible_records, len(run.operations), visible_documents)
        limit = plan.budget.max_results
        if offset + limit < length:
            run.result_offset += limit
            token = _save(run)
            batch.reasons.append("results")
            if token is None:
                run.run_limited = True
                batch.reasons.append("run_limit")
    else:
        token = _save(run)
        if token is None:
            run.run_limited = True
            batch.reasons.append("run_limit")
    status = "continuation_required" if token else _status(run, coverage)
    batch.event("finished", count=len(run.records))
    return _present(run, batch, status=status, continuation=token, offset=offset)
