"""Bounded, single-process coordinator for authenticated Phase 6 research."""

from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import logging
from math import ceil
import os
from pathlib import Path
import tempfile
from threading import Event, Lock
import time
from typing import Literal
from uuid import UUID, uuid4

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError

from document_agent.api.research_contracts import (
    ActivityEvent, ActivityResponse, Purpose, ResearchPage, ResearchSubmission, RunState,
    RunStatusResponse, project_answer,
)
from document_agent.auth import AuthenticatedPrincipal
from document_agent.db.database import DatabaseConfigurationError, session_scope
from document_agent.db.db_models import UserModel, UserSessionModel
from document_agent.processing.answer_intelligence import ResearchAnswer, answer_question, continue_answer_question
from document_agent.processing.answer_result import AnswerError, AnswerStatus
from document_agent.processing.research import (
    ResearchSnapshot, discard_research_continuation, recheck_research_snapshot, research_snapshot,
)
from document_agent.processing.research_activity import ResearchCancelled, research_activity
from document_agent.processing.research_plan import ResearchPlan
from document_agent.processing.research_result import ResearchContinuation
from document_agent.processing.research_tools import ResearchTools

logger = logging.getLogger(__name__)

RUN_LIFETIME = 30 * 60
MAX_ACTIVE = 2
MAX_QUEUED = 8
MAX_RETAINED = 24
MAX_RETAINED_PER_OWNER = 8
MAX_TOMBSTONES = 64
MAX_EVENTS = 128
MAX_RUN_BYTES = 8 * 1024 * 1024
MAX_RETAINED_BYTES = 48 * 1024 * 1024
AUTO_BATCHES = 2
ACTIVE_STATES = {"queued", "running", "cancelling"}
Command = Literal["continue", "next-page", "cancel"]


class RunError(RuntimeError):
    def __init__(self, status: int, code: str, message: str, *, retry_after: int | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.retry_after = retry_after


def _missing() -> RunError:
    return RunError(404, "run_not_found", "Research run not found. If the API restarted, submit the question again.")


def _full() -> RunError:
    return RunError(429, "research_capacity", "Research is at capacity. Try again shortly.", retry_after=3)


def _process_error() -> RunError:
    return RunError(503, "single_process_required", "Research requires a single API process on this host.")


def _source_conflict(code: str) -> RunError:
    return RunError(409, code, "The research scope or source changed. Submit the question again.")


@dataclass(frozen=True)
class RetainedPage:
    page: ResearchPage
    proof: ResearchSnapshot | None
    plan: ResearchPlan | None
    size: int


@dataclass
class _Run:
    id: UUID
    owner: int
    session_id: int
    request: ResearchSubmission
    request_fingerprint: str
    idempotency_key: UUID | None
    expires: float
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    state: RunState = "queued"
    revision: int = 1
    events: deque[ActivityEvent] = field(default_factory=lambda: deque(maxlen=MAX_EVENTS))
    sequence: int = 0
    stop: Event = field(default_factory=Event)
    purpose: Purpose | None = None
    token: ResearchContinuation | None = None
    plan: ResearchPlan | None = None
    preview: RetainedPage | None = None
    pages: list[RetainedPage] = field(default_factory=list)
    answer_status: AnswerStatus | None = None
    error: AnswerError | None = None
    size: int = 0
    commands: set[tuple[Command, int]] = field(default_factory=set)


def _worker_principal(owner: int, session_id: int) -> AuthenticatedPrincipal | None:
    with session_scope() as session:
        session.execute(select(func.set_config("statement_timeout", "5000", True)))
        valid = session.scalar(select(UserSessionModel.id).where(
            UserSessionModel.id == session_id, UserSessionModel.user_id == owner,
            UserSessionModel.revoked_at.is_(None), UserSessionModel.expires_at > func.now(),
        ))
    if valid is None:
        return None
    return AuthenticatedPrincipal(UserModel(id=owner), UserSessionModel(id=session_id, user_id=owner))


def verify_page(retained: RetainedPage) -> None:
    if retained.proof is None or retained.plan is None:
        return
    try:
        issue = recheck_research_snapshot(
            retained.proof, ResearchTools(retained.plan.scope, time.monotonic() + 5),
        )
    except (TimeoutError, DatabaseConfigurationError, SQLAlchemyError, OSError):
        raise RunError(503, "source_check_unavailable", "Source access could not be verified. Try again shortly.") from None
    if issue is not None:
        raise _source_conflict(issue)


class ResearchCoordinator:
    """Own opaque continuations and release capacity when workers actually stop."""

    def __init__(self, *, enforce_single_process: bool = True) -> None:
        self._enforce_single_process = enforce_single_process
        self._lock_fd: int | None = None
        self._lock = Lock()
        self._pool = ThreadPoolExecutor(max_workers=MAX_ACTIVE, thread_name_prefix="document-research")
        self._runs: dict[UUID, _Run] = {}
        self._expired: OrderedDict[UUID, tuple[int, float]] = OrderedDict()
        self._keys: dict[tuple[int, UUID], UUID] = {}
        self._queue: deque[tuple[_Run, Purpose | None]] = deque()
        self._working: dict[int, _Run] = {}
        self._size = 0
        self._closed = False

    def _require_process(self) -> None:
        if self._closed:
            raise RunError(503, "research_unavailable", "Research is temporarily unavailable.", retry_after=3)
        if not self._enforce_single_process or self._lock_fd is not None:
            return
        identity = repr((str(Path(__file__).resolve()), os.getenv("DOCUMENT_LIBRARY_ENV") or "development"))
        digest = hashlib.sha256(identity.encode()).hexdigest()[:24]
        path = Path(tempfile.gettempdir()) / f"document-research-{os.getuid()}-{digest}.lock"
        fd = None
        try:
            fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            if fd is not None:
                os.close(fd)
            raise _process_error() from None
        self._lock_fd = fd

    def _status(self, run: _Run) -> RunStatusResponse:
        return RunStatusResponse(
            run_id=run.id, question=run.request.question, state=run.state, revision=run.revision,
            created_at=run.created_at, expires_at=run.created_at + timedelta(seconds=RUN_LIFETIME),
            answer_status=run.answer_status, continuation=run.purpose if run.state not in ACTIVE_STATES else None,
            preview_available=run.preview is not None, pages_available=len(run.pages), error=run.error,
        )

    def _event(
        self, run: _Run, kind: str, *, at: datetime | None = None,
        operation: str | None = None, count: int | None = None,
    ) -> None:
        run.sequence += 1
        run.events.append(ActivityEvent(
            sequence=run.sequence, kind=kind, at=at or datetime.now(timezone.utc),
            operation=operation, count=count,
        ))

    def _state(self, run: _Run, state: RunState, event: str) -> None:
        run.state = state
        run.revision += 1
        self._event(run, event)

    def _discard_token(self, run: _Run) -> None:
        if run.token is not None and run.plan is not None:
            discard_research_continuation(run.plan, run.token)
        run.token = None
        run.purpose = None

    def _clear_results(self, run: _Run) -> None:
        self._size -= run.size
        run.size = 0
        run.preview = None
        run.pages.clear()
        run.answer_status = None

    def _prune(self) -> None:
        now = time.monotonic()
        for run_id, run in tuple(self._runs.items()):
            if run.expires > now:
                continue
            run.stop.set()
            self._discard_token(run)
            self._clear_results(run)
            if run.idempotency_key is not None:
                self._keys.pop((run.owner, run.idempotency_key), None)
            self._expired[run_id] = (run.owner, now + RUN_LIFETIME)
            del self._runs[run_id]
        if self._queue:
            self._queue = deque((run, purpose) for run, purpose in self._queue if not run.stop.is_set())
        while self._expired:
            _, until = next(iter(self._expired.values()))
            if until > now and len(self._expired) <= MAX_TOMBSTONES:
                break
            self._expired.popitem(last=False)

    def prune(self) -> None:
        with self._lock:
            self._prune()

    def _owned(self, run_id: UUID, owner: int) -> _Run:
        self._require_process()
        self._prune()
        run = self._runs.get(run_id)
        if run is not None and run.owner == owner:
            return run
        if run_id in self._expired and self._expired[run_id][0] == owner:
            raise RunError(410, "run_expired", "This research run expired. Submit the question again.")
        raise _missing()

    def _check_capacity(self, owner: int) -> None:
        current = self._working.get(owner)
        if (current is not None and current.state in ACTIVE_STATES) or any(
            run.owner == owner for run, _ in self._queue
        ):
            raise RunError(409, "owner_research_active", "You already have research in progress.")
        if len(self._queue) >= MAX_QUEUED:
            raise _full()

    def submit(
        self, owner: int, session_id: int, request: ResearchSubmission, key: UUID | None,
    ) -> RunStatusResponse:
        fingerprint = hashlib.sha256(request.model_dump_json().encode()).hexdigest()
        with self._lock:
            self._require_process()
            self._prune()
            if key is not None and (existing := self._keys.get((owner, key))) is not None:
                run = self._runs[existing]
                if run.request_fingerprint != fingerprint:
                    raise RunError(409, "idempotency_conflict", "This submission key was used for a different question.")
                return self._status(run)
            self._check_capacity(owner)
            owned = [run for run in self._runs.values() if run.owner == owner]
            retained = owned if len(owned) >= MAX_RETAINED_PER_OWNER else ()
            if not retained and len(self._runs) >= MAX_RETAINED:
                retained = tuple(self._runs.values())
            if retained:
                until = max(1, ceil(min(run.expires for run in retained) - time.monotonic()))
                raise RunError(
                    429, "research_retention_capacity", "Recent research is still retained. Try again after a run expires.",
                    retry_after=until,
                )
            run = _Run(uuid4(), owner, session_id, request, fingerprint, key, time.monotonic() + RUN_LIFETIME)
            self._runs[run.id] = run
            if key is not None:
                self._keys[owner, key] = run.id
            self._event(run, "research_queued")
            self._queue.append((run, None))
            self._schedule()
            return self._status(run)

    def status(self, run_id: UUID, owner: int) -> RunStatusResponse:
        with self._lock:
            return self._status(self._owned(run_id, owner))

    def events(self, run_id: UUID, owner: int, after: int, limit: int) -> ActivityResponse:
        with self._lock:
            run = self._owned(run_id, owner)
            events = tuple(event for event in run.events if event.sequence > after)
            page = events[:limit]
            return ActivityResponse(
                events=page, next_after=page[-1].sequence if page else after,
                history_truncated=bool(run.events and after < run.events[0].sequence - 1),
                has_more=len(events) > limit,
            )

    def result(self, run_id: UUID, owner: int, page: int) -> RetainedPage:
        with self._lock:
            run = self._owned(run_id, owner)
            retained = run.preview if page == 0 else (run.pages[page - 1] if page <= len(run.pages) else None)
            if retained is None:
                raise RunError(404, "result_not_ready", "The requested research result is unavailable.")
        verify_page(retained)
        with self._lock:
            current = self._owned(run_id, owner)
            if (page == 0 and current.preview is not retained) or (page > 0 and len(current.pages) < page):
                raise RunError(409, "result_updated", "The research result changed. Refresh the result.")
        return retained

    def command(
        self, run_id: UUID, owner: int, session_id: int, action: Command, revision: int,
    ) -> RunStatusResponse:
        with self._lock:
            run = self._owned(run_id, owner)
            if (action, revision) in run.commands or (
                action == "cancel" and run.state in {"cancelling", "cancelled"}
            ):
                return self._status(run)
            queued_to_running = action == "cancel" and run.state == "running" and revision == run.revision - 1
            if run.revision != revision and not queued_to_running:
                raise RunError(409, "run_updated", "Research changed. Refresh its status before continuing.")
            if action == "cancel":
                self._cancel(run)
            else:
                purpose: Purpose = "research" if action == "continue" else "presentation"
                if run.purpose != purpose or run.token is None or run.state in ACTIVE_STATES:
                    raise RunError(409, "continuation_unavailable", "That continuation is no longer available.")
                self._check_capacity(run.owner)
                run.session_id = session_id
                self._state(run, "queued", "research_queued" if purpose == "research" else "page_queued")
                self._queue.append((run, purpose))
                self._schedule()
            run.commands.add((action, revision))
            return self._status(run)

    def _cancel(self, run: _Run) -> None:
        if run.state in {"cancelling", "cancelled"}:
            return
        if run.state not in {"queued", "running", "awaiting_continuation"} and run.token is None:
            raise RunError(409, "run_finished", "This research run has finished.")
        run.stop.set()
        self._discard_token(run)
        self._state(run, "cancelling", "cancellation_requested")
        if self._working.get(run.owner) is not run or any(pending is run for pending, _ in self._queue):
            self._queue = deque((pending, purpose) for pending, purpose in self._queue if pending is not run)
            self._state(run, "cancelled", "research_cancelled")

    def _schedule(self) -> None:
        while not self._closed and self._queue and len(self._working) < MAX_ACTIVE:
            task = next((item for item in self._queue if item[0].owner not in self._working), None)
            if task is None:
                return
            self._queue.remove(task)
            run, purpose = task
            self._working[run.owner] = run
            self._pool.submit(self._work, run, purpose)

    def _observe(self, run: _Run, kind: str, at: datetime, operation: str | None, count: int | None) -> None:
        with self._lock:
            if self._runs.get(run.id) is run and not run.stop.is_set():
                self._event(run, kind, at=at, operation=operation, count=count)

    def _work(self, run: _Run, purpose: Purpose | None) -> None:
        token = None
        plan = None
        try:
            with self._lock:
                if run.stop.is_set():
                    return
                self._state(run, "running", "page_started" if purpose == "presentation" else "research_started")
                plan, token = run.plan, run.token
                run.token = None
                run.purpose = None
            with research_activity(run.stop, lambda *event: self._observe(run, *event)):
                for index in range(AUTO_BATCHES if purpose != "presentation" else 1):
                    if run.stop.is_set():
                        raise ResearchCancelled
                    principal = _worker_principal(run.owner, run.session_id)
                    if principal is None:
                        self._fail(run, AnswerError(code="unauthorized"), state="interrupted")
                        break
                    if token is not None and plan is not None:
                        batch = continue_answer_question(
                            plan, principal=principal, continuation=token, presentation_only=purpose == "presentation",
                        )
                    else:
                        batch = answer_question(run.request, principal=principal)
                    plan, token = batch.plan, batch.answer.continuation.token
                    underlying = batch.research_result.continuation if batch.research_result else None
                    if underlying is not None and token is None and plan is not None:
                        discard_research_continuation(plan, underlying)
                    if run.stop.is_set():
                        break
                    if _worker_principal(run.owner, run.session_id) is None:
                        self._fail(run, AnswerError(code="unauthorized"), state="interrupted")
                        break
                    auto = (
                        purpose != "presentation" and index + 1 < AUTO_BATCHES
                        and token is not None and batch.answer.error is None
                        and batch.answer.continuation.purpose == "research"
                    )
                    with self._lock:
                        if run.stop.is_set():
                            break
                        if purpose == "presentation" and batch.answer.presentation != "final_page":
                            self._set_failure(run, batch.answer.error or AnswerError(code="invalid_continuation"),
                                              "interrupted")
                            break
                        keep_going = self._publish(run, batch, auto=auto)
                        if not keep_going or not auto:
                            if run.token is token:
                                token = None
                            break
        except ResearchCancelled:
            pass
        except (DatabaseConfigurationError, SQLAlchemyError, OSError):
            self._fail(run, AnswerError(code="storage", retryable=True))
        except Exception as error:
            logger.error("Research worker failed (%s)", type(error).__name__)
            self._fail(run, AnswerError(code="research_failed", retryable=True))
        finally:
            if token is not None and plan is not None:
                discard_research_continuation(plan, token)
            with self._lock:
                if run.state == "cancelling":
                    self._state(run, "cancelled", "research_cancelled")
                del self._working[run.owner]
                self._prune()
                self._schedule()

    def _fail(
        self, run: _Run, error: AnswerError, *, state: Literal["failed", "interrupted"] = "failed",
    ) -> None:
        with self._lock:
            if not run.stop.is_set():
                self._set_failure(run, error, state)

    def _set_failure(self, run: _Run, error: AnswerError, state: Literal["failed", "interrupted"]) -> None:
        if error.code in {"scope_changed", "source_changed", "unauthorized"}:
            self._clear_results(run)
        run.error = error
        self._state(run, state, "research_interrupted" if state == "interrupted" else "research_failed")

    def _publish(self, run: _Run, batch: ResearchAnswer, *, auto: bool) -> bool:
        answer = batch.answer
        if answer.error is not None and answer.error.code in {
            "invalid_continuation", "scope_changed", "source_changed", "unauthorized",
        }:
            self._set_failure(run, answer.error, "interrupted")
            return False
        deferred = (
            answer.error is not None and answer.error.code == "provider_deferred"
            and answer.continuation.purpose == "research" and answer.continuation.token is not None
        )
        if answer.error is not None and answer.status != "partial":
            if answer.error.retryable and answer.continuation.purpose == "research":
                run.plan = batch.plan
                run.token = answer.continuation.token
                run.purpose = "research" if run.token else None
            if deferred:
                run.error = answer.error
                self._state(run, "awaiting_continuation", "provider_deferred")
            else:
                self._set_failure(run, answer.error, "failed")
            return False

        preview = answer.presentation == "preview" and answer.continuation.purpose != "presentation"
        page = project_answer(batch, 0 if preview else len(run.pages) + 1)
        proof = research_snapshot(batch.research_result) if batch.research_result is not None else None
        if proof is None and (page.records or page.documents or page.citations or page.calculations
                              or page.claims or page.answer_text):
            self._set_failure(run, AnswerError(code="invalid_result"), "failed")
            return False
        if proof is not None:
            proof = replace(proof, finished=(), records=(), operations=(), evidence=(), membership=(),
                            association_reviews={})
        size = len(page.model_dump_json().encode()) + (512 * len(proof.manifest) if proof else 0)
        replaced = run.preview.size if run.preview is not None else 0
        if run.size + size - replaced > MAX_RUN_BYTES or self._size + size - replaced > MAX_RETAINED_BYTES:
            run.error = AnswerError(code="answer_budget")
            self._state(run, "interrupted", "retention_limit_reached")
            return False

        retained = RetainedPage(page, proof, batch.plan, size)
        run.preview = retained if preview else None
        if not preview:
            run.pages.append(retained)
        run.size += size - replaced
        self._size += size - replaced
        run.answer_status = answer.status
        run.error = None
        run.revision += 1
        self._event(run, "answer_prepared")
        if auto:
            self._event(run, "additional_research_required")
        else:
            run.plan = batch.plan
            if answer.error is None or (answer.error.retryable and answer.continuation.purpose == "research"):
                run.token = answer.continuation.token
                run.purpose = answer.continuation.purpose if run.token is not None else None
            if deferred:
                run.error = answer.error
                self._state(run, "awaiting_continuation", "provider_deferred")
            elif answer.error is not None:
                self._set_failure(run, answer.error, "failed")
            elif run.purpose == "research":
                self._state(run, "awaiting_continuation", "additional_research_required")
            else:
                self._state(run, "completed", "research_completed")
        return True

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for run in self._runs.values():
                run.stop.set()
                self._discard_token(run)
            self._queue.clear()
        self._pool.shutdown(wait=True)
        with self._lock:
            self._runs.clear()
            self._keys.clear()
            self._expired.clear()
            self._size = 0
            if self._lock_fd is not None:
                os.close(self._lock_fd)
                self._lock_fd = None
